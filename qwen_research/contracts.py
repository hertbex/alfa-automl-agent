"""Shared contracts. No training, metric implementation or code execution here."""
from __future__ import annotations

import ast
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Mapping, Optional, Protocol, Tuple


class ContractError(ValueError):
    pass


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ContractError(f"{name} must be finite")
    return float(value)


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    task_type: str
    target: str
    metric: str
    direction: str
    validation_id: str
    allowed_algorithms: Tuple[str, ...]
    description: str = ""
    feature_summary: Mapping[str, Any] = field(default_factory=dict)
    constraints: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("task_id", "task_type", "target", "metric", "validation_id"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ContractError(f"{name} must be a non-empty string")
        if self.direction not in ("minimize", "maximize"):
            raise ContractError("direction must be minimize or maximize")
        if not isinstance(self.allowed_algorithms, (list, tuple)) or not self.allowed_algorithms or any(
            not isinstance(a, str) or not a.strip() for a in self.allowed_algorithms
        ):
            raise ContractError("allowed_algorithms must be a non-empty list of names")
        if not isinstance(self.description, str):
            raise ContractError("description must be a string")
        if not isinstance(self.feature_summary, dict) or not isinstance(self.constraints, dict):
            raise ContractError("feature_summary and constraints must be objects")
        json_text(asdict(self))


def check_feature_code(code: str) -> None:
    """Catch broken/unexpected code before handing it to the team's runner.

    This is a lint check, NOT a security sandbox. Never exec this code here.
    The execution owner must isolate generated code and protect validation labels.
    """
    if len(code) > 12000:
        raise ContractError("feature_code is too long")
    try:
        tree = ast.parse(code)
        compile(tree, "<generated-features>", "exec")
    except SyntaxError:
        raise ContractError("feature_code contains a syntax error") from None
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    entry = [n for n in functions if n.name == "build_features"]
    if len(entry) != 1:
        raise ContractError("feature_code must define build_features(frame)")
    args = entry[0].args
    if (len(args.args) != 1 or args.posonlyargs or args.kwonlyargs
            or args.vararg or args.kwarg or args.defaults or entry[0].decorator_list):
        raise ContractError("build_features must accept exactly one argument")
    forbidden = {"exec", "eval", "compile", "open", "input", "__import__",
                 "globals", "locals", "getattr", "setattr", "delattr", "breakpoint"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(n.name.split(".")[0] not in {"math", "numpy", "pandas"} for n in node.names):
                raise ContractError("feature_code imports an unsupported module")
        if isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in {"math", "numpy", "pandas"}:
                raise ContractError("feature_code imports an unsupported module")
        if isinstance(node, ast.Name) and node.id in forbidden:
            raise ContractError("feature_code uses a forbidden builtin")
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("__") or node.attr.startswith("read_")
            or (node.attr.startswith("to_") and node.attr not in {
                "to_numpy", "to_numeric", "to_datetime", "to_timedelta"})
            or node.attr in {"save", "load", "dump", "dumps"}
        ):
            raise ContractError("feature_code uses an unsupported attribute")


@dataclass(frozen=True)
class Hypothesis:
    title: str
    observation: str
    hypothesis: str
    algorithm: str
    parameters: Mapping[str, Any]
    expected_effect: str
    feature_code: Optional[str] = None

    def __post_init__(self) -> None:
        for name in ("title", "observation", "hypothesis", "algorithm", "expected_effect"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip() or len(value) > 1500:
                raise ContractError(f"{name} must contain 1..1500 characters")
        if not isinstance(self.parameters, dict):
            raise ContractError("parameters must be an object")
        if len(json_text(self.parameters)) > 6000:
            raise ContractError("parameters are too long")
        if self.feature_code is not None:
            if not isinstance(self.feature_code, str):
                raise ContractError("feature_code must be a string or null")
            check_feature_code(self.feature_code)

    @property
    def fingerprint(self) -> str:
        config = {"algorithm": self.algorithm, "parameters": self.parameters,
                  "feature_code": self.feature_code}
        return hashlib.sha256(json_text(config).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Decision:
    action: str
    proposal: Optional[Hypothesis] = None
    reason: str = ""


def parse_decision(text: str, task: TaskSpec) -> Decision:
    if not isinstance(text, str) or len(text) > 24000:
        raise ContractError("response must be bounded text")
    text = text.strip()
    if text.startswith("<think>"):
        end = text.find("</think>")
        if end < 0:
            raise ContractError("response has no final answer")
        text = text[end + len("</think>"):].strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[len("```json\n"):-3].strip()
    elif text.startswith("```\n") and text.endswith("```"):
        text = text[4:-3].strip()
    try:
        def unique_object(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ContractError("response contains duplicate JSON keys")
                result[key] = value
            return result
        value = json.loads(text, object_pairs_hook=unique_object)
        json_text(value)
    except (ValueError, RecursionError):
        raise ContractError("response must be a single valid JSON object") from None
    if not isinstance(value, dict):
        raise ContractError("response must be an object")
    if value.get("action") == "stop":
        if set(value) != {"action", "reason"} or not isinstance(value["reason"], str):
            raise ContractError("stop requires only action and reason")
        if not value["reason"].strip() or len(value["reason"]) > 1500:
            raise ContractError("stop reason must contain 1..1500 characters")
        return Decision("stop", reason=value["reason"])
    keys = {"action", "title", "observation", "hypothesis", "algorithm", "parameters",
            "expected_effect", "feature_code"}
    if value.get("action") != "experiment" or set(value) != keys:
        raise ContractError("experiment fields do not match the contract")
    if value["algorithm"] not in task.allowed_algorithms:
        raise ContractError("algorithm is not allowed for this task")
    if value["feature_code"] is not None and task.constraints.get("feature_code_supported") is not True:
        raise ContractError("generated feature code is not enabled by the executor")
    proposal = Hypothesis(**{k: v for k, v in value.items() if k != "action"})
    return Decision("experiment", proposal=proposal)


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    proposal: Hypothesis
    parent_id: Optional[str] = None
    repair_of: Optional[str] = None


@dataclass(frozen=True)
class ExperimentResult:
    experiment_id: str
    status: str
    metric: str
    validation_id: str
    score: Optional[float] = None
    duration_s: float = 0.0
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    artifacts: Mapping[str, str] = field(default_factory=dict)
    error: str = ""

    def validate(self, task: TaskSpec, spec: ExperimentSpec) -> None:
        if self.experiment_id != spec.experiment_id:
            raise ContractError("runner returned a different experiment_id")
        if self.metric != task.metric or self.validation_id != task.validation_id:
            raise ContractError("runner changed the evaluation contract")
        if self.status not in {"succeeded", "failed", "timeout"}:
            raise ContractError("unknown experiment status")
        if finite_number(self.duration_s, "duration_s") < 0:
            raise ContractError("duration_s must be nonnegative")
        if self.status == "succeeded":
            finite_number(self.score, "score")
        elif self.score is not None:
            raise ContractError("failed experiments must not have a score")
        if not isinstance(self.diagnostics, dict) or not isinstance(self.artifacts, dict):
            raise ContractError("diagnostics and artifacts must be objects")
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in self.artifacts.items()):
            raise ContractError("artifacts must map names to string paths")
        if not isinstance(self.error, str):
            raise ContractError("error must be a string")
        json_text(asdict(self))


class ExperimentRunner(Protocol):
    def run(self, task: TaskSpec, spec: ExperimentSpec, *, timeout_s: float) -> ExperimentResult:
        """Train/evaluate on the fixed split; enforce the supplied hard timeout."""
        ...


@dataclass(frozen=True)
class ResearchLimits:
    total_seconds: float = 10800
    reserve_seconds: float = 1200
    max_experiment_seconds: float = 900
    max_experiments: int = 12
    max_repairs_per_experiment: int = 1
    max_format_repairs: int = 1
    max_duplicate_proposals: int = 2
    min_improvement: float = 1e-6

    def __post_init__(self) -> None:
        for name in ("total_seconds", "reserve_seconds", "max_experiment_seconds", "min_improvement"):
            value = finite_number(getattr(self, name), name)
            if value < 0:
                raise ContractError(f"{name} must be nonnegative")
        if self.total_seconds <= self.reserve_seconds or self.max_experiment_seconds <= 0:
            raise ContractError("research needs time beyond the finalization reserve")
        for name in ("max_experiments", "max_repairs_per_experiment", "max_format_repairs",
                     "max_duplicate_proposals"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ContractError(f"{name} must be a nonnegative integer")
        if self.max_experiments < 1 or self.max_duplicate_proposals < 1:
            raise ContractError("at least one experiment and one duplicate attempt are required")
