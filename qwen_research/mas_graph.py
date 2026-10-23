"""StateGraph orchestration of the AutoResearch loop (Etap 5).

The graph is a declarative re-expression of the ResearchController loop over the
same building blocks: planner.propose (Agent 3), the external ExperimentRunner
(Agent 2's training core), SubmissionPublisher (atomic champion publishing) and
Journal. The evaluation contract is fixed here: hypotheses can only choose an
allowed algorithm family, parameters and optional executor-supported feature
code; they can never alter the split, metric or scorer.

Dual-runtime: uses langgraph when importable, otherwise a bundled compatible
engine with identical node/edge API so the offline container never breaks.
"""
from __future__ import annotations

import operator
import time
from dataclasses import asdict
from pathlib import Path
from typing import (Annotated, Any, Callable, Dict, List, Literal, Mapping,
                    Optional, TypedDict)

from .client import LLMError, LLMBudgetExceeded
from .contracts import ContractError

try:  # pragma: no cover - depends on the runtime environment
    from langgraph.graph import END, START, StateGraph

    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    START = "__start__"
    END = "__end__"

    class StateGraph:  # type: ignore[no-redef]
        """Minimal drop-in StateGraph for environments without langgraph."""

        def __init__(self, state_schema: Any,
                     reducers: Optional[Mapping[str, Callable[[Any, Any], Any]]] = None) -> None:
            self._schema = state_schema
            self._reducers = dict(reducers or {})
            self.nodes: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {}
            self.edges: Dict[str, str] = {}
            self.conditional: Dict[str, Any] = {}

        def add_node(self, name: str,
                     func: Callable[[Dict[str, Any]], Dict[str, Any]]) -> None:
            self.nodes[name] = func

        def add_edge(self, start_node: str, end_node: str) -> None:
            self.edges[start_node] = end_node

        def add_conditional_edges(self, source: str,
                                  path_func: Callable[[Dict[str, Any]], str],
                                  path_map: Optional[Mapping[str, str]] = None) -> None:
            self.conditional[source] = (path_func, dict(path_map or {}))

        def compile(self) -> Any:
            graph = self

            class CompiledGraph:
                def invoke(self, state: Dict[str, Any],
                           config: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
                    config = config or {}
                    max_steps = int(config.get("recursion_limit", 50))
                    current = graph.edges.get(START)
                    steps = 0
                    while current and current != END and steps < max_steps:
                        steps += 1
                        updates = graph.nodes[current](state) or {}
                        for key, value in updates.items():
                            reducer = graph._reducers.get(key)
                            if reducer is not None and key in state:
                                state[key] = reducer(state[key], value)
                            else:
                                state[key] = value
                        if current in graph.conditional:
                            path_func, path_map = graph.conditional[current]
                            current = path_map.get(path_func(state), path_func(state))
                        else:
                            current = graph.edges.get(current, END)
                    return state

            return CompiledGraph()


# Journal records accumulate across iterations in both engines.
_JOURNAL_REDUCERS = {"experiment_journal": operator.add}


class ResearchGraphState(TypedDict, total=False):
    """Shared graph state. Keys starting with "_" are node-local scratch and are
    never read across nodes; mutable objects (sets, lists, runner, publisher)
    are passed by reference, scalar updates must be returned by nodes."""
    task: Any
    limits: Any
    deadline: float
    clock: Any
    attempts: int
    duplicates: int
    repairs_used: int
    seen: Any
    history: List[Dict[str, Any]]
    experiment_journal: Annotated[List[Dict[str, Any]], operator.add]
    champion: Optional[str]
    champion_score: Optional[float]
    pending_repair: Any
    decision: Optional[Dict[str, Any]]
    finish_reason: Optional[str]
    _new_records: List[Dict[str, Any]]
    _proposals: Dict[str, Any]


def _scalar_updates(state: Dict[str, Any]) -> Dict[str, Any]:
    """Channel-safe update of every scalar the nodes mutate in place."""
    return {key: state.get(key) for key in
            ("attempts", "duplicates", "repairs_used", "champion",
             "champion_score", "pending_repair", "decision", "finish_reason",
             "_proposals")}


def _baseline_hypothesis() -> Any:
    # Baseline is a reserved runner action handled before the first LLM call.
    from .contracts import Hypothesis

    return Hypothesis("Baseline", "Cheap default team model",
                      "Guaranteed starting score before any research", "baseline", {},
                      "Fixed reliable starting point")


def build_research_graph(planner, runner, publisher, journal, *, task,
                         limits, clock: Callable[[], float] = time.monotonic,
                         engine: Literal["auto", "langgraph", "fallback"] = "auto") -> Any:
    """Build the compiled ВХОД -> baseline (Агент 2) -> критик (Агент 3)
    <-> тренер (Агент 2) -> ВЫХОД graph."""
    deadline = clock() + limits.total_seconds - limits.reserve_seconds
    state_proto: Dict[str, Any] = {
        "task": task, "limits": limits, "deadline": deadline, "clock": clock,
        "attempts": 0, "duplicates": 0, "repairs_used": 0,
        "seen": set(), "history": [], "experiment_journal": [],
        "champion": None, "champion_score": None, "pending_repair": None,
        "decision": None, "finish_reason": None,
    }

    def execute_spec(state: Dict[str, Any], spec) -> Any:
        """Shared Agent 2 execution semantics: hard timeout, contract
        validation, publish only on real improvement against the champion."""
        state.setdefault("_new_records", [])
        remaining = deadline - clock()
        if remaining <= 0:
            state["finish_reason"] = "research_deadline"
            return None
        state["attempts"] = state["attempts"] + 1
        state["seen"].add(spec.proposal.fingerprint)
        journal.event("experiment_started", spec=asdict(spec),
                      timeout_s=min(remaining, limits.max_experiment_seconds))
        try:
            result = runner.run(task, spec,
                                timeout_s=min(remaining, limits.max_experiment_seconds))
        except Exception as exc:  # failed hypothesis, not a crash of the loop
            result = _failed_result(spec, task, planner.redactor.clean(
                f"{type(exc).__name__}: {exc}")[:1500])
        try:
            from .contracts import ExperimentResult

            if not isinstance(result, ExperimentResult):
                raise ValueError("runner must return ExperimentResult")
            result.validate(task, spec)
        except (ValueError, TypeError, OverflowError) as exc:
            journal.event("invalid_result", experiment_id=spec.experiment_id,
                          error=str(exc))
            record = _record(spec, "invalid", None, 0.0, error=str(exc))
            state["history"].append(record)
            state["_new_records"].append(record)
            return None
        result_data = asdict(result)
        journal.event("experiment_result", result=result_data)
        for record in (_record(spec, result.status, result.score, result.duration_s,
                               error=result.error[:1500]),):
            state["history"].append(record)
            state["_new_records"].append(record)
        if result.status != "succeeded":
            journal.event("rejected", experiment_id=spec.experiment_id,
                          reason=result.status)
            return result
        improved = state["champion_score"] is None
        if not improved:
            gain = (state["champion_score"] - result.score if task.direction == "minimize"
                    else result.score - state["champion_score"])
            improved = gain > limits.min_improvement
        if not improved:
            journal.event("rejected", experiment_id=spec.experiment_id,
                          reason="insufficient_improvement")
            return result
        try:
            publisher(spec, result)  # atomic champion publication
        except Exception as exc:
            journal.event("publish_failed", experiment_id=spec.experiment_id,
                          error=f"{type(exc).__name__}: {exc}")
            return result
        state["champion"] = spec.experiment_id
        state["champion_score"] = result.score
        journal.champion({"spec": asdict(spec), "result": asdict(result)})
        journal.event("accepted", experiment_id=spec.experiment_id, score=result.score)
        return result

    def baseline_node(state: Dict[str, Any]) -> Dict[str, Any]:
        spec = _spec("e000", _baseline_hypothesis())
        result = execute_spec(state, spec)
        if (result is None or getattr(result, "status", None) != "succeeded") \
                and limits.max_repairs_per_experiment:
            state["pending_repair"] = spec
        # A single allowed experiment is already spent on the baseline: stop
        # before the critic so no LLM call happens past the experiment limit
        # (parity with the controller's `while attempts < max_experiments`).
        if not state.get("finish_reason"):
            if state["attempts"] >= limits.max_experiments:
                state["finish_reason"] = "experiment_limit"
            elif clock() >= deadline:
                state["finish_reason"] = "research_deadline"
        return {**_scalar_updates(state),
                "experiment_journal": list(state.pop("_new_records", []))}

    def critic_node(state: Dict[str, Any]) -> Dict[str, Any]:
        """Agent 3: one bounded proposal grounded in history and diagnostics."""
        remaining = deadline - clock()
        if remaining <= 0:
            state["finish_reason"] = "research_deadline"
            return {"finish_reason": "research_deadline"}
        feedback = None
        pending_repair = state["pending_repair"]
        if pending_repair is not None:
            feedback = {"instruction": "Repair the failed experiment with a complete replacement",
                        "failed_spec": asdict(pending_repair),
                        "error": state["history"][-1].get("error", "") if state["history"] else ""}
            state["pending_repair"] = None
            state["repairs_used"] = state["repairs_used"] + 1
        for attempt in range(limits.max_format_repairs + 1):
            try:
                decision = planner.propose(task, state["history"], _best_context(state),
                                           deadline=deadline, remaining_s=deadline - clock(),
                                           feedback=feedback)
                journal.event("llm_usage", usage=planner.usage())
                break
            except ContractError as exc:
                # Only contract/parsing failures are repairable JSON retries.
                journal.event("invalid_proposal", error=str(exc), usage=planner.usage())
                if attempt >= limits.max_format_repairs:
                    state["finish_reason"] = "planner_contract_error"
                    return {**_scalar_updates(state)}
                feedback = dict(feedback or {}, format_error=str(exc))
            except LLMBudgetExceeded as exc:
                # Access/budget problems must stop the loop with the real cause,
                # never be retried as if the JSON was malformed.
                state["finish_reason"] = "llm_or_time_budget"
                journal.event("llm_error", error=str(exc), usage=planner.usage())
                return {**_scalar_updates(state)}
            except LLMError as exc:
                state["finish_reason"] = "llm_unavailable"
                journal.event("llm_error", error=str(exc), usage=planner.usage())
                return {**_scalar_updates(state)}
        else:  # pragma: no cover - loop always breaks or returns
            return {}
        proposal = getattr(decision, "proposal", None)
        if decision.action == "stop":
            state["finish_reason"] = "planner_stop"
            journal.event("planner_stop", reason=decision.reason)
            return {**_scalar_updates(state),
                    "decision": {"action": "stop", "reason": decision.reason}}
        if proposal is not None and proposal.fingerprint in state["seen"]:
            state["duplicates"] = state["duplicates"] + 1
            journal.event("duplicate_proposal", title=proposal.title,
                          fingerprint=proposal.fingerprint)
            if state["duplicates"] >= limits.max_duplicate_proposals:
                state["finish_reason"] = "duplicate_limit"
                return {**_scalar_updates(state),
                        "decision": {"action": "stop", "reason": "duplicate proposals"}}
            # Ask again for a non-duplicate hypothesis without executing this one.
            return {**_scalar_updates(state), "decision": None}
        registry = state.get("_proposals") or {}
        registry[proposal.fingerprint] = proposal
        state["_proposals"] = registry
        return {**_scalar_updates(state),
                "decision": {"action": "experiment", "title": proposal.title,
                             "fingerprint": proposal.fingerprint}}

    def trainer_node(state: Dict[str, Any]) -> Dict[str, Any]:
        decision = state.get("decision") or {}
        state["decision"] = None
        if decision.get("action") != "experiment":
            return _scalar_updates(state)
        proposal = (state.get("_proposals") or {}).get(decision["fingerprint"])
        if proposal is None:  # pragma: no cover - internal invariant
            state["finish_reason"] = "internal_error"
            return _scalar_updates(state)
        spec = _spec(f"e{state['attempts']:03d}", proposal)
        journal.event("hypothesis", spec=asdict(spec))
        result = execute_spec(state, spec)
        if (result is None or getattr(result, "status", None) != "succeeded") \
                and state["repairs_used"] < limits.max_repairs_per_experiment:
            state["pending_repair"] = spec
        if not state.get("finish_reason"):
            if state["attempts"] >= limits.max_experiments:
                state["finish_reason"] = "experiment_limit"
            elif clock() >= deadline:
                state["finish_reason"] = "research_deadline"
        return {**_scalar_updates(state),
                "experiment_journal": list(state.pop("_new_records", []))}

    def route_after_critic(state: Dict[str, Any]) -> Literal["execute", "reask", "finish"]:
        decision = state.get("decision") or {}
        if state.get("finish_reason"):
            return "finish"
        if decision.get("action") == "experiment":
            return "execute"
        return "reask"

    def route_after_baseline(state: Dict[str, Any]) -> Literal["critic", "finish"]:
        # Never enter the critic (an LLM call) once the experiment budget or
        # deadline is already exhausted by the baseline itself.
        return "finish" if state.get("finish_reason") else "critic"

    def route_after_trainer(state: Dict[str, Any]) -> Literal["critic", "finish"]:
        return "finish" if state.get("finish_reason") else "critic"

    if engine == "langgraph" or (engine == "auto" and LANGGRAPH_AVAILABLE):
        workflow = StateGraph(ResearchGraphState)
    else:
        workflow = StateGraph(ResearchGraphState, reducers=_JOURNAL_REDUCERS)
    workflow.add_node("baseline", baseline_node)
    workflow.add_node("critic", critic_node)
    workflow.add_node("trainer", trainer_node)
    workflow.add_edge(START, "baseline")
    workflow.add_conditional_edges("baseline", route_after_baseline,
                                   {"critic": "critic", "finish": END})
    workflow.add_conditional_edges("critic", route_after_critic,
                                   {"execute": "trainer", "reask": "critic",
                                    "finish": END})
    workflow.add_conditional_edges("trainer", route_after_trainer,
                                   {"critic": "critic", "finish": END})
    return workflow.compile()


def run_research(planner, runner, publisher, journal, *, task, limits,
                 clock: Callable[[], float] = time.monotonic,
                 engine: Literal["auto", "langgraph", "fallback"] = "auto") -> Dict[str, Any]:
    """Build the graph and run one full AutoResearch cycle; returns a summary.

    The journal keeps the same event contract as ResearchController: started
    (task and limits), hypothesis, experiment_started, experiment_result,
    accepted/rejected, llm_usage/llm_error, stopped and the final summary
    written via journal.finish/report, so dashboards and run summaries work
    unchanged whichever orchestrator is active.
    """
    started = clock()
    graph = build_research_graph(planner, runner, publisher, journal, task=task,
                                 limits=limits, clock=clock, engine=engine)
    initial = {
        "task": task, "limits": limits,
        "deadline": clock() + limits.total_seconds - limits.reserve_seconds,
        "clock": clock,
        "attempts": 0, "duplicates": 0, "repairs_used": 0,
        "seen": set(), "history": [], "experiment_journal": [],
        "champion": None, "champion_score": None, "pending_repair": None,
        "decision": None, "finish_reason": None,
    }
    journal.event("started", task=asdict(task), limits=asdict(limits))
    final = graph.invoke(initial, config={"recursion_limit": 4 * limits.max_experiments + 10})
    best = next((r for r in reversed(final["history"])
                 if r["status"] == "succeeded" and r["experiment_id"] == final["champion"]), None)
    summary = {"run_directory": str(journal.directory),
               "reason": final.get("finish_reason") or "experiment_limit",
               "experiments": final["attempts"],
               "champion_experiment_id": final["champion"],
               "champion_score": final["champion_score"],
               "best": best,
               "llm_usage": planner.usage(),
               "elapsed_s": max(0, clock() - started),
               "journal_records": len(final["experiment_journal"])}
    journal.event("stopped", reason=summary["reason"])
    journal.finish(summary)
    journal.report()
    return summary


# --- internal helpers -------------------------------------------------------

def _spec(experiment_id: str, proposal: Any) -> Any:
    from .contracts import ExperimentSpec

    return ExperimentSpec(experiment_id, proposal)


def _failed_result(spec, task, error: str) -> Any:
    from .contracts import ExperimentResult

    return ExperimentResult(spec.experiment_id, "failed", task.metric,
                            task.validation_id, error=error)


def _record(spec, status: str, score, duration_s: float, *, error: str = "") -> Dict[str, Any]:
    return {"experiment_id": spec.experiment_id, "title": spec.proposal.title,
            "algorithm": spec.proposal.algorithm, "parameters": spec.proposal.parameters,
            "status": status, "score": score, "duration_s": duration_s, "error": error}


def _best_context(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if state["champion_score"] is None:
        return None
    score = state["champion_score"]
    duration = next((r.get("duration_s", 0.0) for r in reversed(state["history"])
                     if r["experiment_id"] == state["champion"]), 0.0)
    return {"experiment_id": state["champion"], "score": score,
            "duration_s": duration}
