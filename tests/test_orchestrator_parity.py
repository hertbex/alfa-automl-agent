"""T18 parity: the StateGraph orchestrator must reproduce the controller.

Both orchestrators run the same scripted planner/runner/publisher stubs; the
journal event sequence, the champion and the stop reason must match. These
are isolated fixtures: no LLM, no real training.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from qwen_research.contracts import (Decision, ExperimentResult, Hypothesis,
                                     ResearchLimits, TaskSpec)
from qwen_research.controller import ResearchController, ResearchSummary
from qwen_research.journal import Journal, Redactor
from qwen_research.mas_graph import run_research

TASK = TaskSpec("parity-regression", "regression", "y", "RMSE", "minimize",
                "fixed-split", ("catboost",))

BASELINE = Hypothesis("Baseline", "Default model", "Guaranteed start",
                      "baseline", {}, "Fixed starting point")
GOOD = Hypothesis("Lower LR", "Slower learning", "Better generalization",
                  "catboost", {"learning_rate": 0.03}, "Should improve")
BAD = Hypothesis("Deeper trees", "More depth", "May overfit",
                 "catboost", {"depth": 10}, "Should not improve")


class StubPlanner:
    def __init__(self, decisions):
        self.decisions = list(decisions)
        self.calls = 0
        self.redactor = Redactor()

    def propose(self, task, history, best, *, deadline, remaining_s, feedback=None):
        self.calls += 1
        if not self.decisions:
            return Decision("stop", reason="no more ideas")
        return self.decisions.pop(0)

    def usage(self):
        return {"requests": self.calls, "prompt_tokens": 0,
                "completion_tokens": 0, "usage_responses": 0}


class StubRunner:
    """Scripted outcomes: None means a failed experiment."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.started = []

    def run(self, task, spec, *, timeout_s):
        self.started.append(spec.proposal.algorithm)
        outcome = self.outcomes.pop(0) if self.outcomes else None
        if outcome is None:
            return ExperimentResult(spec.experiment_id, "failed", task.metric,
                                    task.validation_id, error="scripted failure")
        return ExperimentResult(spec.experiment_id, "succeeded", task.metric,
                                task.validation_id, score=outcome, duration_s=0.01)


def limits():
    return ResearchLimits(total_seconds=600.0, reserve_seconds=60.0,
                          max_experiment_seconds=120.0, max_experiments=4,
                          max_repairs_per_experiment=1, max_format_repairs=1,
                          max_duplicate_proposals=2, min_improvement=1e-6)


def event_types(journal_directory: Path):
    lines = (journal_directory / "events.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["event"] for line in lines]


def run_controller(tmp_path, planner, runner, on_baseline_failed=None):
    controller = ResearchController(planner, runner, run_directory=tmp_path / "controller",
                                    limits=limits(), on_baseline_failed=on_baseline_failed)
    return controller.run(TASK)


def run_graph(tmp_path, planner, runner):
    journal = Journal(tmp_path / "graph", TASK.task_id, planner.redactor)
    published = []
    raw = run_research(planner, runner, lambda spec, result: published.append(
        (spec.experiment_id, result.score)), journal, task=TASK, limits=limits(),
        engine="fallback")
    return raw, journal.directory, published


def test_happy_path_matches_controller(tmp_path):
    controller_summary = run_controller(tmp_path, StubPlanner(
        [Decision("experiment", proposal=GOOD), Decision("stop", reason="done")]),
        StubRunner([0.5, 0.4]))
    raw, graph_journal, published = run_graph(tmp_path, StubPlanner(
        [Decision("experiment", proposal=GOOD), Decision("stop", reason="done")]),
        StubRunner([0.5, 0.4]))
    assert controller_summary.reason == raw["reason"] == "planner_stop"
    assert controller_summary.experiments == raw["experiments"] == 2
    assert controller_summary.best_result.score == pytest.approx(0.4)
    assert raw["champion_score"] == pytest.approx(0.4)
    assert controller_summary.best_spec.experiment_id == raw["champion_experiment_id"]
    assert published == [("e000", 0.5), ("e001", 0.4)]
    # The adapter contract in train.py maps run_research's dict onto
    # ResearchSummary; these keys must exist for that mapping to stay valid.
    assert {"run_directory", "reason", "experiments", "elapsed_s",
            "llm_usage"} <= set(raw)
    assert event_types(Path(controller_summary.run_directory)) == \
        event_types(graph_journal)


def test_improvement_gate_matches_controller(tmp_path):
    controller_summary = run_controller(tmp_path, StubPlanner(
        [Decision("experiment", proposal=BAD), Decision("stop", reason="done")]),
        StubRunner([0.5, 0.6]))
    raw, graph_journal, published = run_graph(tmp_path, StubPlanner(
        [Decision("experiment", proposal=BAD), Decision("stop", reason="done")]),
        StubRunner([0.5, 0.6]))
    assert controller_summary.best_result.score == pytest.approx(0.5)
    assert raw["champion_score"] == pytest.approx(0.5)
    assert raw["champion_experiment_id"] == "e000"
    assert published == [("e000", 0.5)]
    assert event_types(Path(controller_summary.run_directory)) == event_types(graph_journal)


def test_baseline_failure_repair_matches_controller(tmp_path):
    fallback_calls = {"controller": 0}

    def on_baseline_failed():
        fallback_calls["controller"] += 1

    controller_summary = run_controller(tmp_path, StubPlanner(
        [Decision("experiment", proposal=GOOD), Decision("stop", reason="done")]),
        StubRunner([None, 0.42]), on_baseline_failed=on_baseline_failed)
    assert fallback_calls["controller"] == 1
    raw, graph_journal, published = run_graph(tmp_path, StubPlanner(
        [Decision("experiment", proposal=GOOD), Decision("stop", reason="done")]),
        StubRunner([None, 0.42]))
    assert controller_summary.reason == raw["reason"] == "planner_stop"
    assert controller_summary.best_result.score == pytest.approx(0.42)
    assert raw["champion_score"] == pytest.approx(0.42)
    assert controller_summary.best_spec.experiment_id == raw["champion_experiment_id"]
    # The controller emits one extra event the graph has no hook for
    # (baseline_fallback_published); every other event lines up.
    controller_events = event_types(Path(controller_summary.run_directory))
    graph_events = event_types(graph_journal)
    assert controller_events.count("baseline_fallback_published") == 1
    assert [e for e in controller_events if e != "baseline_fallback_published"] == graph_events
