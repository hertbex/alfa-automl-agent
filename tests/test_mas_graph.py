"""Etap 5: integration tests for the StateGraph AutoResearch orchestrator.

Only isolated fixtures live here; they verify graph wiring, routing and
invariants on stub components. They do not exercise the real Qwen API or real
training.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from qwen_research.client import APIError, LLMBudgetExceeded
from qwen_research.contracts import (ContractError, Decision, ExperimentResult,
                                     Hypothesis, ResearchLimits, TaskSpec)
from qwen_research.journal import Journal, Redactor
from qwen_research.mas_graph import LANGGRAPH_AVAILABLE, build_research_graph, run_research


TASK = TaskSpec("synthetic-regression", "regression", "y", "RMSE", "minimize",
                "fixed-split", ("catboost", "lightgbm"))

BASELINE_HYPOTHESIS = Hypothesis("Baseline", "Default model", "Guaranteed start",
                                 "baseline", {}, "Fixed starting point")
GOOD_HYPOTHESIS = Hypothesis("Lower LR", "Slower learning", "Better generalization",
                             "catboost", {"learning_rate": 0.03}, "Should improve")
BAD_HYPOTHESIS = Hypothesis("Deeper trees", "More depth", "May overfit",
                            "catboost", {"depth": 10}, "Should not improve")


class StubPlanner:
    """Deterministic Agent 3 stub: no LLM, scripted decisions."""

    def __init__(self, decisions, fail_first_propose=False, error=None):
        self.decisions = list(decisions)
        self.calls = 0
        self.fail_first_propose = fail_first_propose
        self.error = error
        self.redactor = Redactor()

    def propose(self, task, history, best, *, deadline, remaining_s, feedback=None):
        self.calls += 1
        if self.error is not None:
            raise self.error
        if self.fail_first_propose and self.calls == 1:
            # planner.propose surfaces decision-contract violations as ContractError
            raise ContractError("simulated invalid JSON")
        if not self.decisions:
            return Decision("stop", reason="no more ideas")
        return self.decisions.pop(0)

    def usage(self):
        return {"requests": self.calls, "prompt_tokens": 0,
                "completion_tokens": 0, "usage_responses": 0}


class StubRunner:
    """Agent 2 stub over the ExperimentRunner protocol: scripted results."""

    def __init__(self, scores):
        self.scores = list(scores)
        self.started = []

    def run(self, task, spec, *, timeout_s):
        self.started.append(spec.proposal.algorithm)
        score = self.scores.pop(0) if self.scores else 1.0
        return ExperimentResult(spec.experiment_id, "succeeded", task.metric,
                                task.validation_id, score=score,
                                duration_s=0.01)


class StubPublisher:
    def __init__(self):
        self.published = []

    def __call__(self, spec, result):
        self.published.append((spec.experiment_id, result.score))


def make_task_env(tmp_path: Path):
    journal = Journal(tmp_path / "run", TASK.task_id, Redactor())
    return journal


def limits(**overrides):
    values = dict(total_seconds=600.0, reserve_seconds=60.0,
                  max_experiment_seconds=120.0, max_experiments=4,
                  max_repairs_per_experiment=1, max_format_repairs=1,
                  max_duplicate_proposals=2, min_improvement=1e-6)
    values.update(overrides)
    return ResearchLimits(**values)


def stop_decision():
    return Decision("stop", reason="nothing left")


def experiment_decision(hypothesis):
    return Decision("experiment", proposal=hypothesis)


def test_baseline_runs_before_first_llm_call(tmp_path):
    planner = StubPlanner([stop_decision()])
    runner = StubRunner([0.5])
    publisher = StubPublisher()
    summary = run_research(planner, runner, publisher, make_task_env(tmp_path),
                           task=TASK, limits=limits(), engine="fallback")
    # Baseline (reserved action) must be trained before Agent 3 is consulted.
    assert runner.started == ["baseline"]
    assert planner.calls == 1
    assert summary["reason"] == "planner_stop"
    assert summary["experiments"] == 1
    assert summary["champion_score"] == pytest.approx(0.5)


def test_experiment_journal_accumulates_across_iterations(tmp_path):
    planner = StubPlanner([experiment_decision(GOOD_HYPOTHESIS), stop_decision()])
    runner = StubRunner([0.5, 0.4])
    publisher = StubPublisher()
    summary = run_research(planner, runner, publisher, make_task_env(tmp_path),
                           task=TASK, limits=limits(), engine="fallback")
    # baseline + one hypothesis
    assert summary["journal_records"] == 2
    assert summary["champion_score"] == pytest.approx(0.4)
    assert summary["reason"] == "planner_stop"


def test_publish_only_on_real_improvement(tmp_path):
    planner = StubPlanner([experiment_decision(BAD_HYPOTHESIS), stop_decision()])
    runner = StubRunner([0.5, 0.6])  # second hypothesis is worse (minimize)
    publisher = StubPublisher()
    run_research(planner, runner, publisher, make_task_env(tmp_path),
                 task=TASK, limits=limits(), engine="fallback")
    assert publisher.published == [("e000", 0.5)]


def test_improvement_republishes_champion(tmp_path):
    planner = StubPlanner([experiment_decision(GOOD_HYPOTHESIS), stop_decision()])
    runner = StubRunner([0.5, 0.3])
    publisher = StubPublisher()
    run_research(planner, runner, publisher, make_task_env(tmp_path),
                 task=TASK, limits=limits(), engine="fallback")
    assert publisher.published == [("e000", 0.5), ("e001", 0.3)]


def test_max_experiments_limit_ends_cycle(tmp_path):
    planner = StubPlanner([experiment_decision(Hypothesis(f"H{i}", "t", "h",
                                                          "catboost", {"iter": i}, "e"))
                           for i in range(10)])
    runner = StubRunner([0.5, 0.49, 0.48, 0.47])
    publisher = StubPublisher()
    summary = run_research(planner, runner, publisher, make_task_env(tmp_path),
                           task=TASK, limits=limits(max_experiments=3),
                           engine="fallback")
    assert summary["reason"] == "experiment_limit"
    assert summary["experiments"] == 3


def test_deadline_finishes_research(tmp_path):
    now = {"t": 0.0}

    def clock():
        return now["t"]

    planner = StubPlanner([experiment_decision(GOOD_HYPOTHESIS), stop_decision()])

    def slow_run(self, task, spec, *, timeout_s):  # burns the whole budget
        now["t"] += 10_000.0
        return ExperimentResult(spec.experiment_id, "succeeded", task.metric,
                                task.validation_id, score=0.5, duration_s=0.01)

    runner = StubRunner([0.5, 0.4])
    runner.run = slow_run.__get__(runner, StubRunner)
    publisher = StubPublisher()
    summary = run_research(planner, runner, publisher, make_task_env(tmp_path),
                           task=TASK, limits=limits(), clock=clock, engine="fallback")
    assert summary["reason"] == "research_deadline"


def test_duplicate_proposals_end_cycle(tmp_path):
    duplicate = experiment_decision(GOOD_HYPOTHESIS)
    planner = StubPlanner([experiment_decision(GOOD_HYPOTHESIS), duplicate, duplicate,
                           stop_decision()])
    runner = StubRunner([0.5, 0.4])
    publisher = StubPublisher()
    summary = run_research(planner, runner, publisher, make_task_env(tmp_path),
                           task=TASK, limits=limits(max_duplicate_proposals=2),
                           engine="fallback")
    assert summary["reason"] == "duplicate_limit"
    assert summary["experiments"] == 2


def test_format_repair_retry_then_stop(tmp_path):
    planner = StubPlanner([stop_decision()], fail_first_propose=True)
    runner = StubRunner([0.5])
    publisher = StubPublisher()
    summary = run_research(planner, runner, publisher, make_task_env(tmp_path),
                           task=TASK, limits=limits(max_format_repairs=1),
                           engine="fallback")
    assert planner.calls == 2  # one failed attempt + one bounded repair
    assert summary["reason"] == "planner_stop"


def test_failed_runner_result_is_a_hypothesis_failure_not_a_crash(tmp_path):
    class FailingRunner(StubRunner):
        def run(self, task, spec, *, timeout_s):
            if spec.proposal.algorithm == "baseline":
                return ExperimentResult(spec.experiment_id, "failed", task.metric,
                                        task.validation_id, error="boom")
            return ExperimentResult(spec.experiment_id, "succeeded", task.metric,
                                    task.validation_id, score=0.4, duration_s=0.01)

    planner = StubPlanner([experiment_decision(GOOD_HYPOTHESIS), stop_decision()])
    runner = FailingRunner([])
    publisher = StubPublisher()
    summary = run_research(planner, runner, publisher, make_task_env(tmp_path),
                           task=TASK, limits=limits(), engine="fallback")
    # Baseline failed but the loop continued and the hypothesis became champion.
    assert summary["reason"] == "planner_stop"
    assert summary["champion_score"] == pytest.approx(0.4)
    assert publisher.published == [("e001", 0.4)]


def test_graph_is_buildable_without_langgraph(tmp_path):
    journal = make_task_env(tmp_path)
    graph = build_research_graph(StubPlanner([stop_decision()]), StubRunner([0.5]),
                                 StubPublisher(), journal, task=TASK,
                                 limits=limits(), engine="fallback")
    final = graph.invoke({
        "task": TASK, "limits": limits(),
        "deadline": 1e18, "clock": (lambda: 0.0),
        "attempts": 0, "duplicates": 0, "repairs_used": 0,
        "seen": set(), "history": [], "experiment_journal": [],
        "champion": None, "champion_score": None, "pending_repair": None,
        "decision": None, "finish_reason": None,
    }, config={"recursion_limit": 20})
    assert final["finish_reason"] == "planner_stop"
    assert len(final["experiment_journal"]) == 1


def test_langgraph_engine_if_available(tmp_path):
    if not LANGGRAPH_AVAILABLE:
        pytest.skip("langgraph is not installed in this environment")
    journal = make_task_env(tmp_path)
    summary = run_research(StubPlanner([experiment_decision(GOOD_HYPOTHESIS),
                                        stop_decision()]),
                           StubRunner([0.5, 0.4]), StubPublisher(), journal,
                           task=TASK, limits=limits(), engine="langgraph")
    assert summary["reason"] == "planner_stop"
    assert summary["champion_score"] == pytest.approx(0.4)


@pytest.mark.parametrize("engine", ["fallback", pytest.param(
    "langgraph", marks=pytest.mark.skipif(not LANGGRAPH_AVAILABLE,
    reason="langgraph is not installed in this environment"))])
def test_single_experiment_budget_never_calls_the_llm(tmp_path, engine):
    # REVIEW P1: with max_experiments=1 the baseline spends the whole budget,
    # so the critic (an LLM call) must never run. Verified on both engines.
    planner = StubPlanner([experiment_decision(GOOD_HYPOTHESIS)] * 5)
    runner = StubRunner([0.5])
    publisher = StubPublisher()
    summary = run_research(planner, runner, publisher, make_task_env(tmp_path),
                           task=TASK, limits=limits(max_experiments=1),
                           engine=engine)
    assert summary["experiments"] == 1
    assert planner.calls == 0
    assert summary["reason"] == "experiment_limit"
    assert summary["champion_score"] == pytest.approx(0.5)


@pytest.mark.parametrize("engine", ["fallback", pytest.param(
    "langgraph", marks=pytest.mark.skipif(not LANGGRAPH_AVAILABLE,
    reason="langgraph is not installed in this environment"))])
def test_api_error_stops_with_real_cause_instead_of_json_repair(tmp_path, engine):
    # REVIEW P1: a 401 from the proxy is an access problem, not malformed JSON;
    # it must stop the loop as llm_unavailable without repair retries.
    planner = StubPlanner([], error=APIError(401))
    runner = StubRunner([0.5])
    publisher = StubPublisher()
    summary = run_research(planner, runner, publisher, make_task_env(tmp_path),
                           task=TASK, limits=limits(max_format_repairs=3),
                           engine=engine)
    assert planner.calls == 1
    assert summary["reason"] == "llm_unavailable"
    events = (make_event_list(tmp_path))
    assert any(record["event"] == "llm_error" for record in events)


def test_budget_exceeded_stops_with_real_cause(tmp_path):
    planner = StubPlanner([], error=LLMBudgetExceeded("daily budget exhausted"))
    runner = StubRunner([0.5])
    publisher = StubPublisher()
    summary = run_research(planner, runner, publisher, make_task_env(tmp_path),
                           task=TASK, limits=limits(max_format_repairs=3),
                           engine="fallback")
    assert planner.calls == 1
    assert summary["reason"] == "llm_or_time_budget"


def make_event_list(tmp_path: Path):
    import json
    run_dirs = list((tmp_path / "run").iterdir())
    assert len(run_dirs) == 1
    lines = (run_dirs[0] / "events.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_journal_keeps_controller_event_contract(tmp_path):
    # REVIEW P2: dashboards and run summaries read the controller's journal
    # contract; the graph must emit the same lifecycle events and summary.
    planner = StubPlanner([experiment_decision(GOOD_HYPOTHESIS), stop_decision()])
    runner = StubRunner([0.5, 0.4])
    publisher = StubPublisher()
    summary = run_research(planner, runner, publisher, make_task_env(tmp_path),
                           task=TASK, limits=limits(), engine="fallback")
    events = make_event_list(tmp_path)
    kinds = [record["event"] for record in events]
    for required in ("started", "experiment_started", "experiment_result",
                     "accepted", "stopped"):
        assert required in kinds, kinds
    started = next(record for record in events if record["event"] == "started")
    assert started["data"]["task"]["metric"] == "RMSE"
    assert "limits" in started["data"]
    result = next(record for record in events if record["event"] == "experiment_result")
    assert result["data"]["result"]["experiment_id"] == "e000"
    stopped = next(record for record in events if record["event"] == "stopped")
    assert stopped["data"]["reason"] == summary["reason"]
    run_dirs = list((tmp_path / "run").iterdir())
    assert (run_dirs[0] / "summary.json").is_file()
    report = (run_dirs[0] / "report.md").read_text(encoding="utf-8")
    assert "e000" in report and "Причина завершения" in report
