"""T24 guard tests: curriculum presets behind a flag for live-LLM runs.

The default must keep serving deterministic presets (platform behaviour);
`enabled=False` / AUTOML_CURRICULUM=off must hand control to the wrapped
planner from the first experiment; and a live proposal that repeats an
already-executed preset must be caught by the controller duplicate guard
instead of retraining.
"""
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from qwen_research.contracts import Decision, Hypothesis, ResearchLimits, TaskSpec
from qwen_research.controller import ResearchController
from qwen_research.planner import CurriculumPlanner, QwenPlanner, build_curriculum
from qwen_research.train import resolve_curriculum


ALLOWED = ("catboost", "lightgbm", "xgboost", "hist_gradient_boosting",
           "random_forest", "linear")


def task_spec():
    return TaskSpec("t24", "regression", "target", "RMSE", "minimize",
                    "fixed-split", ALLOWED)


class InnerRecorder:
    """Stands in for QwenPlanner: records calls, answers with one decision."""

    def __init__(self, answer):
        self.redactor = SimpleNamespace(clean=lambda value: value)
        self.answer = answer
        self.calls = 0

    def propose(self, task, history, best, *, deadline, remaining_s, feedback=None):
        self.calls += 1
        return self.answer

    def usage(self):
        return {"requests": self.calls, "prompt_tokens": 0, "completion_tokens": 0,
                "usage_responses": 0}


class CurriculumFlagTests(unittest.TestCase):
    def presets(self):
        queue = build_curriculum("regression", ALLOWED)
        self.assertTrue(queue, "the regression curriculum must stay non-empty")
        return queue

    def test_default_enabled_serves_presets_before_the_llm(self):
        queue = self.presets()
        inner = InnerRecorder(None)
        planner = CurriculumPlanner(inner, task_type="regression", allowed=ALLOWED)
        self.assertTrue(planner.enabled)
        served = []
        while planner._queue:
            decision = planner.propose(task_spec(), [], None, deadline=1.0,
                                       remaining_s=10.0)
            self.assertIsInstance(decision, Decision)
            served.append(decision.proposal)
        self.assertEqual(len(served), len(queue))
        # The wrapped planner is only consulted after the queue empties.
        self.assertEqual(inner.calls, 0)
        planner.propose(task_spec(), [], None, deadline=1.0, remaining_s=10.0)
        self.assertEqual(inner.calls, 1)

    def test_disabled_curriculum_delegates_immediately(self):
        queue = self.presets()
        inner = InnerRecorder(Decision("stop", reason="done"))
        planner = CurriculumPlanner(inner, task_type="regression", allowed=ALLOWED,
                                    enabled=False)
        self.assertFalse(planner.enabled)
        self.assertEqual(planner._queue, [])
        decision = planner.propose(task_spec(), [], None, deadline=1.0,
                                   remaining_s=10.0)
        self.assertEqual(decision.action, "stop")
        self.assertEqual(inner.calls, 1)


class ResolveCurriculumTests(unittest.TestCase):
    def tearDown(self):
        os.environ.pop("AUTOML_CURRICULUM", None)

    def test_default_is_on_and_only_off_disables(self):
        self.assertTrue(resolve_curriculum(None))
        self.assertTrue(resolve_curriculum("on"))
        self.assertFalse(resolve_curriculum("off"))

    def test_env_and_cli_precedence(self):
        os.environ["AUTOML_CURRICULUM"] = "off"
        self.assertFalse(resolve_curriculum(None))
        self.assertTrue(resolve_curriculum("on"), "the CLI flag overrides the env")
        os.environ["AUTOML_CURRICULUM"] = "ON"
        self.assertTrue(resolve_curriculum(None), "only the exact 'off' disables")
        os.environ["AUTOML_CURRICULUM"] = " off "
        self.assertFalse(resolve_curriculum(None), "surrounding whitespace is ignored")


class DuplicatePresetGuardTests(unittest.TestCase):
    """A live proposal repeating an executed preset must not retrain."""

    def test_controller_rejects_a_repeat_of_the_executed_preset(self):
        import tempfile
        preset = build_curriculum("regression", ALLOWED)[0]
        self.assertEqual(preset.algorithm, "catboost")

        class AlternatingPlanner:
            """Serves the preset once, then repeats it from the 'LLM'."""

            def __init__(self):
                self.redactor = SimpleNamespace(clean=lambda value: value)
                self.served_preset = False

            def propose(self, task, history, best, *, deadline, remaining_s,
                        feedback=None):
                if not self.served_preset:
                    self.served_preset = True
                    return Decision("experiment", proposal=preset)
                return Decision("experiment", proposal=preset)

            def usage(self):
                return {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0,
                        "usage_responses": 0}

        class CountingRunner:
            def __init__(self):
                self.executed = 0
                self.preset_runs = 0

            def run(self, task, spec, *, timeout_s):
                self.executed += 1
                if spec.proposal.algorithm == preset.algorithm:
                    self.preset_runs += 1
                from qwen_research.contracts import ExperimentResult
                return ExperimentResult(spec.experiment_id, "succeeded",
                                        task.metric, task.validation_id, score=10.0)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            runner = CountingRunner()
            control = ResearchController(
                AlternatingPlanner(), runner, run_directory=Path(directory),
                limits=ResearchLimits(total_seconds=100, reserve_seconds=10,
                                      max_experiments=5, max_duplicate_proposals=1),
                on_accept=lambda spec, result: None)
            summary = control.run(task_spec())
        # One baseline run plus exactly one preset training; the repeated
        # proposal is refused by the duplicate guard without retraining.
        self.assertEqual(runner.preset_runs, 1,
                         "the repeated preset must not retrain")
        self.assertEqual(runner.executed, 2, "baseline + single preset execution")
        self.assertEqual(summary.reason, "duplicate_limit")


if __name__ == "__main__":
    unittest.main()
