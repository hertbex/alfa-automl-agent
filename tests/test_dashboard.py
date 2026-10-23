"""Behavior checks for journal reconstruction and safe portable export."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from qwen_research.dashboard import DashboardError, export_dashboard, read_run, render_html
from qwen_research.journal import Journal, Redactor


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.journal = Journal(self.root, "task", Redactor())
        self.task = {"task_id": "task", "metric": "RMSE", "direction": "minimize",
                     "validation_id": "fixed", "description": "Test task"}

    def start(self, direction="minimize"):
        self.task["direction"] = direction
        self.journal.event("started", task=self.task)

    def experiment(self, ident, score, decision="accepted", **kwargs):
        self.journal.event("experiment_started", spec={"experiment_id": ident,
            "proposal": {"title": "Hypothesis " + ident, "algorithm": "catboost",
                         "parameters": {"depth": 4}, "hypothesis": "Test a change"}})
        self.journal.event("experiment_result", result={"experiment_id": ident,
            "metric": "RMSE", "validation_id": kwargs.get("validation_id", "fixed"),
            "status": kwargs.get("status", "succeeded"), "score": score,
            "duration_s": .1, "error": kwargs.get("error", ""), "diagnostics": {}})
        if decision:
            self.journal.event(decision, experiment_id=ident, score=score,
                               error=kwargs.get("publish_error", ""))

    def load(self):
        return read_run(self.journal.directory)

    def test_published_champion_wins_over_better_unpublished_score(self):
        self.start()
        self.experiment("e000", 12.)
        self.experiment("e001", 11.)
        self.experiment("e002", 9., "publish_failed", publish_error="disk full")
        self.experiment("e003", 11.5, "rejected")
        self.journal.event("stopped", reason="experiment_limit")
        data = self.load()
        self.assertEqual(data["timeline"][-1]["best_id"], "e001")
        self.assertTrue(data["finished"])
        self.assertEqual(data["experiments"][2]["decision_error"], "disk full")
        self.assertEqual(data["warnings"], [])

    def test_maximization_and_false_accept_do_not_regress_champion(self):
        self.start("maximize")
        self.experiment("e000", .6)
        self.experiment("e001", .8)
        self.experiment("e002", .7)
        data = self.load()
        self.assertEqual(data["timeline"][-1]["best_id"], "e001")
        self.assertIn("ухудшение", " ".join(data["warnings"]))

    def test_replay_champion_changes_after_acceptance_only(self):
        self.start()
        self.experiment("e000", 12.)
        self.experiment("e001", 11.)
        data = self.load()
        result = data["timeline"][-2]
        accepted = data["timeline"][-1]
        self.assertEqual(result["event"], "experiment_result")
        self.assertEqual(result["best_id"], "e000")
        self.assertEqual(accepted["best_id"], "e001")
        self.assertGreater(data["experiments"][1]["decision_seq"], result["seq"])

    def test_running_and_partial_record_remain_readable(self):
        self.start()
        self.experiment("e000", 12.)
        with (self.journal.directory / "events.jsonl").open("ab") as stream:
            stream.write(b'{"seq":5,"unfinished":')
        data = self.load()
        self.assertFalse(data["finished"])
        self.assertEqual(data["timeline"][-1]["best_id"], "e000")
        self.assertIn("незавершённая", data["warnings"][0])

    def test_corrupt_middle_is_visible_as_warning(self):
        self.start()
        with (self.journal.directory / "events.jsonl").open("ab") as stream:
            stream.write(b'broken JSON\n')
        self.experiment("e000", 12.)
        data = self.load()
        self.assertEqual(data["timeline"][-1]["best_id"], "e000")
        self.assertIn("повреждённый", data["warnings"][0])

    def test_mixed_tasks_are_not_combined(self):
        self.start()
        other = Journal(self.root, "other-task", Redactor())
        other.event("started", task=dict(self.task, task_id="other-task"))
        with (self.journal.directory / "events.jsonl").open("ab") as stream:
            stream.write((other.directory / "events.jsonl").read_bytes())
        with self.assertRaisesRegex(DashboardError, "смешаны"):
            self.load()

    def test_changed_evaluation_contract_cannot_be_champion(self):
        self.start()
        self.experiment("e000", 12.)
        self.experiment("e001", 1., validation_id="leaky-new-split")
        data = self.load()
        self.assertEqual(data["timeline"][-1]["best_id"], "e000")
        self.assertEqual(data["experiments"][1]["status"], "invalid")
        self.assertTrue(data["warnings"])

    def test_invalid_result_and_retry_lineage_are_preserved(self):
        self.start()
        self.journal.event("experiment_started", spec={"experiment_id": "e000",
                           "proposal": {"title": "baseline"}})
        self.journal.event("invalid_result", experiment_id="e000", error="wrong score")
        data = self.load()
        self.assertEqual(data["experiments"][0]["status"], "invalid")
        self.assertEqual(data["experiments"][0]["decision_error"], "wrong score")
        self.assertIsNone(data["timeline"][-1]["best_id"])

    def test_duplicate_event_is_ignored_not_double_counted(self):
        self.start()
        self.experiment("e000", 12.)
        path = self.journal.directory / "events.jsonl"
        last = path.read_bytes().splitlines()[-1]
        with path.open("ab") as stream:
            stream.write(last + b"\n")
        data = self.load()
        self.assertEqual(len(data["timeline"]), 4)
        self.assertIn("номер", data["warnings"][0])

    def test_usage_is_cumulative_and_absence_is_not_zero(self):
        self.start()
        self.assertEqual(self.load()["timeline"][-1]["usage"], {})
        self.journal.event("llm_usage", usage={"requests": 3, "prompt_tokens": 500,
                                              "completion_tokens": 50, "usage_responses": 2})
        self.journal.event("llm_error", usage={"requests": 4, "prompt_tokens": 500})
        data = self.load()
        self.assertEqual(data["timeline"][-1]["usage"]["requests"], 4)
        self.assertEqual(data["timeline"][-1]["usage"]["completion_tokens"], 50)

    def test_html_escapes_script_closing_and_redacts_credentials(self):
        self.start()
        # Inject raw legacy input, bypassing the writer's redactor on purpose.
        record = {"seq": 2, "run_id": self.journal.run_id, "task_id": "task",
            "event": "llm_error", "data": {"error": "</script><script>alert(1)</script> TEST_PRIVATE_KEY",
                                             "authorization": "private-credential"}}
        with (self.journal.directory / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        with patch.dict(os.environ, {"OPENAI_API_KEY": "TEST_PRIVATE_KEY"}):
            html = render_html(self.load())
        self.assertNotIn("TEST_PRIVATE_KEY", html)
        self.assertNotIn("private-credential", html)
        self.assertNotIn("</script><script>alert", html)
        self.assertIn("\\u003c/script\\u003e", html)
        self.assertIn("connect-src 'none'", html)
        self.assertNotIn("innerHTML", html)

    def test_nonfinite_and_duplicate_json_are_skipped(self):
        self.start()
        path = self.journal.directory / "events.jsonl"
        for value in ('NaN', '1e999', 'Infinity'):
            with path.open("a") as stream:
                stream.write('{"seq":2,"data":{"x":' + value + '}}\n')
        with path.open("a") as stream:
            stream.write('{"seq":2,"seq":3,"data":{}}\n')
        data = self.load()
        self.assertEqual(len(data["warnings"]), 4)
        render_html(data)

    def test_failed_export_preserves_existing_file_and_journal(self):
        self.start()
        output = self.root / "dashboard.html"
        output.write_text("previous dashboard")
        journal_before = (self.journal.directory / "events.jsonl").read_bytes()
        with patch("qwen_research.dashboard.os.replace", side_effect=OSError("disk error")):
            with self.assertRaises(OSError):
                export_dashboard(self.journal.directory, output)
        self.assertEqual(output.read_text(encoding="utf-8"), "previous dashboard")
        self.assertEqual((self.journal.directory / "events.jsonl").read_bytes(), journal_before)
        self.assertEqual(list(self.root.glob(".dashboard-*")), [])

    def test_missing_journal_and_size_limits_have_clear_errors(self):
        with self.assertRaises(DashboardError):
            read_run(self.root / "missing")
        self.start()
        with patch("qwen_research.dashboard.MAX_BYTES", 10):
            with self.assertRaisesRegex(DashboardError, "лимит"):
                self.load()
        with self.assertRaisesRegex(DashboardError, "расширение"):
            export_dashboard(self.journal.directory, self.root / "events.jsonl")

    def test_later_events_cannot_change_a_stopped_run(self):
        self.start()
        self.experiment("e000", 12.)
        self.journal.event("stopped", reason="planner_stop")
        self.experiment("e001", 1.)
        data = self.load()
        self.assertEqual(len(data["experiments"]), 1)
        self.assertEqual(data["timeline"][-1]["event"], "stopped")
        self.assertTrue(data["warnings"])


if __name__ == "__main__":
    unittest.main()
