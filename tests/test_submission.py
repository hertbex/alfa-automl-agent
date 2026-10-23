"""Real filesystem checks for CSV validation and controller publication."""
import csv
import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from qwen_research import (ExperimentResult, ExperimentSpec, Hypothesis, QwenClient,
    QwenConfig, QwenPlanner, ResearchController, ResearchLimits, TaskSpec)
from qwen_research.submission import PredictionRule, SubmissionError, SubmissionPublisher, SubmissionSchema


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.artifacts = self.root / "artifacts"
        self.artifacts.mkdir()
        self.sample = self.root / "sample.csv"
        self.sample.write_text("id,target\n001,0\n002,0\n", encoding="utf-8")
        self.output = self.root / "published.csv"
        self.previous = b"id,target\n001,5\n002,6\n"
        self.output.write_bytes(self.previous)
        self.candidate = self.artifacts / "candidate.csv"
        self.candidate.write_text("id,target\n001,1.5\n002,2e1\n", encoding="utf-8")
        self.task = TaskSpec("current", "regression", "target", "RMSE", "minimize",
                             "split", ("catboost",))
        self.spec = ExperimentSpec("e001", Hypothesis("test", "observation", "hypothesis",
                                                  "catboost", {}, "effect"))
        self.result = ExperimentResult("e001", "succeeded", "RMSE", "split", score=1.,
                                      artifacts={"submission": str(self.candidate)})

    def publisher(self, **changes):
        schema = SubmissionSchema.from_sample(self.sample, id_columns=("id",),
                                              rules={"target": PredictionRule()})
        return SubmissionPublisher(self.task, schema, artifacts_root=self.artifacts,
                                   output_path=changes.get("output", self.output))

    def assert_rejected(self, content):
        self.candidate.write_text(content, encoding="utf-8")
        with self.assertRaises(SubmissionError):
            self.publisher()(self.spec, self.result)
        self.assertEqual(self.output.read_bytes(), self.previous)
        self.assertEqual(list(self.root.glob(".submission-*")), [])

    def test_valid_snapshot_matches_receipt_and_preserves_input(self):
        original = self.candidate.read_bytes()
        receipt = self.publisher()(self.spec, self.result)
        self.assertEqual(self.output.read_bytes(), original)
        self.assertEqual(self.candidate.read_bytes(), original)
        self.assertEqual(receipt.sha256, hashlib.sha256(original).hexdigest())
        self.assertEqual(receipt.rows, 2)
        self.assertEqual(receipt.size_bytes, len(original))

    def test_missing_extra_reordered_or_duplicate_columns_rejected(self):
        for header, row in [("id", "001"), ("id,target,extra", "001,1,x"),
                            ("target,id", "1,001"), ("id,id", "001,001")]:
            with self.subTest(header=header):
                self.assert_rejected(header + "\n" + row + "\n" + row + "\n")

    def test_missing_extra_and_empty_rows_rejected(self):
        for body in ("001,1\n", "001,1\n002,2\n003,3\n", "001,1\n\n002,2\n", ""):
            with self.subTest(body=body):
                self.assert_rejected("id,target\n" + body)

    def test_id_order_duplicates_and_leading_zero_loss_rejected(self):
        for body in ("002,1\n001,2\n", "001,1\n001,2\n", "1,1\n2,2\n"):
            with self.subTest(body=body):
                self.assert_rejected("id,target\n" + body)

    def test_nan_infinity_empty_and_non_numeric_predictions_rejected(self):
        for value in ("NaN", "inf", "-Infinity", "1e999", "", "true", "1_000", " 1", "1,2"):
            with self.subTest(value=value):
                self.assert_rejected("id,target\n001," + value + "\n002,2\n")

    def test_bom_and_quoted_cells_supported(self):
        # write_bytes keeps the CRLF bytes exact on every platform.
        self.candidate.write_bytes(
            '\ufeff"id","target"\r\n"001","1.5"\r\n"002","2"\r\n'.encode("utf-8"))
        self.publisher()(self.spec, self.result)
        self.assertEqual(self.output.read_bytes(), self.candidate.read_bytes())

    def test_string_class_labels_with_commas_are_not_numeric_coerced(self):
        self.sample.write_text('id,target\n001,placeholder\n002,placeholder\n')
        schema = SubmissionSchema.from_sample(self.sample, id_columns=("id",),
            rules={"target": PredictionRule("label", ("normal", "attack, type A"))})
        publisher = SubmissionPublisher(self.task, schema, artifacts_root=self.artifacts, output_path=self.output)
        self.candidate.write_text('id,target\n001,normal\n002,"attack, type A"\n')
        publisher(self.spec, self.result)
        accepted = self.output.read_bytes()
        self.candidate.write_text('id,target\n001,new-unknown-class\n002,normal\n')
        with self.assertRaisesRegex(SubmissionError, "Unknown class"):
            publisher(self.spec, self.result)
        self.assertEqual(self.output.read_bytes(), accepted)

    def test_probabilities_range_and_row_sum(self):
        self.sample.write_text('id,class_a,class_b\n001,0,0\n002,0,0\n')
        schema = SubmissionSchema.from_sample(self.sample, id_columns=("id",),
            rules={"class_a": PredictionRule("probability"), "class_b": PredictionRule("probability")},
            probability_sum_columns=("class_a", "class_b"))
        publisher = SubmissionPublisher(self.task, schema, artifacts_root=self.artifacts, output_path=self.output)
        self.candidate.write_text('id,class_a,class_b\n001,.3,.7\n002,0,1\n')
        publisher(self.spec, self.result)
        accepted = self.output.read_bytes()
        for values in (".3,.3", "-0.1,1.1", "NaN,1"):
            self.candidate.write_text('id,class_a,class_b\n001,' + values + '\n002,0,1\n')
            with self.assertRaises(SubmissionError):
                publisher(self.spec, self.result)
            self.assertEqual(self.output.read_bytes(), accepted)

    def test_changed_template_cannot_silently_change_expected_ids(self):
        publisher = self.publisher()
        self.sample.write_text("id,target\n001,0\n003,0\n")
        with self.assertRaisesRegex(SubmissionError, "template changed"):
            publisher(self.spec, self.result)
        self.assertEqual(self.output.read_bytes(), self.previous)

    def test_relative_artifact_path_is_relative_to_task_artifacts(self):
        result = replace(self.result, artifacts={"submission": "candidate.csv"})
        self.publisher()(self.spec, result)
        self.assertEqual(self.output.read_bytes(), self.candidate.read_bytes())

    def test_escape_missing_and_symlink_sources_rejected(self):
        import os
        outside = self.root / "outside.csv"
        outside.write_bytes(self.previous)
        sources = ["../outside.csv", str(outside), "missing.csv"]
        if hasattr(os, "symlink"):
            try:
                symlink = self.artifacts / "link.csv"
                symlink.symlink_to(self.candidate)
                sources.append(str(symlink))
            except OSError:
                pass  # symlink creation needs privileges on some platforms
        for source in sources:
            with self.subTest(source=source):
                with self.assertRaises(SubmissionError):
                    self.publisher()(self.spec, replace(self.result, artifacts={"submission": source}))
                self.assertEqual(self.output.read_bytes(), self.previous)

    @unittest.skipUnless(hasattr(__import__("os"), "mkfifo"), "POSIX-only named pipes")
    def test_source_cannot_be_a_fifo(self):
        import os
        fifo = self.artifacts / "candidate.fifo"
        os.mkfifo(fifo)
        with self.assertRaises(SubmissionError):
            self.publisher()(self.spec, replace(self.result, artifacts={"submission": str(fifo)}))
        self.assertEqual(self.output.read_bytes(), self.previous)

    def test_invalid_experiment_contract_or_missing_artifact_cannot_publish(self):
        for result in (replace(self.result, experiment_id="another"),
                       replace(self.result, metric="F1"), replace(self.result, validation_id="other"),
                       replace(self.result, status="failed", score=None),
                       replace(self.result, artifacts={})):
            with self.subTest(result=result):
                with self.assertRaises(SubmissionError):
                    self.publisher()(self.spec, result)
                self.assertEqual(self.output.read_bytes(), self.previous)

    def test_size_limit_preserves_current_output(self):
        publisher = self.publisher()
        with patch("qwen_research.submission.MAX_CSV_BYTES", len(self.sample.read_bytes())):
            self.candidate.write_text("id,target\n001,123456789\n002,123456789\n")
            with self.assertRaisesRegex(SubmissionError, "size limit"):
                publisher(self.spec, self.result)
        self.assertEqual(self.output.read_bytes(), self.previous)

    def test_replace_failure_preserves_previous_file(self):
        with patch("qwen_research.submission.os.replace", side_effect=OSError("private-details")):
            with self.assertRaises(SubmissionError) as caught:
                self.publisher()(self.spec, self.result)
        self.assertNotIn("private-details", str(caught.exception))
        self.assertEqual(self.output.read_bytes(), self.previous)
        self.assertEqual(list(self.root.glob(".submission-*")), [])

    def test_publishes_validated_copy_even_when_original_changes(self):
        publisher = self.publisher()
        expected = self.candidate.read_bytes()
        validate = publisher._validate_snapshot
        def change_source(snapshot, template):
            self.candidate.write_text("invalid candidate after snapshot")
            validate(snapshot, template)
        with patch.object(publisher, "_validate_snapshot", side_effect=change_source):
            publisher(self.spec, self.result)
        self.assertEqual(self.output.read_bytes(), expected)

    def test_rejects_output_over_template_or_candidate(self):
        with self.assertRaises(SubmissionError):
            self.publisher(output=self.sample)
        with self.assertRaises(SubmissionError):
            self.publisher(output=self.candidate)(self.spec, self.result)

    def test_malformed_or_ambiguous_template_configuration(self):
        for content in ("id,target\n001,0\n001,0\n", "id,target\n,0\n", "id,target\n", "id,id\n001,0\n"):
            self.sample.write_text(content)
            with self.assertRaises(SubmissionError):
                self.publisher()
        for rule in (("label", ()), ("number", ("a",)), ("unknown", ())):
            with self.assertRaises(SubmissionError):
                PredictionRule(*rule)

    def test_controller_retains_published_baseline_on_invalid_better_candidate(self):
        publisher = self.publisher()
        candidate = self.candidate
        class Runner:
            def run(inner, task, spec, *, timeout_s):
                content = "id,target\n001,4\n002,5\n" if spec.experiment_id == "e000" else "id,target\n001,1\n"
                candidate.write_text(content)
                return ExperimentResult(spec.experiment_id, "succeeded", task.metric,
                    task.validation_id, score=12. if spec.experiment_id == "e000" else 1.,
                    artifacts={"submission": str(candidate)})
        # Unit-test fixture only; no runnable demo or production fallback.
        replies = []
        for depth in (4, 8):
            replies.append({"choices": [{"message": {"content": json.dumps({
                "action": "experiment", "title": "test", "observation": "test",
                "hypothesis": "test", "algorithm": "catboost", "parameters": {"depth": depth},
                "expected_effect": "test", "feature_code": None})}, "finish_reason": "stop"}]})
        replies.append({"choices": [{"message": {"content": '{"action":"stop","reason":"test finished"}'},
                                     "finish_reason": "stop"}]})
        client = QwenClient(QwenConfig("test-only-key", "https://unit-test.invalid/v1", "Qwen3.8-27B"),
                            transport=Mock(side_effect=replies))
        summary = ResearchController(QwenPlanner(client), Runner(), run_directory=self.root / "runs",
            on_accept=publisher, limits=ResearchLimits(total_seconds=60, reserve_seconds=10)).run(self.task)
        self.assertEqual(summary.best_result.experiment_id, "e000")
        self.assertEqual(self.output.read_text(encoding="utf-8"), "id,target\n001,4\n002,5\n")
        events = [json.loads(line) for line in (Path(summary.run_directory) / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(sum(e["event"] == "publish_failed" for e in events), 2)
        champion = json.loads((Path(summary.run_directory) / "champion.json").read_text(encoding="utf-8"))
        self.assertEqual(champion["result"]["experiment_id"], "e000")


if __name__ == "__main__":
    unittest.main()
