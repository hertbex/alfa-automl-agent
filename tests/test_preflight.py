import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from qwen_research.journal import Journal, Redactor
from qwen_research.preflight import PreflightError, check, export_report, load_config, write_config
from qwen_research.submission import PredictionRule, SubmissionError, SubmissionSchema, inspect_submission


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.sample = self.root / "sample.csv"
        self.sample.write_text("id,target\n001,0\n002,0\n")
        self.csv = self.root / "submission.csv"
        self.csv.write_text("id,target\n001,3\n002,4\n")
        self.schema = SubmissionSchema.from_sample(self.sample, id_columns=("id",),
                                                  rules={"target": PredictionRule()})
        self.config = self.root / "trusted.json"
        write_config(self.schema, "task", self.config)

    def journal(self, task_id="task", finished=False):
        journal = Journal(self.root / "runs", task_id, Redactor())
        journal.event("started", task={"task_id": task_id, "metric": "RMSE",
                                       "direction": "minimize", "validation_id": "fixed"})
        if finished:
            journal.event("stopped", reason="planner_stop")
        return journal

    def test_valid_csv_with_interrupted_run_is_still_inspected(self):
        journal = self.journal()
        report = check(self.config, self.csv, journal.directory)
        self.assertTrue(report["csv_format_valid"])
        self.assertEqual(report["exit_code"], 0)
        self.assertEqual(report["journal"]["state"], "incomplete")
        self.assertIn("interrupted_run", [x["code"] for x in report["findings"]])

    def test_bad_csv_after_completed_run_cannot_pass(self):
        journal = self.journal(finished=True)
        self.csv.write_text("id,target\n001,3\n")
        report = check(self.config, self.csv, journal.directory)
        self.assertFalse(report["csv_format_valid"])
        self.assertEqual(report["exit_code"], 1)

    def test_wrong_task_does_not_export_other_task_metadata(self):
        journal = self.journal(task_id="private-other-task", finished=True)
        report = check(self.config, self.csv, journal.directory)
        self.assertEqual(report["exit_code"], 2)
        self.assertNotIn("private-other-task", json.dumps(report))
        self.assertNotIn(journal.run_id, json.dumps(report))

    def test_missing_journal_is_error_but_optional_journal_is_warning(self):
        self.assertEqual(check(self.config, self.csv, self.root / "absent")["exit_code"], 2)
        report = check(self.config, self.csv)
        self.assertEqual(report["exit_code"], 0)
        self.assertEqual(report["journal"]["state"], "not_checked")

    def test_changed_template_does_not_redefine_expected_csv(self):
        self.sample.write_text("id,target\n001,0\n003,0\n")
        with self.assertRaisesRegex(PreflightError, "Шаблон изменился"):
            check(self.config, self.csv)

    def test_duplicate_keys_unknown_fields_and_bad_rules_fail_closed(self):
        original = self.config.read_text(encoding="utf-8")
        for change in (lambda d: dict(d, extra=True),
                       lambda d: dict(d, id_columns="id"),
                       lambda d: dict(d, version=True),
                       lambda d: dict(d, predictions={"target": {"kind": "label", "labels": []}})):
            self.config.write_text(json.dumps(change(json.loads(original))))
            with self.assertRaises(PreflightError):
                load_config(self.config)
        self.config.write_text('{"version":1,"version":1}')
        with self.assertRaises(PreflightError):
            load_config(self.config)

    def test_relative_sample_paths_are_relative_to_config_not_working_directory(self):
        data = json.loads(self.config.read_text(encoding="utf-8"))
        data["sample_submission"] = "sample.csv"
        self.config.write_text(json.dumps(data))
        self.assertTrue(check(self.config, self.csv)["csv_format_valid"])

    def test_config_cannot_be_silently_overwritten(self):
        original = self.config.read_bytes()
        with self.assertRaises(PreflightError):
            write_config(self.schema, "new-task", self.config)
        self.assertEqual(self.config.read_bytes(), original)

    def test_inspection_and_export_never_modify_input_files(self):
        paths = (self.config, self.csv, self.sample)
        before = {p: p.read_bytes() for p in paths}
        report = check(self.config, self.csv)
        output, md = export_report(report, self.root / "report", protected_paths=paths)
        self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["submission"]["sha256"],
                         hashlib.sha256(before[self.csv]).hexdigest())
        self.assertNotIn("001,3", md.read_text(encoding="utf-8"))
        self.assertNotIn("001,3", output.read_text(encoding="utf-8"))
        for p in paths:
            self.assertEqual(p.read_bytes(), before[p])

    def test_report_refuses_to_overwrite_config_file(self):
        target = self.root / "preflight.json"
        target.write_text("trusted input")
        with self.assertRaises(PreflightError):
            export_report(check(self.config, self.csv), self.root, protected_paths=(target,))
        self.assertEqual(target.read_text(encoding="utf-8"), "trusted input")

    def test_csv_snapshot_stays_valid_when_original_is_modified(self):
        original = self.csv.read_bytes()
        from qwen_research import submission
        validate = submission._validate_csv
        def change(schema, snapshot, template):
            self.csv.write_text("bad data after snapshot")
            validate(schema, snapshot, template)
        with patch("qwen_research.submission._validate_csv", side_effect=change):
            result = inspect_submission(self.schema, self.csv)
        self.assertEqual(result.sha256, hashlib.sha256(original).hexdigest())

    def test_inspection_rejects_missing_and_nonfinite_csv(self):
        with self.assertRaises(SubmissionError):
            inspect_submission(self.schema, self.root / "missing.csv")
        self.csv.write_text("id,target\n001,NaN\n002,4\n")
        with self.assertRaises(SubmissionError):
            inspect_submission(self.schema, self.csv)

    def test_command_line_exit_codes_and_reports(self):
        args = [sys.executable, "-m", "qwen_research.preflight", "--config", str(self.config),
                "--submission", str(self.csv), "--output-dir", str(self.root / "report")]
        valid = subprocess.run(args, capture_output=True, text=True, timeout=10)
        self.assertEqual(valid.returncode, 0, valid.stderr)
        self.csv.write_text("id,target\n001,NaN\n002,4\n")
        invalid = subprocess.run(args, capture_output=True, text=True, timeout=10)
        self.assertEqual(invalid.returncode, 1, invalid.stderr)
        self.assertEqual(json.loads((self.root / "report/preflight.json").read_text(encoding="utf-8"))["exit_code"], 1)
        self.config.write_text("broken config")
        bad_config = subprocess.run(args, capture_output=True, text=True, timeout=10)
        self.assertEqual(bad_config.returncode, 2)


if __name__ == "__main__":
    unittest.main()
