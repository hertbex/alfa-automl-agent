"""Local command validation, not evidence of a live provider response."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from qwen_research.live import main, plan_once
from qwen_research.contracts import ContractError


class LiveCommandTests(unittest.TestCase):
    def test_missing_configuration_never_constructs_a_client(self):
        with patch.dict(os.environ, {}, clear=True), patch("qwen_research.live.QwenClient") as client:
            with contextlib.redirect_stderr(io.StringIO()) as error:
                code = main(["check-api"])
            self.assertEqual(code, 1)
            client.assert_not_called()
            self.assertIn("OPENAI_API_KEY", error.getvalue())

    def test_local_config_check_does_not_claim_api_verification(self):
        env = {"OPENAI_API_KEY": "unit-test-secret", "OPENAI_BASE_URL": "https://unit-test.invalid/v1",
               "OPENAI_MODEL": "Qwen3.8-27B"}
        with patch.dict(os.environ, env, clear=True), patch("qwen_research.live.QwenClient") as client:
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(["check-config"]), 0)
            data = json.loads(output.getvalue())
            self.assertEqual(data["status"], "configured_not_verified")
            self.assertEqual(data["api_requests"], 0)
            self.assertNotIn(env["OPENAI_API_KEY"], output.getvalue())
            client.assert_not_called()

    def test_missing_api_does_not_write_or_replace_a_hypothesis(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "hypothesis.json"
            output.write_text("existing artifact")
            with patch.dict(os.environ, {}, clear=True), contextlib.redirect_stderr(io.StringIO()):
                code = main(["plan", "--task", str(Path(directory) / "absent.json"), "--output", str(output)])
            self.assertEqual(code, 1)
            self.assertEqual(output.read_text(encoding="utf-8"), "existing artifact")

    def test_invalid_input_is_rejected_before_any_request(self):
        env = {"OPENAI_API_KEY": "unit-test-secret", "OPENAI_BASE_URL": "https://unit-test.invalid/v1",
               "OPENAI_MODEL": "Qwen3.8-27B"}
        with tempfile.TemporaryDirectory() as directory:
            task = Path(directory) / "task.json"
            task.write_text("[]")
            with patch.dict(os.environ, env, clear=True), patch("qwen_research.live.QwenClient") as client:
                with self.assertRaises(ContractError):
                    plan_once(task)
                client.assert_not_called()


if __name__ == "__main__":
    unittest.main()
