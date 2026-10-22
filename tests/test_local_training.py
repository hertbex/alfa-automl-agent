"""Isolated guard tests; fixtures here are not evidence of model quality."""
import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from qwen_research.client import APIError, QwenClient, QwenConfig, requests_transport
from qwen_research.tabular import DEFAULT_PARAMETERS, CatBoostRunner, DataError, data_fingerprint, validated_parameters


class LocalTrainingGuards(unittest.TestCase):
    def test_official_model_default_and_required_connection(self):
        config = QwenConfig.from_env({"OPENAI_API_KEY": "unit-test-secret",
                                      "OPENAI_BASE_URL": "https://unit-test.invalid/v1"})
        self.assertEqual(config.model, "qwen/qwen3.8-27b")
        self.assertGreaterEqual(config.max_output_tokens, 8192)

    def test_daily_budget_never_retries_even_for_http_429(self):
        config = QwenConfig("unit-test-secret", "https://unit-test.invalid/v1", "qwen/qwen3.8-27b")
        with patch("qwen_research.client.requests_transport") as unused:
            def exhausted(*args):
                raise APIError(429, budget_exceeded=True)
            client = QwenClient(config, transport=exhausted, clock=lambda: 0,
                                sleep=lambda _: self.fail("Daily budget must not retry"))
            with self.assertRaises(APIError) as error:
                client.complete([{"role": "user", "content": "unit fixture"}], deadline=100)
            self.assertEqual(error.exception.code, "daily_budget_exceeded")
            self.assertFalse(error.exception.retryable)
            self.assertEqual(client.requests_used, 1)

    def test_requests_budget_error_does_not_expose_response(self):
        class Response:
            status_code = 429
            headers = {}
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def iter_content(self, _):
                yield b'{"error":"Budget has been exceeded", "private":"unit-test-secret"}'
        with patch("requests.post", return_value=Response()) as post:
            with self.assertRaises(APIError) as error:
                requests_transport("https://unit-test.invalid/v1/chat/completions", {}, {}, 10)
        self.assertTrue(error.exception.budget_exceeded)
        self.assertNotIn("unit-test-secret", str(error.exception))
        self.assertFalse(post.call_args.kwargs["allow_redirects"])

    def test_proposals_must_be_complete_and_bounded(self):
        with self.assertRaises(DataError):
            validated_parameters({"add_missing_count": True}, "regression", require_full=True)
        for raw in ({"depth": True}, {"iterations": 100.5}, {"learning_rate": float("nan")},
                    {"arbitrary_python": "forbidden"}):
            with self.assertRaises(DataError):
                validated_parameters(raw, "regression")

    def test_task_specific_transforms(self):
        with self.assertRaises(DataError):
            validated_parameters({"log_target": True}, "classification")
        with self.assertRaises(DataError):
            validated_parameters({"auto_class_weights": "Balanced"}, "regression")
        self.assertEqual(validated_parameters({"auto_class_weights": "SqrtBalanced"},
                                              "classification")["auto_class_weights"], "SqrtBalanced")

    def _reject_cache(self, *, wrong_data=False, missing_parameters=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, source = root / "data", root / "source"
            data.mkdir(); source.mkdir()
            for name in ("train.csv", "test.csv", "sample_submission.csv"):
                (data / name).write_text("isolated unit fixture only\n")
            fingerprint = data_fingerprint(data)
            if wrong_data:
                fingerprint["test.csv"] = "not-the-current-test-file"
            metadata = {"validation_id": "unit-split", "target": "target", "task_type": "regression",
                        "data_fingerprint": fingerprint}
            cached = {"status": "succeeded", "score": 1.0, "diagnostics": {
                "source": "real_catboost_training", "effective_parameters": {} if missing_parameters else DEFAULT_PARAMETERS}}
            (source / "model-metadata.json").write_text(json.dumps(metadata))
            (source / "worker-result.json").write_text(json.dumps(cached))
            config = root / "config.json"
            config.write_text(json.dumps({"data_directory": str(data)}))
            runner = CatBoostRunner(config, root / "artifacts", baseline_from=source)
            task = SimpleNamespace(validation_id="unit-split", task_type="regression", target="target")
            with self.assertRaises(DataError) as error:
                runner._cached_baseline(task, SimpleNamespace(experiment_id="unit-fixture"))
            self.assertFalse((root / "artifacts/cached-baseline").exists())
            return str(error.exception)

    def test_cache_cannot_reuse_predictions_for_changed_test_data(self):
        self.assertIn("content hashes", self._reject_cache(wrong_data=True))

    def test_cache_requires_original_training_parameters(self):
        self.assertIn("original baseline training parameters", self._reject_cache(missing_parameters=True))


if __name__ == "__main__":
    unittest.main()
