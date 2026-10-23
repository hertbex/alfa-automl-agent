"""Offline behavioral checks. No real API calls, credentials, training or datasets."""
from __future__ import annotations

import json
import io
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from qwen_research.client import http_transport

from qwen_research import (APIError, ContractError, ExperimentResult, LLMBudgetExceeded,
    LLMError, QwenClient, QwenConfig, QwenPlanner, ResearchController, ResearchLimits,
    TaskSpec, parse_decision)


SECRET = "test-private-api-key-never-log"


def task(direction="minimize"):
    return TaskSpec("fixture", "regression", "target", "RMSE", direction,
                    "fixed-split-v1", ("catboost", "lightgbm"),
                    feature_summary={"rows": 100, "missing_fraction": 0.15})


def proposal(depth=4, **changes):
    value = {"action": "experiment", "title": f"depth {depth}",
             "observation": "Baseline errors concentrate on missing values",
             "hypothesis": "A different depth may reduce this error",
             "algorithm": "catboost", "parameters": {"depth": depth},
             "expected_effect": "Check fixed validation RMSE", "feature_code": None}
    value.update(changes)
    return json.dumps(value)


STOP = json.dumps({"action": "stop", "reason": "No promising experiments remain"})


def envelope(text):
    return {"choices": [{"message": {"content": text, "reasoning_content": "not logged"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50}}


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Transport:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, headers, payload, timeout):
        self.calls.append((url, headers, payload, timeout))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return envelope(response) if isinstance(response, str) else response


def client(transport, clock=None, **options):
    config = QwenConfig(SECRET, "https://contest.example/v1", "Qwen3.8-27B", **options)
    clock = clock or Clock()
    return QwenClient(config, transport=transport, clock=clock, sleep=clock.sleep)


class Runner:
    def __init__(self, *scores, clock=None):
        self.scores = list(scores)
        self.calls = []
        self.clock = clock

    def run(self, task, spec, *, timeout_s):
        self.calls.append((spec, timeout_s))
        value = self.scores.pop(0)
        if self.clock:
            self.clock.now += 1
        if isinstance(value, Exception):
            raise value
        if value == "fail":
            return ExperimentResult(spec.experiment_id, "failed", task.metric,
                task.validation_id, error="Generated feature raised ValueError")
        return ExperimentResult(spec.experiment_id, "succeeded", task.metric,
            task.validation_id, score=value, diagnostics={"slice": "missing values"},
            artifacts={"model": f"models/{spec.experiment_id}.bin"})


class ContractTests(unittest.TestCase):
    def test_plain_fenced_and_thinking_json(self):
        for text in (proposal(), "```json\n" + proposal() + "\n```",
                     "<think>private reasoning</think>\n" + proposal()):
            self.assertEqual(parse_decision(text, task()).proposal.algorithm, "catboost")

    def test_no_arbitrary_json_extraction(self):
        with self.assertRaises(ContractError):
            parse_decision("Here is the answer: " + proposal(), task())

    def test_duplicate_keys_rejected(self):
        with self.assertRaises(ContractError):
            parse_decision('{"action":"stop","action":"stop","reason":"x"}', task())

    def test_bad_algorithm_unknown_fields_and_nan_rejected(self):
        for text in (proposal(algorithm="download-a-model"), proposal(target="changed"),
                     proposal(parameters={"learning_rate": float("nan")}),
                     proposal(parameters=[]), "[]", "{broken", '{"action":"stop","reason":""}'):
            with self.subTest(text=text), self.assertRaises(ContractError):
                parse_decision(text, task())

    def test_feature_code_entry_point_and_imports(self):
        good = "def build_features(frame):\n    out = frame.copy()\n    out['missing'] = out.isna().sum(axis=1)\n    return out\n"
        code_task = replace(task(), constraints={"feature_code_supported": True})
        self.assertEqual(parse_decision(proposal(feature_code=good), code_task).proposal.feature_code, good)
        for code in ("def build_features(frame):\n return (", "import os\ndef build_features(frame): return frame",
                     "def other(frame): return frame", "def build_features(frame): return open('x')"):
            with self.subTest(code=code), self.assertRaises(ContractError):
                parse_decision(proposal(feature_code=code), code_task)

    def test_code_generation_needs_explicit_executor_capability(self):
        code = "def build_features(frame): return frame.copy()"
        with self.assertRaises(ContractError):
            parse_decision(proposal(feature_code=code), task())

    def test_fingerprint_ignores_title(self):
        a = parse_decision(proposal(), task()).proposal
        b = parse_decision(proposal(title="A new name"), task()).proposal
        self.assertEqual(a.fingerprint, b.fingerprint)

    def test_task_contract_rejects_accidental_string_instead_of_list(self):
        for changes in ({"allowed_algorithms": "catboost"}, {"description": 123},
                        {"feature_summary": []}, {"constraints": None}):
            with self.subTest(changes=changes), self.assertRaises(ContractError):
                replace(task(), **changes)

    def test_budget_validation(self):
        for options in ({"total_seconds": 5, "reserve_seconds": 5}, {"max_experiments": 0},
                        {"max_experiments": True}, {"total_seconds": float("inf")}):
            with self.subTest(options=options), self.assertRaises(ContractError):
                ResearchLimits(**options)


class ClientTests(unittest.TestCase):
    def test_real_http_adapter_serializes_request_and_parses_response(self):
        class Response:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def read(self, size):
                return json.dumps(envelope(STOP)).encode()
        class Opener:
            def open(self, request, timeout):
                self.request, self.timeout = request, timeout
                return Response()
        opener = Opener()
        with patch("qwen_research.client.build_opener", return_value=opener):
            value = http_transport("https://contest.example/v1/chat/completions",
                {"Authorization": "Bearer " + SECRET}, {"model": "Qwen3.8-27B"}, 5)
        self.assertEqual(value["choices"][0]["message"]["content"], STOP)
        self.assertEqual(opener.request.get_method(), "POST")
        self.assertEqual(json.loads(opener.request.data), {"model": "Qwen3.8-27B"})
        self.assertEqual(opener.timeout, 5)

    def test_http_error_does_not_expose_body_or_key(self):
        class Opener:
            def open(self, request, timeout):
                raise HTTPError(request.full_url, 429, SECRET,
                                {"Retry-After": "3"}, io.BytesIO(b"private error body"))
        with patch("qwen_research.client.build_opener", return_value=Opener()):
            with self.assertRaises(APIError) as caught:
                http_transport("https://contest.example/v1/chat/completions", {}, {}, 5)
        self.assertEqual(caught.exception.retry_after, 3)
        self.assertNotIn(SECRET, str(caught.exception))

    def test_config_does_not_default_to_another_provider(self):
        with self.assertRaises(ContractError):
            QwenConfig.from_env({})
        with self.assertRaises(ContractError):
            QwenConfig(SECRET, "https://contest.example/v1", "other-model")
        self.assertNotIn(SECRET, repr(client(Transport()).config))
        self.assertEqual(QwenConfig(SECRET, "http://internal-llm:8000/v1", "Qwen/Qwen3.8-27B").model,
                         "Qwen/Qwen3.8-27B")

    def test_unsafe_or_full_endpoint_rejected(self):
        for url in ("file:///tmp/key", "https://key@example.com/v1", "https://x/v1?key=secret",
                    "https://x/v1/chat/completions"):
            with self.subTest(url=url), self.assertRaises(ContractError):
                QwenConfig(SECRET, url, "Qwen3.8-27B")

    def test_wire_contract_and_usage(self):
        transport = Transport(STOP)
        c = client(transport)
        self.assertEqual(c.complete([{"role": "user", "content": "x"}], deadline=10), STOP)
        url, headers, payload, timeout = transport.calls[0]
        self.assertEqual(url, "https://contest.example/v1/chat/completions")
        self.assertEqual(payload["model"], "Qwen3.8-27B")
        self.assertFalse(payload["stream"])
        self.assertEqual(timeout, 10)
        self.assertEqual(c.usage()["completion_tokens"], 50)
        self.assertEqual(headers["Authorization"], "Bearer " + SECRET)

    def test_retries_transient_but_not_authentication_failures(self):
        transport = Transport(APIError(429, 2), STOP)
        clock = Clock()
        c = client(transport, clock)
        c.complete([{"role": "user", "content": "x"}], deadline=10)
        self.assertEqual(c.requests_used, 2)
        self.assertEqual(clock.now, 2)
        transport = Transport(APIError(401), STOP)
        with self.assertRaises(APIError):
            client(transport).complete([{"role": "user", "content": "x"}], deadline=10)
        self.assertEqual(len(transport.calls), 1)

    def test_retry_is_counted_against_request_budget(self):
        transport = Transport(APIError(503), STOP)
        c = client(transport, max_requests=1)
        with self.assertRaises(LLMBudgetExceeded):
            c.complete([{"role": "user", "content": "x"}], deadline=10)
        self.assertEqual(len(transport.calls), 1)

    def test_deadline_and_context_budget_prevent_requests(self):
        transport = Transport(STOP)
        c = client(transport)
        with self.assertRaises(LLMBudgetExceeded):
            c.complete([{"role": "user", "content": "x"}], deadline=0)
        with self.assertRaises(LLMBudgetExceeded):
            c.complete([{"role": "user", "content": "x" * 18001}], deadline=10)
        self.assertEqual(len(transport.calls), 0)

    def test_late_response_and_truncation(self):
        clock = Clock()
        def late(*args):
            clock.now = 11
            return envelope(STOP)
        c = client(late, clock)
        with self.assertRaises(LLMBudgetExceeded):
            c.complete([{"role": "user", "content": "x"}], deadline=10)
        self.assertEqual(c.usage()["completion_tokens"], 50)
        truncated = envelope(STOP)
        truncated["choices"][0]["finish_reason"] = "length"
        with self.assertRaises(LLMError):
            client(Transport(truncated)).complete([{"role": "user", "content": "x"}], deadline=10)

    def test_malformed_or_reasoning_only_envelope(self):
        for response in ({}, {"choices": []}, {"choices": [{"message": {"reasoning_content": "private"}}]}):
            with self.subTest(response=response), self.assertRaises(LLMError):
                client(Transport(response)).complete([{"role": "user", "content": "x"}], deadline=10)


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.clock = Clock()

    def run_research(self, runner, transport, *, task_spec=None, on_accept=None, **limits):
        planner = QwenPlanner(client(transport, self.clock))
        control = ResearchController(planner, runner, run_directory=Path(self.directory.name),
            limits=ResearchLimits(total_seconds=100, reserve_seconds=10, **limits),
            clock=self.clock, on_accept=on_accept)
        return control.run(task_spec or task())

    def events(self, summary):
        return [json.loads(line) for line in (Path(summary.run_directory) / "events.jsonl").read_text(encoding="utf-8").splitlines()]

    def test_minimization_retains_best_and_records_rejections(self):
        published = []
        runner = Runner(10, 9, 11)
        summary = self.run_research(runner, Transport(proposal(4), proposal(5), STOP),
                                   on_accept=lambda spec, result: published.append(result.score))
        self.assertEqual(summary.best_result.score, 9)
        self.assertEqual(published, [10, 9])
        self.assertEqual(summary.experiments, 3)
        self.assertEqual(summary.reason, "planner_stop")
        saved = json.loads((Path(summary.run_directory) / "champion.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["result"]["score"], 9)
        self.assertTrue((Path(summary.run_directory) / "report.md").is_file())
        self.assertTrue(any(e["event"] == "rejected" for e in self.events(summary)))

    def test_maximization_uses_correct_direction(self):
        summary = self.run_research(Runner(0.5, 0.6, 0.55),
            Transport(proposal(4), proposal(5), STOP), task_spec=task("maximize"))
        self.assertEqual(summary.best_result.score, 0.6)

    def test_cached_training_cost_reaches_planner_instead_of_cache_latency(self):
        class CachedRunner(Runner):
            def run(self, task, spec, *, timeout_s):
                result = super().run(task, spec, timeout_s=timeout_s)
                return replace(result, duration_s=.01,
                               diagnostics={"original_training_seconds": 240.0})
        transport = Transport(STOP)
        self.run_research(CachedRunner(10), transport)
        context = json.loads(transport.calls[0][2]["messages"][1]["content"])
        self.assertEqual(context["best"]["training_duration_s"], 240)
        self.assertEqual(context["recent_experiments"][0]["duration_s"], .01)
        self.assertEqual(context["recent_experiments"][0]["training_duration_s"], 240)

    def test_baseline_runs_before_api_and_survives_api_failure(self):
        runner = Runner(10)
        def transport(*args):
            self.assertEqual(len(runner.calls), 1)
            raise APIError(401)
        summary = self.run_research(runner, transport)
        self.assertEqual(summary.best_result.score, 10)
        self.assertEqual(summary.reason, "llm_unavailable")

    def test_missing_configuration_does_not_prevent_baseline(self):
        with patch.dict("os.environ", {}, clear=True):
            controller = ResearchController(QwenPlanner.from_env(), Runner(10),
                run_directory=Path(self.directory.name), clock=self.clock)
            summary = controller.run(task())
        self.assertEqual(summary.best_result.score, 10)
        self.assertEqual(summary.llm_usage["requests"], 0)
        self.assertEqual(summary.reason, "llm_unavailable")

    def test_fixed_evaluation_contract_cannot_be_changed(self):
        class BadSplit(Runner):
            def run(self, task, spec, *, timeout_s):
                result = super().run(task, spec, timeout_s=timeout_s)
                return replace(result, validation_id="easier-split") if spec.experiment_id != "e000" else result
        summary = self.run_research(BadSplit(10, 1), Transport(proposal()))
        self.assertEqual(summary.best_result.score, 10)
        self.assertEqual(summary.reason, "evaluation_contract_error")

    def test_nan_score_is_rejected_without_replacing_champion(self):
        summary = self.run_research(Runner(10, float("nan")), Transport(proposal()))
        self.assertEqual(summary.best_result.score, 10)
        self.assertEqual(summary.reason, "evaluation_contract_error")

    def test_one_code_repair_then_move_to_next_hypothesis(self):
        runner = Runner(10, "fail", "fail", 9)
        transport = Transport(proposal(4), proposal(5), proposal(6), STOP)
        summary = self.run_research(runner, transport)
        specs = [call[0] for call in runner.calls]
        self.assertIsNone(specs[1].repair_of)
        self.assertEqual(specs[2].repair_of, "e001")
        self.assertIsNone(specs[3].repair_of)
        self.assertEqual(summary.best_result.score, 9)

    def test_baseline_failure_gets_only_one_repair(self):
        runner = Runner("fail", "fail", 9)
        summary = self.run_research(runner, Transport(proposal(4), proposal(5), STOP))
        self.assertEqual(runner.calls[1][0].repair_of, "e000")
        self.assertIsNone(runner.calls[2][0].repair_of)
        self.assertEqual(summary.best_result.score, 9)

    def test_baseline_failure_triggers_fallback_callback_once_at_iteration_zero(self):
        fired = []
        runner = Runner("fail", "fail", 9)
        transport = Transport(proposal(4), proposal(5), STOP)
        planner = QwenPlanner(client(transport, self.clock))
        control = ResearchController(planner, runner, run_directory=Path(self.directory.name),
            limits=ResearchLimits(total_seconds=100, reserve_seconds=10), clock=self.clock,
            on_baseline_failed=lambda: fired.append(1))
        summary = control.run(task())
        self.assertEqual(fired, [1])
        self.assertEqual(summary.best_result.score, 9)
        events = [json.loads(line) for line in
                  (Path(summary.run_directory) / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertTrue(any(e["event"] == "baseline_fallback_published" for e in events))

    def test_baseline_success_does_not_trigger_fallback_callback(self):
        fired = []
        runner = Runner(10)
        transport = Transport(STOP)
        planner = QwenPlanner(client(transport, self.clock))
        control = ResearchController(planner, runner, run_directory=Path(self.directory.name),
            limits=ResearchLimits(total_seconds=100, reserve_seconds=10), clock=self.clock,
            on_baseline_failed=lambda: fired.append(1))
        summary = control.run(task())
        self.assertEqual(fired, [])
        self.assertEqual(summary.best_result.score, 10)

    def test_zero_repairs_does_not_mark_an_experiment_as_repair(self):
        runner = Runner("fail", 9)
        self.run_research(runner, Transport(proposal(), STOP), max_repairs_per_experiment=0)
        self.assertIsNone(runner.calls[1][0].repair_of)

    def test_invalid_json_repair_is_bounded(self):
        summary = self.run_research(Runner(10), Transport("broken", "still broken"))
        self.assertEqual(summary.reason, "llm_unavailable")
        self.assertEqual(summary.llm_usage["requests"], 2)
        self.assertEqual(summary.best_result.score, 10)

    def test_duplicate_proposals_do_not_train_again(self):
        runner = Runner(10, 9)
        summary = self.run_research(runner, Transport(proposal(), proposal(), proposal()))
        self.assertEqual(len(runner.calls), 2)
        self.assertEqual(summary.reason, "duplicate_limit")

    def test_total_experiments_includes_baseline(self):
        transport = Transport(STOP)
        summary = self.run_research(Runner(10), transport, max_experiments=1)
        self.assertEqual(summary.experiments, 1)
        self.assertEqual(len(transport.calls), 0)

    def test_reserve_is_not_consumed_by_new_research(self):
        runner = Runner(10)
        original = runner.run
        def run(*args, **kwargs):
            self.assertEqual(kwargs["timeout_s"], 90)
            result = original(*args, **kwargs)
            self.clock.now = 90
            return result
        runner.run = run
        transport = Transport(STOP)
        summary = self.run_research(runner, transport)
        self.assertEqual(summary.reason, "research_deadline")
        self.assertEqual(len(transport.calls), 0)

    def test_failed_publication_keeps_previous_champion(self):
        def publish(spec, result):
            if spec.experiment_id == "e001":
                raise OSError("Disk is full")
        summary = self.run_research(Runner(10, 9), Transport(proposal(), STOP), on_accept=publish)
        self.assertEqual(summary.best_result.score, 10)
        self.assertTrue(any(e["event"] == "publish_failed" for e in self.events(summary)))

    def test_errors_and_diagnostics_do_not_leak_api_keys(self):
        runner = Runner(10, RuntimeError("key=" + SECRET))
        summary = self.run_research(runner, Transport(proposal(), STOP))
        contents = "".join(p.read_text(encoding="utf-8") for p in Path(summary.run_directory).iterdir())
        self.assertNotIn(SECRET, contents)
        self.assertIn("[REDACTED]", contents)
        self.assertNotIn("reasoning_content", contents)

    def test_runs_do_not_share_history_or_champions(self):
        one = self.run_research(Runner(10), Transport(STOP))
        two = self.run_research(Runner(20), Transport(STOP))
        self.assertNotEqual(one.run_directory, two.run_directory)
        self.assertEqual(two.best_result.score, 20)


if __name__ == "__main__":
    unittest.main()
