"""Truncation-escalation contract for the bounded Qwen client. No network.

A single truncated completion (finish_reason == "length") used to end the
whole research loop; the client now performs exactly one bounded escalation
(doubled max_tokens, cap 16384) before giving up.
"""
import unittest

from qwen_research.client import LLMError, QwenClient, QwenConfig


def config(**overrides):
    return QwenConfig(api_key="key", base_url="https://proxy.test", model="qwen/qwen3.8-27b",
                      **overrides)


def envelope(finish_reason, text="ok"):
    return {"choices": [{"finish_reason": finish_reason,
                         "message": {"content": text}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.1}}


class TruncationEscalationTests(unittest.TestCase):
    def complete_with(self, responses, cfg=None):
        payloads = []

        def transport(url, headers, payload, timeout_s):
            payloads.append(dict(payload))
            return responses[len(payloads) - 1]

        client = QwenClient(cfg or config(), transport=transport)
        text = client.complete([{"role": "user", "content": "propose"}], deadline=1e18)
        return client, payloads, text

    def test_single_truncation_escalates_once_and_succeeds(self):
        client, payloads, text = self.complete_with(
            [envelope("length"), envelope("stop", '{"action":"stop"}')])
        self.assertEqual(text, '{"action":"stop"}')
        self.assertEqual(len(payloads), 2)
        self.assertEqual(payloads[1]["max_tokens"], payloads[1]["max_tokens"])
        self.assertEqual(payloads[1]["max_tokens"], 16384)
        self.assertEqual(client.requests_used, 2)
        self.assertEqual(client.usage_responses, 2)

    def test_second_truncation_stays_fatal(self):
        with self.assertRaises(LLMError) as caught:
            self.complete_with([envelope("length"), envelope("length")])
        self.assertIn("truncated", str(caught.exception))

    def test_cap_bounds_the_escalation(self):
        client, payloads, _ = self.complete_with(
            [envelope("length"), envelope("stop")], cfg=config(max_output_tokens=12000))
        self.assertEqual(payloads[0]["max_tokens"], 12000)
        self.assertEqual(payloads[1]["max_tokens"], 16384)

    def test_normal_answer_never_escalates(self):
        client, payloads, text = self.complete_with([envelope("stop", "fine")])
        self.assertEqual(text, "fine")
        self.assertEqual(len(payloads), 1)
        self.assertEqual(client.requests_used, 1)


if __name__ == "__main__":
    unittest.main()
