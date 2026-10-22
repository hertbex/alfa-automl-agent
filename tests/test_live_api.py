"""Opt-in integration test: ONE real supplied-API request, never substituted."""
import os
import unittest

from qwen_research.live import main


@unittest.skipUnless(os.environ.get("RUN_LIVE_QWEN") == "1", "Real API access not enabled")
class RealQwenIntegrationTests(unittest.TestCase):
    def test_supplied_endpoint_returns_valid_response(self):
        self.assertEqual(main(["check-api"]), 0)


if __name__ == "__main__":
    unittest.main()
