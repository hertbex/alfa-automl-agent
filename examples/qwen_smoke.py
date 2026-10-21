"""Explicit live connectivity check. Sends no dataset; makes at most one API request."""
import json
import sys
import time

from qwen_research import QwenClient, QwenConfig, LLMError, ContractError


def main():
    try:
        config = QwenConfig.from_env(max_requests=1, max_attempts=1, max_output_tokens=512,
                                     timeout_s=30)
        client = QwenClient(config)
        answer = client.complete([{"role": "user", "content":
            'Connectivity check only. Reply with exactly {"ok": true}, without explanation.'}],
            deadline=time.monotonic() + 30)
        text = answer.strip()
        if text.startswith("<think>") and "</think>" in text:
            text = text.split("</think>", 1)[1].strip()
        if json.loads(text) != {"ok": True}:
            raise LLMError("API responded but the smoke-check JSON did not match")
        print(json.dumps({"ok": True, "model": config.model, "usage": client.usage()}))
    except (ContractError, LLMError, ValueError):
        print("Live check failed: verify environment, endpoint access and the supplied model ID.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
