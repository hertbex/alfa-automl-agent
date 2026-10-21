"""Compatibility entry point for the real API connectivity check."""
from qwen_research.live import main

if __name__ == "__main__":
    raise SystemExit(main(["check-api"]))
