"""Commands for the supplied real Qwen API. No canned replies or fake scores."""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from .client import APIError, LLMError, QwenClient, QwenConfig
from .contracts import ContractError, TaskSpec
from .journal import atomic_json
from .planner import QwenPlanner


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _read_json(path: Path):
    with Path(path).open("rb") as stream:
        content = stream.read(1024 * 1024 + 1)
    if len(content) > 1024 * 1024:
        raise ContractError("Input JSON exceeds 1 MiB")
    return json.loads(content.decode("utf-8"), object_pairs_hook=_unique,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError("nonfinite JSON")))


def plan_once(task_path: Path, context_path=None) -> dict:
    """One real API request, no retries or generated experiment results."""
    config = QwenConfig.from_env(max_requests=1, max_attempts=1)
    raw_task = _read_json(task_path)
    if not isinstance(raw_task, dict):
        raise ContractError("Task JSON must be an object")
    task = TaskSpec(**raw_task)
    context = {"history": [], "best": None}
    if context_path is not None:
        context = _read_json(context_path)
        if (not isinstance(context, dict) or set(context) != {"history", "best"}
                or not isinstance(context["history"], list)
                or any(not isinstance(item, dict) for item in context["history"])
                or (context["best"] is not None and not isinstance(context["best"], dict))):
            raise ContractError("Context must contain history (array of objects) and best (object or null)")
    client = QwenClient(config)
    decision = QwenPlanner(client).propose(task, context["history"], context["best"],
        deadline=time.monotonic() + config.timeout_s, remaining_s=config.timeout_s)
    return client.redactor.clean({"source": "live_api", "status": "hypothesis_received",
        "task_id": task.task_id, "model": config.model, "usage": client.usage(),
        "decision": asdict(decision), "experiments_executed": 0})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check-config", help="Validate environment only; no API request")
    commands.add_parser("check-api", help="One real request; sends no dataset")
    plan = commands.add_parser("plan", help="One real hypothesis for a supplied task")
    plan.add_argument("--task", type=Path, required=True)
    plan.add_argument("--context", type=Path)
    plan.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "check-config":
            config = QwenConfig.from_env()
            print(json.dumps({"status": "configured_not_verified", "model": config.model,
                              "api_requests": 0}, ensure_ascii=False))
        elif args.command == "check-api":
            config = QwenConfig.from_env(max_requests=1, max_attempts=1, max_output_tokens=512, timeout_s=30)
            client = QwenClient(config)
            answer = client.complete([{"role": "user", "content":
                'Connectivity check. Return exactly {"ok":true} without other text.'}],
                deadline=time.monotonic() + 30).strip()
            if answer.startswith("<think>") and "</think>" in answer:
                answer = answer.split("</think>", 1)[1].strip()
            if json.loads(answer, object_pairs_hook=_unique) != {"ok": True}:
                raise LLMError("Real API response did not pass the connectivity contract")
            print(json.dumps({"status": "live_api_verified", "model": config.model,
                              "usage": client.usage()}, ensure_ascii=False))
        else:
            protected = [args.task] + ([args.context] if args.context else [])
            if args.output.resolve() in {path.resolve() for path in protected}:
                raise ContractError("Output must not overwrite input JSON")
            result = plan_once(args.task, args.context)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(args.output, result)
            print(json.dumps({"status": result["status"], "experiments_executed": 0,
                              "output": str(args.output.resolve())}, ensure_ascii=False))
    except APIError as exc:
        print(json.dumps({"status": "api_error", "code": exc.code, "http_status": exc.status,
                          "retryable": exc.retryable,
                          "budget_reset_msk": "03:00" if exc.budget_exceeded else None}), file=sys.stderr)
        return 1
    except (ContractError, LLMError, OSError, ValueError, TypeError, RecursionError):
        # Do not echo credentials, raw replies, task data, or endpoint error bodies.
        print("Запуск не выполнен: проверьте OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL, "
              "доступность API и входные JSON. Ответы/метрики не подменяются.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
