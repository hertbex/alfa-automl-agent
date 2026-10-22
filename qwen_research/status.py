"""Read real run artifacts without starting training or calling Qwen."""
import argparse
import json
from pathlib import Path


def read_status(directory):
    root = Path(directory).resolve()
    if not (root / "data-config.json").is_file():
        raise ValueError("Not a local training run: data-config.json is missing")
    final = root / "result.json"
    if final.exists():
        result = json.loads(final.read_text(encoding="utf-8"))
        research = result["research"]
        additional = root / "audit-recheck.json"
        return {"run": str(root), "status": "finished", "reason": research["reason"],
                "best": research["best_result"], "audit": result["audit"],
                "additional_audit_after_run": json.loads(additional.read_text(encoding="utf-8")) if additional.exists() else None,
                "usage": research["llm_usage"], "elapsed_s": result["elapsed_s"]}
    champions = list((root / "journals").rglob("champion.json"))
    champion = json.loads(champions[0].read_text(encoding="utf-8")) if champions else None
    progress = sorted((root / "experiments").glob("*/progress.json"), key=lambda p: p.stat().st_mtime)
    latest = json.loads(progress[-1].read_text(encoding="utf-8")) if progress else None
    usage = None
    last_event = None
    for events in (root / "journals").rglob("events.jsonl"):
        with events.open() as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue  # A writer may currently be appending the final line.
                last_event = event.get("event")
                if "usage" in event.get("data", {}):
                    usage = event["data"]["usage"]
    return {"run": str(root), "status": "unfinished_or_interrupted",
            "note": "Artifacts show progress; this command does not prove the process is still alive",
            "best": champion, "last_stage": latest, "last_event": last_event, "usage": usage}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(read_status(args.run), ensure_ascii=False, indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Cannot read run: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
