"""Local real-data training with Qwen-guided experiments. No upload packaging."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from .client import QwenConfig
from .contracts import ResearchLimits, TaskSpec
from .controller import ResearchController
from .journal import atomic_json
from .planner import QwenPlanner
from .algorithms import FAMILIES as ALGORITHM_FAMILIES, algorithm_schemas, available_algorithms
from .preflight import write_config
from .submission import PredictionRule, SubmissionPublisher, SubmissionSchema, inspect_submission
from .tabular import DEFAULT_PARAMETERS, DataError, TabularRunner, load_frames, prepare_data
from .metrics import METRICS, submission_schema


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--task-type", choices=("regression", "classification"), required=True)
    parser.add_argument('--metric', choices=tuple(METRICS))
    parser.add_argument('--output-contract', type=Path)
    parser.add_argument('--positive-class', help='Required for single probability output with non-0/1 labels')
    parser.add_argument("--seconds", type=float, default=1800)
    parser.add_argument("--max-experiments", type=int, default=5)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--memory-gb", type=float, default=32)
    parser.add_argument("--group-column")
    parser.add_argument("--time-column")
    parser.add_argument("--output", type=Path, default=Path(".runs/local"))
    parser.add_argument("--task-description", type=Path)
    parser.add_argument("--baseline-from", type=Path, help="Opt-in local cache from an identical completed baseline experiment")
    parser.add_argument("--published-output", type=Path)
    parser.add_argument("--skip-audit", action="store_true")
    parser.add_argument("--adaptive-baseline", action="store_true")
    args = parser.parse_args(argv)
    if (not math.isfinite(args.seconds) or not 120 <= args.seconds <= 10800
            or not 1 <= args.max_experiments <= 30 or not 1 <= args.threads <= 8
            or not math.isfinite(args.memory_gb) or not 1 <= args.memory_gb <= 32):
        parser.error("Use 120..10800 seconds, 1..30 experiments, 1..8 threads and 1..32 GiB")
    # Missing provider configuration fails explicitly before any model research.
    QwenConfig.from_env()
    # Multiclass audit fitting is substantially slower than numeric regression.
    reserve = 30. if args.skip_audit else (min(900., max(60., args.seconds * .30)) if args.task_type == "classification"
               else min(180., max(45., args.seconds * .15)))
    started = time.monotonic()
    run = args.output.resolve() / (args.task_type + "-" + uuid.uuid4().hex[:12])
    run.mkdir(parents=True)
    config_path = run / "data-config.json"
    print("REAL RUN", run, flush=True)
    config = prepare_data(args.data, args.target, args.task_type, config_path,
        group_column=args.group_column, time_column=args.time_column, metric=args.metric,
        contract=json.loads(args.output_contract.read_text()) if args.output_contract else None,
        positive_class=args.positive_class)
    baseline_parameters = dict(DEFAULT_PARAMETERS)
    if args.adaptive_baseline and args.task_type == "classification" and config['metric'] == 'Macro F1':
        counts = config["feature_summary"]["target_summary_development_only"]["class_counts"]
        if max(counts.values()) / min(counts.values()) >= 10:
            baseline_parameters["auto_class_weights"] = "SqrtBalanced"
        config["baseline_parameters"] = baseline_parameters
        config["optimize_macro_f1"] = True
        atomic_json(config_path, config)
    metric = config['metric']
    directions = METRICS[metric][1]
    # Only families whose library imports in this environment are offered.
    allowed = tuple(name for name in available_algorithms()
                    if args.task_type in ALGORITHM_FAMILIES[name]["task_types"])
    task = TaskSpec(args.data.resolve().name + "-" + args.task_type, args.task_type, args.target,
        metric, directions, config["validation_id"], allowed,
        description=args.task_description.read_text() if args.task_description else
            "Train a model from scratch on this task. Choose the algorithm family and its full "
            "parameter configuration grounded in measured diagnostics; different families are "
            "compared on the same fixed development split. All scores are real training results. "
            "A separate audit set is not used for selection.",
        feature_summary=config["feature_summary"], constraints={"max_threads": args.threads,
            "max_experiment_seconds": min(900., args.seconds - reserve),
            "memory_gb": args.memory_gb, "feature_code_supported": False,
            "baseline_algorithm": "catboost", "baseline_parameters": baseline_parameters,
            "algorithm_schemas": algorithm_schemas(allowed),
            "schema_note": "For the chosen algorithm return every required key and only keys from "
                           "bounds/options; unknown or out-of-bounds parameters are rejected."})
    _, _, _, _, y, _ = load_frames(config)
    schema = submission_schema(args.data / 'sample_submission.csv', config, sorted(y.unique()))
    write_config(schema, task.task_id, run / "preflight-config.json")
    runner = TabularRunner(config_path, run / "experiments", threads=args.threads, memory_gb=args.memory_gb,
                           baseline_from=args.baseline_from)
    publisher = SubmissionPublisher(task, schema, artifacts_root=runner.artifacts_root,
                                    output_path=args.published_output or run / "submission.csv")
    remaining = args.seconds - (time.monotonic() - started)
    if remaining <= reserve:
        raise DataError("Loading and validation consumed the available training time")
    limits = ResearchLimits(total_seconds=remaining, reserve_seconds=reserve,
        max_experiment_seconds=min(900., remaining - reserve), max_experiments=args.max_experiments)
    publications = []
    def accept(spec, result):
        receipt = publisher(spec, result)
        runner.champion_score = result.score
        publications.append(asdict(receipt))
        try:
            print("ACCEPTED", spec.experiment_id, metric, result.score,
                  "seconds", round(result.duration_s, 2), flush=True)
        except BrokenPipeError:
            pass
    summary = ResearchController(QwenPlanner.from_env(), runner, run_directory=run / "journals",
                                limits=limits, on_accept=accept).run(task)
    final = {"source": "real_training", "task": asdict(task), "research": asdict(summary),
             "audit": None, "submission_check": None, "elapsed_s": None}
    if summary.best_result is not None:
        final["submission_check"] = asdict(inspect_submission(schema, args.published_output or run / "submission.csv"))
        audit_budget = args.seconds - (time.monotonic() - started) - 5
        if args.skip_audit:
            final["audit"] = {"status": "not_run", "reason": "platform_research_only"}
        elif audit_budget > 10:
            print("AUDIT: checking the selected configuration on previously unused rows", flush=True)
            final["audit"] = runner.audit(summary.best_spec, summary.best_result, timeout_s=audit_budget)
        else:
            final["audit"] = {"status": "not_run", "reason": "insufficient_remaining_time"}
    final["elapsed_s"] = round(time.monotonic() - started, 3)
    atomic_json(run / "publications.json", publications)
    atomic_json(run / "result.json", final)
    from .run_summary import write_summary
    write_summary(run)
    print("FINISHED", summary.reason, "best", summary.best_result.score if summary.best_result else None,
          "audit", final["audit"].get("score") if final["audit"] else None, flush=True)
    print("RESULT", run / "result.json", flush=True)
    return 0 if summary.best_result is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
