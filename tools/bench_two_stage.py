"""Pinned-env benches for night C: two-stage flags and D's robust loss.

Runs curriculum champion presets with opt-in flags on one fixed task config
(identical split and OOF folds) so deltas are paired and comparable with the
recorded references (e001 37.5022 / e002 36.8268 regression, e001 0.6745
classification).

Usage inside the pinned container:
    python tools/bench_two_stage.py regression      /data/regression    /tmp/bench-c-reg
    python tools/bench_two_stage.py classification  /data/classification /tmp/bench-c-cls
    python tools/bench_two_stage.py robust          /data/regression    /tmp/bench-c-robust
"""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qwen_research.algorithms import available_algorithms  # noqa: E402
from qwen_research.planner import build_curriculum  # noqa: E402
from qwen_research.tabular import TabularRunner, prepare_data  # noqa: E402


def presets(task_type):
    queue = build_curriculum(task_type, set(available_algorithms()))
    return [(hypothesis.algorithm, dict(hypothesis.parameters)) for hypothesis in queue]


def better(metric, challenger, champion):
    if challenger is None:
        return False
    if champion is None:
        return True
    return challenger > champion if metric == "Macro F1" else challenger < champion


def run_group(task_type, data_dir, target, metric, out_dir, threads=8):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = prepare_data(str(data_dir), target, task_type, out / "config.json")
    runner = TabularRunner(out / "config.json", out / "experiments", threads=threads)
    task = SimpleNamespace(task_type=task_type, validation_id=config["validation_id"],
                           metric=metric)
    flag = "panel_two_stage" if task_type == "regression" else "classification_two_stage"
    plan = []
    for index, (algorithm, parameters) in enumerate(presets(task_type)[:2]):
        for variant, extra in (("ctl", {}), ("ts", {flag: True})):
            plan.append((f"e{index * 2 + (1 if variant == 'ctl' else 2)}-{variant}",
                         algorithm, parameters, extra))
    return _execute(runner, task, metric, out, plan)


def run_robust(data_dir, out_dir, threads=8):
    algorithm, parameters, variants = robust_variants("regression")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = prepare_data(str(data_dir), "site_eui", "regression", out / "config.json")
    runner = TabularRunner(out / "config.json", out / "experiments", threads=threads)
    task = SimpleNamespace(task_type="regression", validation_id=config["validation_id"],
                           metric="RMSE")
    plan = [(f"e0{index}-{name}", algorithm, parameters, extra)
            for index, (name, extra) in enumerate(variants)]
    return _execute(runner, task, "RMSE", out, plan)


def robust_variants(task_type):
    """C4 bench matrix: D's robust_loss option on the regression champion."""
    algorithm, parameters = presets(task_type)[0]
    variants = [("ctl", {}), ("huber10", {"robust_loss": "huber", "robust_delta": 1.0}),
                ("huber20", {"robust_loss": "huber", "robust_delta": 2.0}),
                ("quant50", {"robust_loss": "quantile", "quantile_alpha": 0.5})]
    return algorithm, parameters, variants


def _execute(runner, task, metric, out, plan):
    rows = []
    for name, algorithm, parameters, extra in plan:
        started = time.monotonic()
        spec = SimpleNamespace(experiment_id=name, proposal=SimpleNamespace(
            algorithm=algorithm, parameters=dict(parameters, **extra), feature_code=None))
        outcome = runner.run(task, spec, timeout_s=5400)
        row = {"experiment": name, "algorithm": algorithm, "variant": name.split("-", 1)[-1],
               "score": outcome.score, "status": outcome.status,
               "error": outcome.error, "seconds": round(time.monotonic() - started, 1),
               "parameters": dict(parameters, **extra)}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if outcome.status == "succeeded" and better(metric, outcome.score, runner.champion_score):
            runner.champion_score = outcome.score
        (out / "summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    return rows


def run_bayes(data_dir, out_dir, threads=8):
    """C2 paired bench with the v2 panel blocks (EB columns present)."""
    plan = []
    for index, (algorithm, parameters) in enumerate(presets("regression")[:2]):
        blocks = []
        for block in parameters["feature_blocks"]:
            blocks += ["panel_bayes_v2", "panel_lags_v2"] if block == "panel_target_stats" else [block]
        parameters = dict(parameters, feature_blocks=blocks)
        for variant, extra in (("ctl", {}), ("ts", {"panel_two_stage": True})):
            plan.append((f"e{index * 2 + (1 if variant == 'ctl' else 2)}-{variant}",
                         algorithm, parameters, extra))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = prepare_data(str(data_dir), "site_eui", "regression", out / "config.json")
    runner = TabularRunner(out / "config.json", out / "experiments", threads=threads)
    task = SimpleNamespace(task_type="regression", validation_id=config["validation_id"],
                           metric="RMSE")
    return _execute(runner, task, "RMSE", out, plan)


def main():
    mode, data_dir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    if mode == "regression":
        run_group("regression", data_dir, "site_eui", "RMSE", out_dir)
    elif mode == "regression_bayes":
        run_bayes(data_dir, out_dir)
    elif mode == "classification":
        run_group("classification", data_dir, "attack_cat", "Macro F1", out_dir)
    elif mode == "robust":
        run_robust(data_dir, out_dir)
    else:
        raise SystemExit("mode must be regression, regression_bayes, classification or robust")


if __name__ == "__main__":
    main()
