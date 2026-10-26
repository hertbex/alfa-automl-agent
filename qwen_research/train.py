"""Local real-data training with Qwen-guided experiments. No upload packaging."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from .client import QwenConfig
from .contracts import ContractError, ExperimentResult, ExperimentSpec, Hypothesis, ResearchLimits, TaskSpec
from .controller import ResearchController
from .journal import atomic_json
from .metrics import (MetricError, compute_metric, fill_submission_columns, metric_direction,
                      metric_spec, metric_task_type, output_contract,
                      positive_class_from_text)
from .planner import CurriculumPlanner, QwenPlanner
from .algorithms import FAMILIES as ALGORITHM_FAMILIES, algorithm_schemas, available_algorithms
from .preflight import write_config
from .submission import PredictionRule, SubmissionPublisher, SubmissionSchema, inspect_submission
from .tabular import DEFAULT_PARAMETERS, DataError, TabularRunner, load_frames, prepare_data
from .blending import blend_published_experiments


def platform_reserve(seconds):
    """Research reserve for platform (no-audit) runs.

    Keeps the documented budget: with the 180-minute task limit the research
    deadline lands near minute 165, and the reserve covers final blending and
    the validated submission save.
    """
    return min(900., max(120., seconds / 12.))


def resolve_curriculum(cli_value):
    """T24: curriculum presets stay ON unless explicitly disabled.

    Precedence: the --curriculum flag, then the AUTOML_CURRICULUM
    environment variable, then "on". Only the exact value "off" disables
    the queue, so platform behaviour is unchanged by default.
    """
    value = (cli_value or os.environ.get("AUTOML_CURRICULUM") or "on").strip().lower()
    return value != "off"


def _collect_oof_candidates(experiments_root, publications):
    """Every successful experiment with OOF artifacts, champions excluded.

    The worker saves out-of-fold artifacts for all successful runs; the blend
    pool therefore includes the best members of every family (a runner-up
    lightgbm next to a catboost champion), not only successive champions.
    """
    import json as _json
    known = {str(entry.get("artifacts", {}).get("oof")) for entry in publications}
    candidates = []
    if not experiments_root.is_dir():
        return candidates
    for directory in sorted(experiments_root.iterdir()):
        result_path = directory / "worker-result.json"
        if not result_path.is_file():
            continue
        try:
            data = _json.loads(result_path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        artifacts = data.get("artifacts") or {}
        oof_path = artifacts.get("oof")
        if (data.get("status") != "succeeded" or not oof_path
                or str(oof_path) in known or data.get("score") is None):
            continue
        candidates.append({"experiment_id": directory.name,
                           "title": (data.get("diagnostics") or {}).get("algorithm", directory.name),
                           "score": data.get("score"), "artifacts": artifacts})
    return candidates


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--task-type", choices=("regression", "classification"), required=True)
    parser.add_argument("--metric", help="Target metric name; defaults by task type")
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
    parser.add_argument("--panel-research-v2", action="store_true", help="Opt-in measured forecast-period panel policy")
    parser.add_argument("--panel-final-r", action="store_true", help="Opt-in measured LightGBM panel key collision repair")
    parser.add_argument("--postprocess-f1-bias", action="store_true", help="Opt-in classification label policy (temperature + per-class log-delta)")
    parser.add_argument("--curriculum", choices=("on", "off"), default=None,
                        help="T24: serve deterministic curriculum presets first (default on); "
                             "'off' runs live-LLM-only research (env AUTOML_CURRICULUM=off works too)")
    args = parser.parse_args(argv)
    if (not math.isfinite(args.seconds) or not 120 <= args.seconds <= 10800
            or not 1 <= args.max_experiments <= 30 or not 1 <= args.threads <= 8
            or not math.isfinite(args.memory_gb) or not 1 <= args.memory_gb <= 32):
        parser.error("Use 120..10800 seconds, 1..30 experiments, 1..8 threads and 1..32 GiB")
    if args.metric is not None:
        try:
            metric_spec(args.metric)
        except MetricError as exc:
            parser.error(str(exc))
        metric = args.metric
    else:
        metric = "RMSE" if args.task_type == "regression" else "Macro F1"
    if metric_task_type(metric) != args.task_type:
        parser.error(f"Metric {metric} does not belong to task type {args.task_type}")
    direction = metric_direction(metric)
    # Baseline and curriculum presets never call the LLM, so missing provider
    # configuration degrades to an LLM-less run (deterministic experiments,
    # then graceful llm_unavailable) instead of producing no submission.
    try:
        QwenConfig.from_env()
    except ContractError as exc:
        print(f"Provider configuration missing ({exc}); continuing without LLM research",
              file=sys.stderr, flush=True)
    # Multiclass audit fitting is substantially slower than numeric regression.
    if args.skip_audit:
        reserve = platform_reserve(args.seconds)
    else:
        reserve = min(900., max(60., args.seconds * .30)) if args.task_type == "classification" \
            else min(180., max(45., args.seconds * .15))
    started = time.monotonic()
    run = args.output.resolve() / (args.task_type + "-" + uuid.uuid4().hex[:12])
    run.mkdir(parents=True)
    config_path = run / "data-config.json"
    print("REAL RUN", run, flush=True)
    config = prepare_data(args.data, args.target, args.task_type, config_path,
        group_column=args.group_column, time_column=args.time_column, panel_research_v2=args.panel_research_v2)
    if args.postprocess_f1_bias:
        # Opt-in label post-processing; classification only, gate is inside
        # the worker (adopted only when it beats the legacy calibration on
        # the same validation rows).
        if args.task_type != "classification":
            raise DataError("--postprocess-f1-bias requires --task-type classification")
        config["postprocess_f1_bias"] = True
        atomic_json(config_path, config)
    baseline_parameters = dict(DEFAULT_PARAMETERS)
    if args.adaptive_baseline and args.task_type == "classification" and metric == "Macro F1":
        counts = config["feature_summary"]["target_summary_development_only"]["class_counts"]
        if max(counts.values()) / min(counts.values()) >= 10:
            baseline_parameters["auto_class_weights"] = "SqrtBalanced"
        config["baseline_parameters"] = baseline_parameters
        config["optimize_macro_f1"] = True
    # The metric and its direction are part of the recorded evaluation contract.
    config["metric"] = metric
    config["panel_final_r"] = bool(args.panel_final_r and config.get("panel_research_v2") and metric == "RMSE")
    config["direction"] = direction
    # Only families whose library imports in this environment are offered.
    allowed = tuple(name for name in available_algorithms()
                    if args.task_type in ALGORITHM_FAMILIES[name]["task_types"])
    task = TaskSpec(args.data.resolve().name + "-" + args.task_type, args.task_type, args.target,
        metric, direction, config["validation_id"], allowed,
        description=args.task_description.read_text(encoding="utf-8") if args.task_description else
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
    classes = tuple(sorted(y.unique())) if args.task_type == "classification" else ()
    # Bind the submission template to the metric before any training starts:
    # probability metrics need per-class columns (or an explicit positive class),
    # and an incompatible template fails loudly instead of publishing answers
    # with a different meaning (e.g. argmax labels under a LogLoss metric).
    import pandas as pd
    task_text = args.task_description.read_text(encoding="utf-8") if args.task_description else None
    sample_columns = pd.read_csv(args.data / "sample_submission.csv", nrows=0).columns.tolist()
    test_columns = pd.read_csv(args.data / "test.csv", nrows=0).columns.tolist()
    try:
        contract = output_contract(sample_columns, test_columns, args.target, args.task_type,
                                   metric, classes, positive_class_from_text(task_text))
    except MetricError as exc:
        raise DataError(str(exc)) from None
    config["output_contract"] = contract
    atomic_json(config_path, config)
    rules = {}
    for column in contract["output_columns"]:
        rules[column] = (PredictionRule("probability") if contract["prediction_kind"] == "probability"
                         else PredictionRule("number") if contract["prediction_kind"] == "number"
                         else PredictionRule("label", tuple(str(value) for value in classes)))
    schema = SubmissionSchema.from_sample(args.data / "sample_submission.csv",
        id_columns=tuple(contract["id_columns"]), rules=rules,
        probability_sum_columns=tuple(contract["output_columns"])
            if len(contract["probability_columns"]) > 1 else ())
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
    fallback_state = {"done": False, "info": None}

    def publish_fallback():
        """Publish the constant-predictor submission once, at iteration zero or at the end."""
        if fallback_state["done"]:
            return fallback_state["info"]
        fallback_state["done"] = True
        fallback_state["info"] = _publish_fallback_submission(
            task, config, schema, publisher, run, y, metric, classes)
        return fallback_state["info"]

    def accept(spec, result):
        receipt = publisher(spec, result)
        runner.champion_score = result.score
        publications.append({"experiment_id": spec.experiment_id, "title": spec.proposal.title,
            "algorithm": spec.proposal.algorithm, "parameters": spec.proposal.parameters,
            "score": result.score, "metric": result.metric, "receipt": asdict(receipt),
            "artifacts": dict(result.artifacts)})
        try:
            print("ACCEPTED", spec.experiment_id, metric, result.score,
                  "seconds", round(result.duration_s, 2), flush=True)
        except BrokenPipeError:
            pass
    planner = CurriculumPlanner(QwenPlanner.from_env(), task_type=args.task_type,
                                allowed=allowed, enabled=resolve_curriculum(
                                    getattr(args, "curriculum", None)))
    orchestrator = (os.environ.get("ORCHESTRATOR") or "controller").strip().lower()
    if orchestrator == "graph":
        # T18 opt-in: the StateGraph re-expression of the same research loop.
        # Same planner/runner/publisher objects and the same journal event
        # contract; a champion published by the graph is indistinguishable
        # downstream. The controller stays the default until this graduates.
        from .controller import ResearchSummary
        from .journal import Journal
        from .mas_graph import run_research
        journal = Journal(run / "journals", task.task_id, planner.redactor)
        accepted = {"spec": None, "result": None}

        def graph_publisher(spec, result):
            accept(spec, result)
            accepted["spec"], accepted["result"] = spec, result

        raw = run_research(planner, runner, graph_publisher, journal, task=task,
                           limits=limits)
        summary = ResearchSummary(raw["run_directory"], raw["reason"],
                                  raw["experiments"], raw["elapsed_s"],
                                  accepted["spec"], accepted["result"],
                                  raw["llm_usage"])
    else:
        summary = ResearchController(
            planner,
            runner, run_directory=run / "journals",
            limits=limits, on_accept=accept,
            on_baseline_failed=publish_fallback).run(task)
    # Final blending happens inside the remaining budget and before the audit;
    # it never trains and cannot corrupt the published submission on failure.
    blend = None
    if config.get("panel_research_v2"):
        # Forecast regime: legacy OOF blending averages fold models with
        # unequal history, so the ensemble instead re-scores full-history
        # champions on the untouched audit period and is published only on a
        # measured improvement there. Failures keep the champion submission.
        if summary.best_result is not None:
            from .temporal_ensemble import blend_forecast_champions
            ensemble_budget = args.seconds - (time.monotonic() - started)
            blend = blend_forecast_champions(task, config, runner, publisher,
                                             publications, y=y,
                                             timeout_s=max(0.0, ensemble_budget))
            if blend.get("status") == "ensemble_published":
                print("FORECAST BLEND", blend["members"], "audit", blend["ensemble_audit_score"],
                      "single", blend["single_audit_score"], flush=True)
            elif blend.get("status") == "single_model_kept":
                print("FORECAST BLEND kept single champion; audit", blend.get("single_audit_score"),
                      "ensemble", blend.get("ensemble_audit_score"), flush=True)
            elif blend.get("reason"):
                print("FORECAST BLEND skipped:", blend["reason"], flush=True)
        else:
            blend = {"status": "skipped", "reason": "no trained champion"}
    publish_champion_refit = ((not config.get("panel_research_v2")
                               and bool(config.get("forecast_structure"))
                               and args.task_type == "regression")
                              or args.task_type == "classification")
    if publish_champion_refit:
        # Full-train champion refit instead of the OOF fold-average blend.
        # The blend averages test predictions of fold models that each saw
        # only 80% of the training rows, and its selection on the same random
        # OOF rows cannot see what a full-data refit gains. Measured on
        # replay protocols with known truth (26.10, work/night-replay):
        #   regression, forecast period-5: champion refit 40.11 RMSE vs
        #     published blend 43.27 and v8-style champions blend 42.60;
        #   classification, stratified 80/20 seed 42: champion refit Macro F1
        #     0.67370 (0.66888 in the baseline-curriculum run) vs published
        #     blend 0.66713 (0.66842); the blend also dropped the champion
        #     itself through the correlation filter.
        # The OOF blend stays for regression without forecast structure,
        # where no replay evidence exists either way.
        blend = {"status": "single_model_kept",
                 "reason": ("forecast-structured regression publishes the full-history champion refit"
                            if args.task_type == "regression" else
                            "classification publishes the calibrated full-train champion refit")}
    if not config.get("panel_research_v2") and not publish_champion_refit \
            and summary.best_result is not None and args.seconds - (time.monotonic() - started) > 30:
        try:
            # The reserved baseline (e000) is a cheap reference point, not a
            # candidate: on the classification replay its OOF diversity let it
            # into the published blend and cost measured quality (champion
            # refit 0.668876 vs published blend with the baseline 0.668419).
            blend_pool = [publication for publication in publications
                          if publication.get("algorithm") != "baseline"]
            for oof_candidate in _collect_oof_candidates(run / "experiments", publications):
                blend_pool.append(oof_candidate)
            blend = blend_published_experiments(task, publisher, blend_pool, y=y,
                                                contract=config.get("output_contract"))
            if blend and blend.get("status") == "ensemble_published":
                print("BLEND", blend["members"], "oof", blend["ensemble_oof_score"], flush=True)
        except Exception as exc:
            blend = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"[:500]}
            print("BLEND skipped:", blend["error"], flush=True)
    fallback = publish_fallback() if summary.best_result is None else fallback_state["info"]
    final = {"source": "real_training", "task": asdict(task), "research": asdict(summary),
             "blend": blend, "fallback": fallback,
             "audit": None, "submission_check": None, "elapsed_s": None}
    if summary.best_result is not None or fallback is not None:
        final["submission_check"] = asdict(inspect_submission(schema, args.published_output or run / "submission.csv"))
        audit_budget = args.seconds - (time.monotonic() - started) - 5
        if args.skip_audit:
            final["audit"] = {"status": "not_run", "reason": "platform_research_only"}
        elif summary.best_result is None:
            final["audit"] = {"status": "not_run", "reason": "no_trained_model"}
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
    return 0 if summary.best_result is not None or fallback is not None else 1


def _publish_fallback_submission(task, config, schema, publisher, run, y, metric, classes):
    """Guarantee a correct submission.csv even when every experiment failed.

    The constant predictor is a real prediction computed from fit rows only
    (median target, the most frequent class, or class frequencies for
    probability templates); the validation score of that constant is computed
    on validation rows against fit-row statistics, so the reported fallback
    score contains no leakage. It is published through the same schema
    validation and atomic replace as any model candidate and is recorded as
    statistical_fallback in the run result.
    """
    import numpy as np
    try:
        _, sample, _, _, _, _ = load_frames(config)
        contract = config.get("output_contract")
        if contract is None:
            contract = {"target": task.target, "output_columns": [task.target],
                        "prediction_kind": "number" if task.task_type == "regression" else "label",
                        "probability_columns": {}}
        fit_rows = y.iloc[config["train_indices"]]
        truth = y.iloc[config["valid_indices"]]
        constant = None
        prior = None
        if task.task_type == "regression":
            constant = float(fit_rows.median())
            prediction = np.full(len(truth), constant)
            score = compute_metric(metric, truth.to_numpy(dtype="float64"), prediction)
        else:
            # Class prior from fit rows only: the fallback score on validation
            # rows never sees validation targets (no leakage).
            frequencies = fit_rows.astype(str).value_counts(normalize=True)
            order = [str(value) for value in classes]
            constant = str(fit_rows.astype(str).value_counts().idxmax())
            prior = np.asarray([[float(frequencies.get(label, 0.0)) for label in order]],
                               dtype="float64")
            prior = prior / prior.sum(axis=1, keepdims=True)
            prediction = (np.repeat(prior, len(truth), axis=0)
                          if contract["prediction_kind"] == "probability"
                          else np.asarray([constant] * len(truth)))
            score = compute_metric(metric, truth.astype(str), prediction, classes=list(classes))
        # Fill the template's output columns per the contract: per-class
        # frequencies for probability templates, argmax of the same prior (the
        # most frequent class) for label templates, the constant for regression.
        if task.task_type == "regression":
            fill_submission_columns(sample, contract,
                                    regression_values=np.full(len(sample), constant))
        else:
            fill_submission_columns(sample, contract,
                                    probabilities=np.repeat(prior, len(sample), axis=0),
                                    classes=classes)
        # The publisher only accepts candidates inside the artifacts directory.
        directory = Path(publisher.artifacts_root) / "fallback"
        directory.mkdir(parents=True, exist_ok=True)
        csv_path = directory / "candidate.csv"
        sample.to_csv(csv_path, index=False)
        spec = ExperimentSpec("fallback", Hypothesis(
            "Статистический fallback",
            "Ни один обученный эксперимент не завершился успешно",
            "Константный прогноз сохраняет валидный формат сабмита до дедлайна",
            "constant", {}, "Гарантированный корректный CSV"))
        result = ExperimentResult("fallback", "succeeded", task.metric, task.validation_id,
            score=score, duration_s=0.0,
            diagnostics={"source": "statistical_fallback", "metric": metric,
                         "statistics_source": "fit_rows_only"},
            artifacts={"submission": str(csv_path.resolve())})
        publisher(spec, result)
        print("FALLBACK submission published with a constant predictor", flush=True)
        return {"status": "published", "constant": constant, "score": score,
                "statistics_source": "fit_rows_only",
                "submission": str(csv_path.resolve())}
    except Exception as exc:
        print("FALLBACK failed:", type(exc).__name__, exc, flush=True)
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"[:500]}


if __name__ == "__main__":
    raise SystemExit(main())
