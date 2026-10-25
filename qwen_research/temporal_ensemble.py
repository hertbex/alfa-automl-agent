"""Forecast-regime ensemble: audit-period weights over full-history forecasts.

Legacy OOF blending averages test predictions of fold models whose training
history differs per fold. In a forecast regime (every test period is later
than every train period) that mixes unequal-history models, so the panel v2
policy keeps the full-refit champion instead. This module recovers the
ensemble without that defect:

1. Every published champion already carries a full-train refit forecast
   (candidate.csv); no member ever predicts the future with less history
   than another.
2. Each member is retrained once on the whole development pool with its
   recorded iteration count and scored on the untouched audit period. Audit
   rows are structurally excluded from every member training pool.
3. Weights are proportional to the inverse audit error, and the ensemble is
   published only when the blended audit prediction strictly improves the
   best single member on the same audit rows.

No dataset or column constants. Any failure degrades to keeping the champion.
"""
import math
from pathlib import Path

from .contracts import ExperimentResult, ExperimentSpec, Hypothesis
from .metrics import compute_metric, metric_direction
from .metrics import improved as metric_improved

MIN_IMPROVEMENT = 1e-9
MAX_MEMBERS = 3
MIN_MEMBER_SECONDS = 30.0
PUBLISH_RESERVE_SECONDS = 20.0


def inverse_error_weights(scores):
    """Direction-aware weights for minimize metrics; sums to one."""
    weights = [1.0 / max(float(score), 1e-12) for score in scores]
    total = sum(weights)
    return [weight / total for weight in weights]


def blend_forecast_champions(task, config, runner, publisher, publications, *,
                             y, timeout_s):
    """Weight full-history champion forecasts by untouched-audit performance.

    Returns a status dict mirroring blending.blend_published_experiments:
    ensemble_published, single_model_kept or skipped with a reason. Never
    raises to the caller; every failure path keeps the published champion.
    """
    info = {"status": "skipped", "reason": None, "members": [], "weights": [],
            "audit_scores": {}}
    try:
        return _blend(task, config, runner, publisher, publications, y=y,
                      timeout_s=timeout_s, info=info)
    except Exception as exc:
        info["status"] = "failed"
        info["reason"] = f"{type(exc).__name__}: {exc}"[:500]
        return info


def _blend(task, config, runner, publisher, publications, *, y, timeout_s, info):
    import numpy as np
    if task.task_type != "regression":
        info["reason"] = "forecast ensemble is regression-only"
        return info
    if metric_direction(task.metric) != "minimize":
        # Direction guard: this scheme ranks members by ascending score and
        # weights them by inverse error. For a maximize metric (e.g. R2) both
        # steps are wrong: a model with R2=0.6 would outrank R2=0.9 and soak
        # up the larger weight. Instead of re-sorting (inverse weights would
        # still be meaningless for R2), the whole scheme is refused and the
        # already verified champion stays published.
        info["reason"] = (f"forecast ensemble ranks and weights members as errors; "
                          f"{task.metric} is a maximize metric, so the scheme is "
                          "disabled and the verified champion is kept")
        return info
    audit_rows = [int(row) for row in (config.get("audit_indices") or [])]
    if len(audit_rows) < 2:
        info["reason"] = "forecast policy has no audit period rows"
        return info
    candidates = [p for p in publications
                  if isinstance(p.get("score"), (int, float)) and math.isfinite(p["score"])
                  and (p.get("artifacts") or {}).get("submission")
                  and Path(p["artifacts"]["submission"]).is_file()
                  and (p.get("artifacts") or {}).get("metadata")
                  and Path(p["artifacts"]["metadata"]).is_file()]
    candidates.sort(key=lambda p: p["score"])
    candidates = candidates[:MAX_MEMBERS]
    if len(candidates) < 2:
        info["reason"] = "fewer than two full-refit champions"
        return info
    budget = float(timeout_s) - PUBLISH_RESERVE_SECONDS
    members = []
    for position, publication in enumerate(candidates):
        share = (budget - sum(member["duration_s"] for member in members)) / (len(candidates) - position)
        if share < MIN_MEMBER_SECONDS:
            break
        member = runner.forecast_member(publication, timeout_s=share)
        if member is not None:
            members.append(member)
    if len(members) < 2:
        info["reason"] = "member training did not produce two audit-scored forecasts"
        return info
    members.sort(key=lambda member: member["score"])
    truth = np.asarray(y.iloc[audit_rows], dtype="float64")
    for member in members:
        if len(member["rows"]) != len(audit_rows) or not np.array_equal(member["rows"], np.asarray(audit_rows)):
            info["reason"] = "member audit rows do not match the fixed audit holdout"
            return info
        if not np.isfinite(member["prediction"]).all():
            info["reason"] = "member audit prediction is not finite"
            return info
    best_single = float(members[0]["score"])
    weights = inverse_error_weights([member["score"] for member in members])
    blended = np.sum([weight * member["prediction"]
                      for weight, member in zip(weights, members)], axis=0)
    blended_score = float(compute_metric(task.metric, truth, blended))
    info["members"] = [member["experiment_id"] for member in members]
    info["weights"] = [float(weight) for weight in weights]
    info["audit_scores"] = {member["experiment_id"]: member["score"] for member in members}
    if not metric_improved(blended_score, best_single, task.metric,
                           min_improvement=MIN_IMPROVEMENT):
        info["status"] = "single_model_kept"
        info["reason"] = None
        info["ensemble_audit_score"] = blended_score
        info["single_audit_score"] = best_single
        return info
    # The published test forecast stays full-history: weighted average of the
    # saved full-train refit predictions (candidate.csv) of the same members.
    import pandas as pd
    sample = pd.read_csv(publisher.schema.sample_path, dtype=str, keep_default_na=False)
    combined_test = np.zeros(len(sample), dtype="float64")
    output_column = task.target
    for weight, member in zip(weights, members):
        publication = next(p for p in candidates
                           if str(p.get("experiment_id")) == member["experiment_id"])
        forecast = pd.read_csv(publication["artifacts"]["submission"],
                               usecols=[output_column])[output_column].to_numpy(dtype="float64")
        if len(forecast) != len(sample) or not np.isfinite(forecast).all():
            info["status"] = "single_model_kept"
            info["reason"] = "full-history forecast is incomplete or non-finite"
            return info
        combined_test += weight * forecast
    fill_contract = {"target": task.target, "id_columns": [],
                     "output_columns": [output_column], "prediction_kind": "number",
                     "probability_columns": {}, "metric": task.metric}
    from .metrics import fill_submission_columns
    fill_submission_columns(sample, fill_contract, regression_values=combined_test)
    blend_directory = publisher.artifacts_root / "forecast-blend"
    blend_directory.mkdir(parents=True, exist_ok=True)
    candidate_csv = blend_directory / "candidate.csv"
    sample.to_csv(candidate_csv, index=False)
    experiment = ExperimentSpec("forecast-blend", Hypothesis(
        "Временной ансамбль чемпионов на аудите",
        f"{len(members)} чемпионов с full-history прогнозами и оценкой на нетронутом аудите",
        "Веса по обратной ошибке аудита снижают ошибку относительно лучшего одиночного чемпиона",
        "blend", {},
        f"Аудит-метрика {blended_score} против {best_single} у одиночной модели"))
    result = ExperimentResult("forecast-blend", "succeeded", task.metric, task.validation_id,
        score=blended_score, duration_s=0.0,
        diagnostics={"members": info["members"], "weights": info["weights"],
                     "single_audit_score": best_single, "audit_rows": len(audit_rows),
                     "metric": task.metric, "regime": "forecast_audit_gated"},
        artifacts={"submission": str(candidate_csv.resolve())})
    publisher(experiment, result)
    info["status"] = "ensemble_published"
    info["experiment_id"] = "forecast-blend"
    info["ensemble_audit_score"] = blended_score
    info["single_audit_score"] = best_single
    return info
