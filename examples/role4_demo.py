"""Offline demonstration with SIMULATED scores and canned model replies.

Run from the repository root: python3 -m examples.role4_demo
This is a test fixture, not training on the hackathon's datasets or a Qwen benchmark.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from qwen_research import (ExperimentResult, QwenClient, QwenConfig, QwenPlanner,
                          ResearchController, ResearchLimits, TaskSpec)


def hypothesis(depth, title):
    return json.dumps({"action": "experiment", "title": title,
        "observation": "The supplied diagnostic summary reports errors on missing values",
        "hypothesis": "Check a small change in tree depth on the same validation rows",
        "algorithm": "catboost", "parameters": {"depth": depth, "iterations": 200},
        "expected_effect": "Compare RMSE to the current champion", "feature_code": None})


class DemoTransport:
    def __init__(self):
        self.replies = iter([hypothesis(4, "Проверить небольшую глубину"),
            hypothesis(8, "Проверить более глубокие деревья"),
            json.dumps({"action": "stop", "reason": "Demo scenario completed"})])

    def __call__(self, url, headers, payload, timeout_s):
        return {"choices": [{"message": {"content": next(self.replies)},
                              "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50}}


class DemoRunner:
    def run(self, task, spec, *, timeout_s):
        # Deliberately simulated: demonstrates accept/reject decisions, not ML quality.
        scores = {"baseline": 12.0, 4: 11.0, 8: 11.5}
        key = "baseline" if spec.proposal.algorithm == "baseline" else spec.proposal.parameters["depth"]
        return ExperimentResult(spec.experiment_id, "succeeded", task.metric,
            task.validation_id, score=scores[key], duration_s=0.01,
            diagnostics={"errors_on_missing_values": "higher than on complete rows"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".runs/role4-demo"))
    args = parser.parse_args()
    config = QwenConfig("offline-demo-placeholder", "https://unused.invalid/v1", "Qwen3.8-27B")
    planner = QwenPlanner(QwenClient(config, transport=DemoTransport()))
    task = TaskSpec("offline-demo", "regression", "target", "RMSE", "minimize",
        "fixed-demo-split", ("catboost",), description="Offline orchestration demonstration")
    def publish(spec, result):
        print(f"SIMULATED: accepted {spec.experiment_id}, RMSE={result.score}")
    summary = ResearchController(planner, DemoRunner(), run_directory=args.output,
        limits=ResearchLimits(total_seconds=60, reserve_seconds=10), on_accept=publish).run(task)
    print("Offline demo: no real Qwen request, no real ML training.")
    print("Best simulated RMSE:", summary.best_result.score)
    print("Journal and report:", summary.run_directory)


if __name__ == "__main__":
    main()
