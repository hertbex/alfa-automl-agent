"""Real CSV publication; SIMULATED model replies/scores, no actual ML training.

python3 -m examples.submission_demo --output .runs/submission-demo
"""
import argparse
import json
import uuid
from pathlib import Path

from qwen_research import (ExperimentResult, PredictionRule, QwenClient, QwenConfig,
    QwenPlanner, ResearchController, ResearchLimits, SubmissionPublisher,
    SubmissionSchema, TaskSpec)
from examples.role4_demo import DemoTransport


class CandidateRunner:
    def __init__(self, directory):
        self.directory = directory

    def run(self, task, spec, *, timeout_s):
        path = self.directory / (spec.experiment_id + ".csv")
        if spec.experiment_id == "e000":
            score, predictions = 12., "001,12\n002,15\n"
        elif spec.proposal.parameters["depth"] == 4:
            score, predictions = 11., "001,11\n002,14\n"
        else:
            # Simulate a stronger validation score paired with a broken test file.
            score, predictions = 9., "001,9\n"
        path.write_text("id,target\n" + predictions, encoding="utf-8")
        return ExperimentResult(spec.experiment_id, "succeeded", task.metric,
            task.validation_id, score=score, artifacts={"submission": str(path.resolve())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".runs/submission-demo"))
    args = parser.parse_args()
    directory = args.output / uuid.uuid4().hex
    artifacts = directory / "candidates"
    artifacts.mkdir(parents=True)
    sample = directory / "sample_submission.csv"
    sample.write_text("id,target\n001,0\n002,0\n", encoding="utf-8")
    task = TaskSpec("offline-demo", "regression", "target", "RMSE", "minimize",
                    "fixed-demo-split", ("catboost",),
                    description="SIMULATED predictions and scores; real CSV publisher")
    schema = SubmissionSchema.from_sample(sample, id_columns=("id",),
                                           rules={"target": PredictionRule("number")})
    publisher = SubmissionPublisher(task, schema, artifacts_root=artifacts,
                                    output_path=directory / "submission.csv")
    planner = QwenPlanner(QwenClient(
        QwenConfig("offline-placeholder", "https://unused.invalid/v1", "Qwen3.8-27B"),
        transport=DemoTransport()))
    summary = ResearchController(planner, CandidateRunner(artifacts), on_accept=publisher,
        run_directory=directory / "journals", limits=ResearchLimits(
            total_seconds=60, reserve_seconds=10)).run(task)
    events = [json.loads(s) for s in (Path(summary.run_directory) / "events.jsonl").read_text().splitlines()]
    expected = "id,target\n001,11\n002,14\n"
    if ((directory / "submission.csv").read_text() != expected
            or summary.best_result.experiment_id != "e001"
            or not any(e["event"] == "publish_failed" for e in events)):
        raise RuntimeError("Publication demo failed to preserve the previous valid champion")
    print("SIMULATED scores: 12 -> 11 -> 9 (last candidate has a missing row).")
    print("Confirmed: malformed candidate rejected; previous predictions remain.")
    print("Actual submission file:", (directory / "submission.csv").resolve())
    print("Journal:", Path(summary.run_directory).resolve())
    print("No live Qwen API calls or ML training were performed.")


if __name__ == "__main__":
    main()
