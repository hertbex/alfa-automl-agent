"""Offline final check; no repair, training, network or changes to predictions.

python3 -m qwen_research.preflight --config PATH --submission CSV --output-dir DIR
Add --run PATH_TO_ONE_JOURNAL to include experiment status and warnings.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .dashboard import DashboardError, read_run
from .journal import Redactor, atomic_json
from .submission import PredictionRule, SubmissionError, SubmissionSchema, inspect_submission

MAX_CONFIG_BYTES = 1024 * 1024


class PreflightError(ValueError):
    pass


def write_config(schema: SubmissionSchema, task_id: str, path: Path) -> Path:
    """Call from the trusted runtime BEFORE research; protect this file afterward."""
    path = Path(path)
    if not isinstance(task_id, str) or not task_id.strip() or path.suffix.lower() != ".json":
        raise PreflightError("Нужны task_id и путь конфигурации .json")
    if path.exists():
        raise PreflightError("Конфигурация уже существует; исходная схема не перезаписана")
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, {"version": 1, "task_id": task_id,
        "sample_submission": str(schema.sample_path.resolve()),
        "template_sha256": schema.template_sha256,
        "id_columns": list(schema.id_columns),
        "predictions": {name: {"kind": rule.kind, "labels": list(rule.labels)}
                        for name, rule in schema.rules},
        "probability_sum_columns": list(schema.probability_sum_columns)})
    return path


def _object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate configuration key")
        obj[key] = value
    return obj


def load_config(path: Path):
    try:
        path = Path(path)
        with path.open("rb") as stream:
            content = stream.read(MAX_CONFIG_BYTES + 1)
        if len(content) > MAX_CONFIG_BYTES:
            raise PreflightError("Конфигурация превышает 1 MiB")
        data = json.loads(content.decode("utf-8"), object_pairs_hook=_object)
        required = {"version", "task_id", "sample_submission", "template_sha256",
                    "id_columns", "predictions", "probability_sum_columns"}
        if (not isinstance(data, dict) or set(data) != required
                or type(data["version"]) is not int or data["version"] != 1
                or not isinstance(data["task_id"], str) or not data["task_id"].strip()
                or not isinstance(data["sample_submission"], str) or not data["sample_submission"]
                or not isinstance(data["template_sha256"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", data["template_sha256"])
                or not isinstance(data["id_columns"], list)
                or not isinstance(data["probability_sum_columns"], list)
                or not isinstance(data["predictions"], dict)):
            raise PreflightError("Неверная структура доверенной конфигурации")
        rules = {}
        for name, definition in data["predictions"].items():
            if (not isinstance(definition, dict) or set(definition) != {"kind", "labels"}
                    or not isinstance(definition["labels"], list)):
                raise PreflightError("Неверное правило прогнозов")
            rules[name] = PredictionRule(definition["kind"], tuple(definition["labels"]))
        sample = Path(data["sample_submission"])
        if not sample.is_absolute():
            sample = path.resolve().parent / sample
        schema = SubmissionSchema.from_sample(sample, id_columns=tuple(data["id_columns"]),
            rules=rules, probability_sum_columns=tuple(data["probability_sum_columns"]))
        if schema.template_sha256 != data["template_sha256"]:
            raise PreflightError("Шаблон изменился после фиксации доверенной схемы")
        return data["task_id"], schema
    except PreflightError:
        raise
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        raise PreflightError("Не удалось прочитать доверенную конфигурацию и шаблон") from None


def check(config_path: Path, submission_path: Path, run_directory=None) -> dict:
    """Return format status, never a claim about hidden-test quality or score."""
    task_id, schema = load_config(config_path)
    findings = []
    receipt = None
    try:
        receipt = asdict(inspect_submission(schema, submission_path))
    except SubmissionError as exc:
        findings.append({"level": "error", "code": "invalid_csv", "message": str(exc)})
    journal = {"state": "not_checked"}
    code = 0 if receipt is not None else 1
    if run_directory is not None:
        try:
            run = read_run(run_directory)
            if run["task_id"] != task_id:
                raise PreflightError("Журнал относится к другой задаче")
            journal = {"state": "finished" if run["finished"] else "incomplete",
                "run_id": run["run_id"], "stop_reason": run["stop_reason"],
                "metric": run["metric"], "accepted_experiment": run["timeline"][-1]["best_id"]}
            if not run["finished"]:
                findings.append({"level": "warning", "code": "interrupted_run",
                    "message": "Нет события завершения: CSV проверен независимо от журнала"})
            for warning in run["warnings"]:
                findings.append({"level": "warning", "code": "journal_warning", "message": warning})
        except (DashboardError, PreflightError, OSError, ValueError, TypeError,
                KeyError, AttributeError, RecursionError):
            journal = {"state": "invalid_or_wrong_task"}
            code = 2
            findings.append({"level": "error", "code": "invalid_journal",
                "message": "Указанный журнал не читается или относится к другой задаче"})
    else:
        findings.append({"level": "warning", "code": "no_journal", "message": "Журнал не проверялся"})
    findings.append({"level": "info", "code": "scope",
        "message": "Проверен формат снимка CSV. Качество модели и соответствие CSV лидеру не доказаны"})
    return Redactor().clean({"version": 1, "checked_at": datetime.now(timezone.utc).isoformat(),
        "task_id": task_id, "csv_format_valid": receipt is not None,
        "exit_code": code, "submission": receipt, "journal": journal, "findings": findings})


def markdown(report: dict) -> str:
    def safe(value):
        return html.escape(str(value)).replace("\n", " ").replace("\r", " ")
    lines = ["# Проверка перед сдачей", "", "Задача: " + safe(report["task_id"]),
        "", "Формат CSV: " + ("прошёл проверку" if report["csv_format_valid"] else "ошибка"),
        "Код завершения: " + str(report["exit_code"]), ""]
    if report["submission"]:
        receipt = report["submission"]
        lines += ["Строк: " + str(receipt["rows"]), "Байтов: " + str(receipt["size_bytes"]),
                  "SHA-256 снимка: " + receipt["sha256"], ""]
    lines += ["Состояние журнала: " + safe(report["journal"]["state"]), ""]
    lines += ["- " + safe(item["level"]) + ": " + safe(item["message"]) for item in report["findings"]]
    return "\n".join(lines) + "\n"


def export_report(report: dict, output_directory: Path, *, protected_paths=()):
    directory = Path(output_directory)
    json_path, md_path = directory / "preflight.json", directory / "preflight.md"
    protected = {Path(p).resolve() for p in protected_paths}
    if json_path.resolve() in protected or md_path.resolve() in protected:
        raise PreflightError("Отчёт не должен перезаписывать входные файлы")
    directory.mkdir(parents=True, exist_ok=True)
    atomic_json(json_path, report)
    # Each file is atomic separately; both carry the same checked_at in JSON source.
    import os
    import tempfile
    fd, name = tempfile.mkstemp(prefix=".preflight-", dir=str(directory))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(markdown(report))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, md_path)
    finally:
        try:
            os.unlink(name)
        except OSError:
            pass
    return json_path, md_path


def main():
    # Local Windows consoles often default to a legacy code page that cannot
    # encode the report lines; degrade gracefully instead of crashing after a
    # successful check. The platform itself runs under UTF-8.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, OSError):  # pragma: no cover - exotic streams
            pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("preflight-report"))
    args = parser.parse_args()
    try:
        report = check(args.config, args.submission, args.run)
        _, schema = load_config(args.config)
    except PreflightError as exc:
        parser.exit(2, str(exc) + "\n")
    try:
        paths = export_report(report, args.output_dir,
            protected_paths=(args.config, args.submission, schema.sample_path))
    except (OSError, PreflightError) as exc:
        parser.exit(3, (str(exc) if isinstance(exc, PreflightError) else "Не удалось записать отчёт") + "\n")
    print("Формат CSV:", "прошёл проверку" if report["csv_format_valid"] else "ошибка")
    print("Код завершения:", report["exit_code"])
    print("Отчёт:", paths[1].resolve())
    raise SystemExit(report["exit_code"])


if __name__ == "__main__":
    main()
