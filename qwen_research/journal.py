"""Durable, task-local event journal and atomic champion metadata."""
from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .contracts import json_text


class Redactor:
    def __init__(self, secrets: Iterable[str] = ()):
        self.secrets = tuple(s for s in secrets if s)

    def clean(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {
                str(k): "[REDACTED]" if re.search(
                    r"(?i)(api[_-]?key|authorization|password|secret|access[_-]?token|refresh[_-]?token|cookie)", str(k)
                ) else self.clean(v) for k, v in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [self.clean(v) for v in value]
        if isinstance(value, str):
            for secret in self.secrets:
                value = value.replace(secret, "[REDACTED]")
            value = re.sub(r"(?i)\bBearer\s+[^\s\"']+", "Bearer [REDACTED]", value)
            return re.sub(r"\bsk-[A-Za-z0-9_-]{8,}\b", "[REDACTED]", value)
        return value


def atomic_json(path: Path, value: Any) -> None:
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(json_text(value) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class Journal:
    """One writer per run. Each invocation creates a fresh, isolated directory."""

    def __init__(self, directory: Path, task_id: str, redactor: Redactor):
        self.run_id = uuid.uuid4().hex
        self.directory = Path(directory) / self.run_id
        self.directory.mkdir(parents=True, exist_ok=False)
        self.task_id = task_id
        self.redactor = redactor
        self.sequence = 0

    def event(self, event_type: str, **data: Any) -> None:
        self.sequence += 1
        record = {"seq": self.sequence, "run_id": self.run_id, "task_id": self.task_id,
                  "time": datetime.now(timezone.utc).isoformat(), "event": event_type,
                  "data": self.redactor.clean(data)}
        with (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json_text(record) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def champion(self, value: Any) -> None:
        atomic_json(self.directory / "champion.json", self.redactor.clean(value))

    def finish(self, value: Any) -> None:
        atomic_json(self.directory / "summary.json", self.redactor.clean(value))

    def report(self) -> Path:
        lines = ["# Журнал AutoResearch", "", f"Задача: `{self.task_id}`", "",
                 "| Эксперимент | Гипотеза | Статус | Метрика | Решение |", "|---|---|---|---|---|"]
        titles = {}
        decisions = {}
        rows = []
        stop_reason = ""
        def cell(value):
            return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")[:300]
        for line in (self.directory / "events.jsonl").read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            data = record["data"]
            if record["event"] == "experiment_started":
                titles[data["spec"]["experiment_id"]] = data["spec"]["proposal"]["title"]
            elif record["event"] == "experiment_result":
                result = data["result"]
                ident = result["experiment_id"]
                rows.append([ident, titles.get(ident, ""), result["status"], result["score"]])
            elif record["event"] in {"accepted", "rejected", "publish_failed"}:
                decisions[data["experiment_id"]] = record["event"] + (
                    ": " + data["reason"] if "reason" in data else "")
            elif record["event"] == "invalid_result":
                rows.append([data["experiment_id"], titles.get(data["experiment_id"], ""),
                             "invalid", "—"])
                decisions[data["experiment_id"]] = data["error"]
            elif record["event"] == "stopped":
                stop_reason = data["reason"]
        for row in rows:
            lines.append("| " + " | ".join(map(cell, row + [decisions.get(row[0], "")])) + " |")
        lines.extend(["", "Причина завершения: " + cell(stop_reason)])
        path = self.directory / "report.md"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path
