"""Validate a CSV candidate against a trusted template, then publish atomically.

The runtime constructs the schema; neither Qwen nor generated feature code controls
it. One publisher/writer per task. This module is not a process security boundary.
"""
from __future__ import annotations

import csv
import hashlib
import io
import math
import os
import re
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Tuple

from .contracts import ContractError, ExperimentResult, ExperimentSpec, TaskSpec

MAX_CSV_BYTES = 100 * 1024 * 1024
MAX_ROWS = 2_000_000
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")


class SubmissionError(ValueError):
    """No raw cells, credentials or external error bodies in error messages."""


@dataclass(frozen=True)
class PredictionRule:
    kind: str = "number"
    labels: Tuple[str, ...] = ()

    def __post_init__(self):
        if self.kind not in ("number", "label", "probability"):
            raise SubmissionError("Unknown prediction rule")
        if (not isinstance(self.labels, tuple)
                or any(not isinstance(x, str) or not x.strip() for x in self.labels)
                or len(set(self.labels)) != len(self.labels)):
            raise SubmissionError("Labels must be a tuple of unique nonempty strings")
        if (self.kind == "label") != bool(self.labels):
            raise SubmissionError("Explicit allowed labels are required for label predictions only")


def _open_regular(path: Path):
    # NONBLOCK avoids hanging on a FIFO; NOFOLLOW rejects final-component symlinks
    # where available. The runtime must still isolate writers and protect parents.
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise SubmissionError("CSV source must be a regular file")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def _template_bytes(path: Path) -> bytes:
    with _open_regular(path) as stream:
        content = stream.read(MAX_CSV_BYTES + 1)
    if len(content) > MAX_CSV_BYTES:
        raise SubmissionError("Template exceeds the CSV size limit")
    return content


def _reader(content: bytes):
    return csv.reader(io.TextIOWrapper(io.BytesIO(content), encoding="utf-8-sig", newline=""), strict=True)


def _header(reader):
    result = next(reader, None)
    if (not result or any(not name.strip() for name in result)
            or len(result) != len(set(result))):
        raise SubmissionError("CSV header is missing, empty or duplicated")
    return tuple(result)


@dataclass(frozen=True)
class SubmissionSchema:
    sample_path: Path
    columns: Tuple[str, ...]
    id_columns: Tuple[str, ...]
    rules: Tuple[Tuple[str, PredictionRule], ...]
    expected_rows: int
    template_sha256: str
    probability_sum_columns: Tuple[str, ...] = ()

    @classmethod
    def from_sample(cls, sample_path: Path, *, id_columns: Tuple[str, ...],
                    rules: Mapping[str, PredictionRule],
                    probability_sum_columns: Tuple[str, ...] = ()):
        """Freeze structure and template digest before research begins.

        Sample predictions are ignored. ID values/order and row count are trusted.
        All prediction columns must have explicit rules, including private formats.
        """
        if (not isinstance(id_columns, tuple) or not isinstance(probability_sum_columns, tuple)
                or not isinstance(rules, Mapping) or not rules
                or any(not isinstance(k, str) or not k.strip() or not isinstance(v, PredictionRule)
                       for k, v in rules.items())
                or any(not isinstance(k, str) or not k.strip() for k in id_columns)
                or len(id_columns) != len(set(id_columns)) or set(id_columns) & set(rules)
                or any(not isinstance(k, str) for k in probability_sum_columns)
                or len(probability_sum_columns) != len(set(probability_sum_columns))):
            raise SubmissionError("Invalid submission schema configuration")
        if any(k not in rules or rules[k].kind != "probability" for k in probability_sum_columns):
            raise SubmissionError("Probability sum group must contain probability columns only")
        try:
            path = Path(sample_path).absolute()
            content = _template_bytes(path)
            reader = _reader(content)
            columns = _header(reader)
            if set(columns) != set(id_columns) | set(rules):
                raise SubmissionError("Every template column must be an ID or have a prediction rule")
            positions = [columns.index(k) for k in id_columns]
            seen = set()
            rows = 0
            for row in reader:
                rows += 1
                if rows > MAX_ROWS:
                    raise SubmissionError("Template exceeds the row limit")
                if len(row) != len(columns):
                    raise SubmissionError("Template has a malformed row")
                if positions:
                    ident = tuple(row[i] for i in positions)
                    if any(not value.strip() for value in ident) or ident in seen:
                        raise SubmissionError("Template IDs must be nonempty and unique")
                    seen.add(ident)
            if not rows:
                raise SubmissionError("Template must contain test rows")
            return cls(path, columns, id_columns, tuple(rules.items()), rows,
                       hashlib.sha256(content).hexdigest(), probability_sum_columns)
        except (OSError, UnicodeError, csv.Error):
            raise SubmissionError("Cannot read the UTF-8 CSV template") from None


@dataclass(frozen=True)
class PublishReceipt:
    experiment_id: str
    rows: int
    size_bytes: int
    sha256: str
    output_path: str


@dataclass(frozen=True)
class CSVInspection:
    rows: int
    size_bytes: int
    sha256: str


def inspect_submission(schema: SubmissionSchema, path: Path) -> CSVInspection:
    """Check a stable private copy without modifying the published file.

    The receipt describes that snapshot, not a promise that another process will
    never replace the original afterward. Run after stopping task writers.
    """
    try:
        template = _template_bytes(schema.sample_path)
        if hashlib.sha256(template).hexdigest() != schema.template_sha256:
            raise SubmissionError("Trusted submission template changed during research")
        with tempfile.TemporaryDirectory(prefix="submission-check-") as directory:
            snapshot = Path(directory) / "snapshot.csv"
            size = 0
            digest = hashlib.sha256()
            with _open_regular(Path(path)) as source, snapshot.open("wb") as target:
                while True:
                    chunk = source.read(64 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_CSV_BYTES:
                        raise SubmissionError("Submission exceeds the CSV size limit")
                    digest.update(chunk)
                    target.write(chunk)
            _validate_csv(schema, snapshot, template)
            return CSVInspection(schema.expected_rows, size, digest.hexdigest())
    except SubmissionError:
        raise
    except (OSError, UnicodeError, csv.Error, ValueError, TypeError, OverflowError):
        raise SubmissionError("Cannot inspect the saved submission CSV") from None


def _validate_csv(schema: SubmissionSchema, snapshot: Path, template: bytes):
    template_reader = _reader(template)
    if _header(template_reader) != schema.columns:
        raise SubmissionError("Template header changed")
    with snapshot.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if _header(reader) != schema.columns:
            raise SubmissionError("Candidate columns or their order differ from the template")
        id_positions = [schema.columns.index(k) for k in schema.id_columns]
        rules = [(schema.columns.index(k), rule) for k, rule in schema.rules]
        groups = [schema.columns.index(k) for k in schema.probability_sum_columns]
        rows = 0
        for expected in template_reader:
            row = next(reader, None)
            rows += 1
            if row is None or len(row) != len(schema.columns):
                raise SubmissionError(f"Candidate row {rows} is missing or malformed")
            if any(row[i] != expected[i] for i in id_positions):
                raise SubmissionError(f"Candidate ID/order mismatch at row {rows}")
            numeric = {}
            for index, rule in rules:
                value = row[index]
                if rule.kind == "label":
                    if value not in rule.labels:
                        raise SubmissionError(f"Unknown class label at row {rows}")
                else:
                    if not NUMBER.fullmatch(value):
                        raise SubmissionError(f"Invalid numeric prediction at row {rows}")
                    number = float(value)
                    if not math.isfinite(number):
                        raise SubmissionError(f"Non-finite numeric prediction at row {rows}")
                    if rule.kind == "probability" and not 0 <= number <= 1:
                        raise SubmissionError(f"Probability outside [0, 1] at row {rows}")
                    numeric[index] = number
            if groups and abs(math.fsum(numeric[i] for i in groups) - 1.0) > 1e-6:
                raise SubmissionError(f"Class probabilities do not sum to 1 at row {rows}")
        if next(reader, None) is not None or rows != schema.expected_rows:
            raise SubmissionError("Candidate has an incorrect number of rows")


class SubmissionPublisher:
    """Use as ResearchController.on_accept; runner supplies artifacts['submission'].

    Copy to an independent temporary file before validation. Publish only the exact
    bytes validated. All ordinary failure paths before replace retain the old file.
    No training, scoring, model loading or LLM calls are performed.
    """

    def __init__(self, task: TaskSpec, schema: SubmissionSchema, *,
                 artifacts_root: Path, output_path: Path):
        if not isinstance(task, TaskSpec) or not isinstance(schema, SubmissionSchema):
            raise SubmissionError("A trusted task and schema are required")
        if Path(output_path).suffix.lower() != ".csv":
            raise SubmissionError("Published predictions must use a .csv path")
        self.task = task
        self.schema = schema
        self.artifacts_root = Path(artifacts_root).resolve()
        self.output_path = Path(output_path).absolute()
        if self.output_path.resolve() == schema.sample_path.resolve():
            raise SubmissionError("Output must not overwrite the submission template")

    def _validate_snapshot(self, snapshot: Path, template: bytes):
        _validate_csv(self.schema, snapshot, template)

    def __call__(self, spec: ExperimentSpec, result: ExperimentResult) -> PublishReceipt:
        temporary = None
        try:
            result.validate(self.task, spec)
            if result.status != "succeeded":
                raise SubmissionError("Only successful experiments may publish predictions")
            reference = result.artifacts.get("submission")
            if not reference:
                raise SubmissionError("Runner must return artifacts['submission']")
            source = Path(reference)
            if not source.is_absolute():
                source = self.artifacts_root / source
            # Check containment; open the original path to retain NOFOLLOW behavior.
            resolved = source.resolve()
            if not resolved.is_relative_to(self.artifacts_root):
                raise SubmissionError("Submission candidate is outside the task artifacts directory")
            if resolved == self.output_path.resolve():
                raise SubmissionError("Candidate must be separate from the published output")
            template = _template_bytes(self.schema.sample_path)
            if hashlib.sha256(template).hexdigest() != self.schema.template_sha256:
                raise SubmissionError("Trusted submission template changed during research")
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(prefix=".submission-", dir=str(self.output_path.parent))
            digest = hashlib.sha256()
            size = 0
            with os.fdopen(fd, "wb") as target, _open_regular(source) as stream:
                while True:
                    chunk = stream.read(64 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_CSV_BYTES:
                        raise SubmissionError("Candidate exceeds the CSV size limit")
                    digest.update(chunk)
                    target.write(chunk)
                target.flush()
                os.fsync(target.fileno())
            self._validate_snapshot(Path(temporary), template)
            receipt = PublishReceipt(spec.experiment_id, self.schema.expected_rows, size,
                                     digest.hexdigest(), str(self.output_path))
            # Final fallible operation: no metadata writes after replacement.
            os.replace(temporary, self.output_path)
            return receipt
        except SubmissionError:
            raise
        except (OSError, UnicodeError, csv.Error, ValueError, TypeError, OverflowError, ContractError):
            raise SubmissionError("Cannot validate or atomically publish the candidate CSV") from None
        finally:
            if temporary is not None:
                try:
                    os.unlink(temporary)
                except OSError:
                    # A failed cleanup must not hide the validation error or turn
                    # an already completed atomic publication into a failure.
                    pass
