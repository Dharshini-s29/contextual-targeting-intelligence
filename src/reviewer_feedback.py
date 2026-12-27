"""Append-only local ledger for human review decisions."""

from __future__ import annotations

import csv
import logging
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd

logger = logging.getLogger(__name__)

FEEDBACK_COLUMNS = [
    "feedback_id", "timestamp_utc", "reviewer", "dataset", "row_index", "url",
    "baseline_score", "experimental_score", "suggested_classification", "decision",
    "corrected_classification", "comment",
]
DECISIONS = {"approve", "reject", "further_review"}
CLASSIFICATIONS = {"Relevant", "Needs review", "Not relevant"}
DATASETS = {"matches", "misses"}


def append_feedback(
    path: str | Path,
    *,
    reviewer: str,
    dataset: str,
    row_index: int,
    url: str,
    baseline_score: int,
    experimental_score: int,
    suggested_classification: str,
    decision: str,
    corrected_classification: str = "",
    comment: str = "",
) -> dict[str, str]:
    """Append one validated reviewer decision without editing earlier decisions."""
    reviewer = reviewer.strip()
    if not reviewer:
        raise ValueError("reviewer must not be empty")
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {sorted(DATASETS)}")
    if int(row_index) < 1:
        raise ValueError("row_index must be at least 1")
    if decision not in DECISIONS:
        raise ValueError(f"decision must be one of {sorted(DECISIONS)}")
    if suggested_classification not in CLASSIFICATIONS:
        raise ValueError("suggested_classification is not a supported classification")
    if corrected_classification and corrected_classification not in CLASSIFICATIONS:
        raise ValueError("corrected_classification is not a supported classification")
    for name, value in (("baseline_score", baseline_score), ("experimental_score", experimental_score)):
        if not 0 <= int(value) <= 100:
            raise ValueError(f"{name} must be between 0 and 100")
    if not url.strip():
        raise ValueError("url must not be empty")
    if len(comment) > 5000:
        raise ValueError("comment must be 5000 characters or fewer")

    record = {
        "feedback_id": str(uuid4()),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reviewer": reviewer,
        "dataset": dataset,
        "row_index": str(int(row_index)),
        "url": url,
        "baseline_score": str(int(baseline_score)),
        "experimental_score": str(int(experimental_score)),
        "suggested_classification": suggested_classification,
        "decision": decision,
        "corrected_classification": corrected_classification,
        "comment": comment.strip(),
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not destination.exists() or destination.stat().st_size == 0
    if not needs_header:
        with destination.open("r", encoding="utf-8", newline="") as existing_file:
            existing_columns = next(csv.reader(existing_file), [])
        if existing_columns != FEEDBACK_COLUMNS:
            raise ValueError(f"Feedback ledger schema mismatch in {destination}")

    with destination.open("a", encoding="utf-8", newline="") as feedback_file:
        writer = csv.DictWriter(feedback_file, fieldnames=FEEDBACK_COLUMNS, lineterminator="\n")
        if needs_header:
            writer.writeheader()
        writer.writerow(record)
        feedback_file.flush()
    logger.info("Appended reviewer feedback %s for %s row %s", record["feedback_id"], dataset, row_index)
    return record


def load_feedback(path: str | Path) -> pd.DataFrame:
    """Load the full feedback history; return an empty frame when no ledger exists."""
    source = Path(path)
    if not source.exists():
        return pd.DataFrame(columns=FEEDBACK_COLUMNS)
    frame = pd.read_csv(source, dtype=str, keep_default_na=False)
    if list(frame.columns) != FEEDBACK_COLUMNS:
        raise ValueError(f"Feedback ledger schema mismatch in {source}")
    return frame
