"""Tests for append-only reviewer history, isolated from scoring outputs."""

import hashlib

import pandas as pd
import pytest

from src.reviewer_feedback import FEEDBACK_COLUMNS, append_feedback, load_feedback


def _append(path, decision="approve", correction=""):
    return append_feedback(
        path,
        reviewer="Reviewer A",
        dataset="matches",
        row_index=3,
        url="example.com/home-buying",
        baseline_score=58,
        experimental_score=72,
        suggested_classification="Needs review",
        decision=decision,
        corrected_classification=correction,
        comment="Checked campaign fit.",
    )


def test_feedback_is_persisted_with_timestamp_and_history_is_append_only(tmp_path):
    ledger = tmp_path / "outputs" / "reviewer_feedback.csv"
    first = _append(ledger)
    second = _append(ledger, decision="reject", correction="Not relevant")
    history = load_feedback(ledger)

    assert list(history.columns) == FEEDBACK_COLUMNS
    assert len(history) == 2
    assert history["feedback_id"].nunique() == 2
    assert history["timestamp_utc"].str.endswith("+00:00").all()
    assert history["decision"].tolist() == ["approve", "reject"]
    assert history.iloc[1]["corrected_classification"] == "Not relevant"
    assert first["feedback_id"] != second["feedback_id"]


def test_feedback_does_not_modify_scored_output_files(tmp_path):
    score_file = tmp_path / "scored_matches.csv"
    pd.DataFrame({"url": ["example.com/home-buying"], "score": [58]}).to_csv(score_file, index=False)
    before = hashlib.sha256(score_file.read_bytes()).hexdigest()

    _append(tmp_path / "reviewer_feedback.csv")

    after = hashlib.sha256(score_file.read_bytes()).hexdigest()
    assert after == before


@pytest.mark.parametrize(
    "overrides",
    [
        {"reviewer": "  "},
        {"decision": "maybe"},
        {"corrected_classification": "Unknown"},
        {"baseline_score": 101},
        {"dataset": "other"},
    ],
)
def test_invalid_feedback_is_rejected_without_creating_history(tmp_path, overrides):
    ledger = tmp_path / "reviewer_feedback.csv"
    arguments = {
        "reviewer": "Reviewer A", "dataset": "matches", "row_index": 1,
        "url": "example.com/home-buying", "baseline_score": 58,
        "experimental_score": 72, "suggested_classification": "Needs review",
        "decision": "approve", "corrected_classification": "", "comment": "",
    }
    arguments.update(overrides)
    with pytest.raises(ValueError):
        append_feedback(ledger, **arguments)
    assert not ledger.exists()
