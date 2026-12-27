"""Offline readers and comparison helpers used by the local Streamlit dashboard."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.experimental_scorer import EXPERIMENTAL_COLUMNS
from src.explainability import EXPLANATION_COLUMNS
from src.match_auditor import OUTPUT_COLUMNS as MATCH_COLUMNS
from src.miss_miner import OUTPUT_COLUMNS as MISS_COLUMNS
from src.recommender import OUTPUT_COLUMNS as RECOMMENDATION_COLUMNS
from src.reviewer_feedback import load_feedback

logger = logging.getLogger(__name__)
DISAGREEMENT_THRESHOLD = 15


def _read_csv(path: Path, expected_columns: list[str] | None = None) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Dashboard input is missing: {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if expected_columns is not None and list(frame.columns) != expected_columns:
        raise ValueError(
            f"{path.name} schema mismatch: expected {expected_columns}; found {list(frame.columns)}"
        )
    return frame


def _with_row_keys(dataset: str, scores: pd.DataFrame, explanations: pd.DataFrame) -> pd.DataFrame:
    if len(scores) != len(explanations):
        raise ValueError(f"Score and explanation row counts do not match for {dataset}")
    if scores["url"].tolist() != explanations["url"].tolist():
        raise ValueError(f"Score and explanation URL order do not match for {dataset}")
    if scores["score"].tolist() != explanations["final_score"].tolist():
        raise ValueError(f"Score and explanation score values do not match for {dataset}")
    result = scores.copy()
    result.insert(0, "row_index", [str(index) for index in range(1, len(result) + 1)])
    result.insert(0, "dataset", dataset)
    return result.merge(
        explanations[
            ["dataset", "row_index", "classification", "positive_signals", "negative_signals",
             "signal_contributions", "domain", "path", "evidence_source", "confidence_level",
             "confidence_reasons", "explanation"]
        ],
        on=["dataset", "row_index"],
        how="left",
        validate="one_to_one",
    )


def build_score_comparison(
    baseline: pd.DataFrame,
    experimental: pd.DataFrame,
    disagreement_threshold: int = DISAGREEMENT_THRESHOLD,
) -> pd.DataFrame:
    """Join score systems by dataset and original row, retaining why they differ."""
    if disagreement_threshold < 0:
        raise ValueError("disagreement_threshold must be non-negative")
    required_baseline = {"dataset", "row_index", "url", "score", "classification", "reason"}
    absent_baseline = required_baseline - set(baseline.columns)
    if absent_baseline:
        raise ValueError(f"Baseline dashboard data is missing columns: {sorted(absent_baseline)}")
    required_exp = set(EXPERIMENTAL_COLUMNS)
    absent_exp = required_exp - set(experimental.columns)
    if absent_exp:
        raise ValueError(f"Experimental dashboard data is missing columns: {sorted(absent_exp)}")
    baseline_view = baseline[
        ["dataset", "row_index", "url", "score", "classification", "reason",
         "confidence_level", "positive_signals", "negative_signals", "signal_contributions"]
    ].rename(columns={
        "score": "baseline_score_joined",
        "classification": "baseline_classification",
        "reason": "baseline_reason",
    })
    merged = experimental.merge(
        baseline_view,
        on=["dataset", "row_index", "url"],
        how="inner",
        validate="one_to_one",
        suffixes=("_experimental", "_baseline"),
    )
    if len(merged) != len(experimental) or len(merged) != len(baseline):
        raise ValueError("Experimental and baseline rows do not align exactly")
    if not pd.to_numeric(merged["baseline_score"], errors="raise").eq(
        pd.to_numeric(merged["baseline_score_joined"], errors="raise")
    ).all():
        raise ValueError("Experimental sidecar baseline_score differs from saved baseline output")
    merged["experimental_score"] = pd.to_numeric(merged["experimental_score"], errors="raise").astype(int)
    merged["baseline_score"] = pd.to_numeric(merged["baseline_score_joined"], errors="raise").astype(int)
    merged["score_delta"] = merged["experimental_score"] - merged["baseline_score"]
    merged["absolute_score_delta"] = merged["score_delta"].abs()
    merged["classification_disagreement"] = (
        merged["experimental_classification"] != merged["baseline_classification"]
    )
    merged["is_disagreement"] = (
        merged["classification_disagreement"]
        | merged["absolute_score_delta"].ge(disagreement_threshold)
    )
    merged["disagreement_reason"] = merged.apply(
        lambda row: _disagreement_reason(row, disagreement_threshold), axis=1
    )
    return merged


def _disagreement_reason(row: pd.Series, threshold: int) -> str:
    parts = []
    if bool(row["classification_disagreement"]):
        parts.append(
            f"classification changed from {row['baseline_classification']} to "
            f"{row['experimental_classification']}"
        )
    delta = int(row["score_delta"])
    if abs(delta) >= threshold:
        parts.append(f"experimental score differs by {delta:+d} points")
    if not parts:
        return "No material difference at the selected threshold."
    return "; ".join(parts) + f". Experimental evidence: {row['reason']}"


def load_dashboard_data(output_dir: str | Path = "outputs") -> dict[str, Any]:
    """Load and align existing artifacts; never crawls or calls a network service."""
    root = Path(output_dir)
    match_scores = _read_csv(root / "scored_matches.csv", MATCH_COLUMNS)
    miss_scores = _read_csv(root / "scored_misses.csv", MISS_COLUMNS)
    recommendations = _read_csv(root / "recommendations.csv", RECOMMENDATION_COLUMNS)
    match_explanations = _read_csv(root / "match_explanations.csv", EXPLANATION_COLUMNS)
    miss_explanations = _read_csv(root / "miss_explanations.csv", EXPLANATION_COLUMNS)
    match_rows = _with_row_keys("matches", match_scores, match_explanations)
    miss_rows = _with_row_keys("misses", miss_scores, miss_explanations)
    baseline = pd.concat([match_rows, miss_rows], ignore_index=True)
    experiment_path = root / "experimental_scores.csv"
    experimental = (
        _read_csv(experiment_path, EXPERIMENTAL_COLUMNS)
        if experiment_path.is_file()
        else pd.DataFrame(columns=EXPERIMENTAL_COLUMNS)
    )
    comparison = (
        build_score_comparison(baseline, experimental)
        if not experimental.empty
        else pd.DataFrame()
    )
    crawl_path = root / "crawl_audit.csv"
    crawl_audit = _read_csv(crawl_path) if crawl_path.is_file() else pd.DataFrame()
    feedback = load_feedback(root / "reviewer_feedback.csv")
    logger.info("Loaded offline dashboard artifacts from %s", root)
    return {
        "matches": match_rows,
        "misses": miss_rows,
        "baseline": baseline,
        "recommendations": recommendations,
        "experimental": experimental,
        "comparison": comparison,
        "crawl_audit": crawl_audit,
        "feedback": feedback,
    }


def decode_json_field(value: str) -> Any:
    """Parse a sidecar JSON cell, returning an empty mapping for blank cells."""
    if not value:
        return {}
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError("An explanation sidecar contains malformed JSON evidence") from error
