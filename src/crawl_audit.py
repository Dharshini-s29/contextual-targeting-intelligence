"""Write per-URL crawl eligibility, pilot selection, and available outcomes.

This module never performs HTTP requests and never reconstructs missing historical
crawl outcomes. Actual success/failure fields come only from saved score outputs.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

from src.crawler import (
    PilotSelectionSettings,
    classify_geography,
    decide_crawl,
    score_url,
)
from src.pilot_selection import select_combined_pilot_indices

logger = logging.getLogger(__name__)
CRAWL_AUDIT_COLUMNS = [
    "dataset", "url", "geography_category", "crawl_eligible", "priority",
    "crawl_decision", "decision_reason", "selected_for_pilot", "actually_attempted",
    "crawl_status", "http_status_code", "failure_reason", "cache_status",
    "scored_from", "record_basis",
]
_ALLOWED_SOURCES = {"url", "crawl", "crawl_failed"}


def _failure_details(reason: str) -> tuple[str, str]:
    """Return an available failure reason and status code parsed from saved text."""
    match = re.search(r"Crawling failed \(([^)]+)\)", reason)
    if not match:
        return "", ""
    failure_reason = match.group(1)
    status_match = re.search(r"http(?:_error)?_(\d{3})", failure_reason)
    return failure_reason, status_match.group(1) if status_match else ""


def _saved_outcome(scored_from: str, reason: str) -> tuple[bool, str, str, str, str]:
    """Describe only success/failure details represented in a saved score row."""
    if scored_from == "crawl":
        return True, "crawled_successfully", "", "", "not_recorded"
    if scored_from == "crawl_failed":
        failure_reason, http_status = _failure_details(reason)
        blocked = failure_reason in {
            "robots_disallowed", "blocked_page", "paywall_detected",
            "paywall_or_payment_required", "access_denied",
        }
        status = "crawling_blocked" if blocked else "crawling_failed"
        return True, status, http_status, failure_reason, "not_recorded"
    return False, "", "", "", "not_checked"


def build_crawl_audit(
    data_dir: str | Path = "data",
    output_dir: str | Path = "outputs",
    pilot_settings: PilotSelectionSettings | None = None,
) -> pd.DataFrame:
    """Build an audit for all matched/missed URLs without issuing requests."""
    data_root = Path(data_dir)
    output_root = Path(output_dir)
    source_rows: list[tuple[str, str, int, str, str]] = []
    for dataset, source_name, scored_name in (
        ("matches", "match_log.csv", "scored_matches.csv"),
        ("misses", "miss_log.csv", "scored_misses.csv"),
    ):
        source_path = data_root / source_name
        scored_path = output_root / scored_name
        if not source_path.is_file() or not scored_path.is_file():
            missing = source_path if not source_path.is_file() else scored_path
            raise FileNotFoundError(f"Crawl audit input is missing: {missing}")
        original = pd.read_csv(source_path, dtype=str, keep_default_na=False)
        scored = pd.read_csv(scored_path, dtype=str, keep_default_na=False)
        if "url" not in original.columns or not {"url", "scored_from", "reason"}.issubset(scored.columns):
            raise ValueError(f"Crawl audit input columns are invalid for {dataset}")
        if original["url"].tolist() != scored["url"].tolist():
            raise ValueError(f"{scored_name} URLs do not align with {source_name}")
        counts = pd.to_numeric(original.get("sampled_count", pd.Series([0] * len(original))), errors="coerce").fillna(0)
        for index, row in enumerate(scored.itertuples(index=False)):
            source = str(row.scored_from)
            if source not in _ALLOWED_SOURCES:
                raise ValueError(f"Unsupported scored_from value for {row.url!r}: {source!r}")
            source_rows.append((dataset, str(row.url), max(0, int(counts.iloc[index])), source, str(row.reason)))

    decisions: list[dict[str, object]] = []
    for _, url, _, _, _ in source_rows:
        result = score_url(url) if url else {
            "relevance_score": 0, "positive_topics": [], "negative_topics": [],
            "geography_status": "Uncertain",
        }
        decisions.append(decide_crawl(url, result) if url else {
            "should_crawl": False, "eligible_for_pilot": False, "priority": "none",
            "reason": "Skipped: URL field is empty.", "geography_category": "unknown",
        })
    combined_selection = select_combined_pilot_indices(
        {"matches_and_misses": (
            [row[1] for row in source_rows],
            [row[2] for row in source_rows],
            decisions,
        )},
        pilot_settings or PilotSelectionSettings(),
    )
    pilot = combined_selection.selected_indices["matches_and_misses"]

    records: list[dict[str, str]] = []
    for index, (dataset, url, _, scored_from, saved_reason) in enumerate(source_rows):
        decision = decisions[index]
        eligible = bool(decision.get("eligible_for_pilot", False))
        selected = index in pilot or scored_from in {"crawl", "crawl_failed"}
        attempted, saved_status, http_status, failure_reason, cache_status = _saved_outcome(
            scored_from, saved_reason
        )
        if attempted:
            crawl_status = saved_status
            reason_suffix = "Outcome is represented by the saved scored output."
            record_basis = "saved_scored_output"
        elif selected:
            crawl_status = "selected_but_not_attempted"
            reason_suffix = "Selected for pilot; no live request was made in the current offline run."
            record_basis = "current_offline_decision"
        else:
            crawl_status = "skipped"
            if eligible:
                reason_suffix = "Eligible, but not selected for pilot because of total or diversity quotas."
            else:
                reason_suffix = "Not eligible for pilot crawling under the current URL/geography rules."
            record_basis = "current_offline_decision"
        records.append({
            "dataset": dataset,
            "url": url,
            "geography_category": str(decision.get("geography_category", "unknown")),
            "crawl_eligible": str(eligible).lower(),
            "priority": str(decision.get("priority", "none")),
            "crawl_decision": "eligible" if eligible else "skipped",
            "decision_reason": f"{decision.get('reason', '')} {reason_suffix}".strip(),
            "selected_for_pilot": str(selected).lower(),
            "actually_attempted": str(attempted).lower(),
            "crawl_status": crawl_status,
            "http_status_code": http_status,
            "failure_reason": failure_reason,
            "cache_status": cache_status,
            "scored_from": scored_from,
            "record_basis": record_basis,
        })
    return pd.DataFrame(records, columns=CRAWL_AUDIT_COLUMNS)


def write_crawl_audit(
    data_dir: str | Path = "data",
    output_dir: str | Path = "outputs",
    pilot_settings: PilotSelectionSettings | None = None,
) -> dict[str, object]:
    """Save the audit and report eligibility, pilot, attempt, and outcome counts."""
    destination = Path(output_dir) / "crawl_audit.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    audit = build_crawl_audit(data_dir, output_dir, pilot_settings)
    audit.to_csv(destination, index=False, encoding="utf-8")
    statuses = audit["crawl_status"]
    return {
        "path": str(destination),
        "rows": int(len(audit)),
        "dataset_counts": {str(key): int(value) for key, value in audit["dataset"].value_counts().to_dict().items()},
        "eligible_urls": int(audit["crawl_eligible"].eq("true").sum()),
        "selected_for_pilot": int(audit["selected_for_pilot"].eq("true").sum()),
        "actually_attempted": int(audit["actually_attempted"].eq("true").sum()),
        "successfully_crawled": int(statuses.eq("crawled_successfully").sum()),
        "failed": int(statuses.eq("crawling_failed").sum()),
        "blocked": int(statuses.eq("crawling_blocked").sum()),
        "skipped": int(statuses.eq("skipped").sum()),
        "selected_but_not_attempted": int(statuses.eq("selected_but_not_attempted").sum()),
        "eligible_not_selected_by_budget_or_quotas": int(
            (audit["crawl_eligible"].eq("true") & audit["selected_for_pilot"].eq("false")).sum()
        ),
        "status_counts": {str(key): int(value) for key, value in statuses.value_counts().to_dict().items()},
        "historical_per_url_outcomes_included": int(audit["record_basis"].eq("saved_scored_output").sum()),
        "http_status_recorded": int((audit["http_status_code"] != "").sum()),
        "cache_status_recorded": int((audit["cache_status"] == "not_recorded").sum()),
    }
