"""Generate or validate the required assignment output files."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.crawl_audit import CRAWL_AUDIT_COLUMNS, write_crawl_audit
from src.explainability import CONFIDENCE_LEVELS, EXPLANATION_COLUMNS
from src.match_auditor import OUTPUT_COLUMNS as MATCH_COLUMNS
from src.match_auditor import TargetMatcher, audit_match_log
from src.miss_miner import OUTPUT_COLUMNS as MISS_COLUMNS
from src.miss_miner import MissMiningSettings, mine_miss_log
from src.recommender import OUTPUT_COLUMNS as RECOMMENDATION_COLUMNS
from src.recommender import recommend_targets

logger = logging.getLogger(__name__)
ALLOWED_SOURCES = {"url", "crawl", "crawl_failed"}
OUTPUT_NAMES = {
    "matches": "scored_matches.csv",
    "misses": "scored_misses.csv",
    "recommendations": "recommendations.csv",
}


def _read_csv(path: Path) -> pd.DataFrame:
    """Read CSV values as text to preserve original URL formatting."""
    if not path.is_file():
        raise FileNotFoundError(f"Required output or input file is missing: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _require_columns(frame: pd.DataFrame, expected: list[str], name: str) -> None:
    """Require exact output column names and order."""
    actual = list(frame.columns)
    if actual != expected:
        raise ValueError(f"{name} columns must be {expected}; found {actual}")


def _integer_column(frame: pd.DataFrame, column: str, name: str, low: int, high: int | None = None) -> list[int]:
    """Parse a column that must contain canonical integer text."""
    values: list[int] = []
    for row_number, value in enumerate(frame[column].tolist(), start=2):
        try:
            parsed = int(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name} row {row_number} has a non-integer {column}: {value!r}") from error
        if str(parsed) != value:
            raise ValueError(f"{name} row {row_number} has a non-canonical integer {column}: {value!r}")
        if parsed < low or (high is not None and parsed > high):
            raise ValueError(f"{name} row {row_number} has out-of-range {column}: {parsed}")
        values.append(parsed)
    return values


def _validate_score_file(
    frame: pd.DataFrame,
    expected_columns: list[str],
    name: str,
    source_urls: list[str],
    source_name: str,
) -> dict[str, Any]:
    """Check schema, score range, source marker, URL preservation, and reasons."""
    _require_columns(frame, expected_columns, name)
    if frame["url"].tolist() != source_urls:
        raise ValueError(f"{name} URLs or row order differ from {source_name}; original URLs must be preserved")
    if any(not value.strip() for value in frame["url"].tolist()):
        raise ValueError(f"{name} contains an empty URL")
    if any(not value.strip() for value in frame["reason"].tolist()):
        raise ValueError(f"{name} contains a missing reason")
    scores = _integer_column(frame, "score", name, 0, 100)
    sources = frame["scored_from"].tolist()
    unsupported = sorted(set(sources) - ALLOWED_SOURCES)
    if unsupported or any(not value for value in sources):
        raise ValueError(f"{name} has unsupported scored_from values: {unsupported}")
    return {
        "rows": len(frame),
        "score_min": min(scores, default=None),
        "score_max": max(scores, default=None),
        "scored_from_counts": {source: sources.count(source) for source in sorted(ALLOWED_SOURCES)},
    }


def validate_outputs(data_dir: str | Path = "data", output_dir: str | Path = "outputs") -> dict[str, Any]:
    """Validate final score and recommendation files against original CSV inputs."""
    source_root = Path(data_dir)
    destination = Path(output_dir)
    matches_source = _read_csv(source_root / "match_log.csv")
    misses_source = _read_csv(source_root / "miss_log.csv")
    targets_source = _read_csv(source_root / "target_list.csv")
    for path, frame, needed in (
        ("match_log.csv", matches_source, {"url", "sampled_count"}),
        ("miss_log.csv", misses_source, {"url", "sampled_count"}),
        ("target_list.csv", targets_source, {"target"}),
    ):
        absent = needed - set(frame.columns)
        if absent:
            raise ValueError(f"{path} is missing input columns: {', '.join(sorted(absent))}")

    scored_matches = _read_csv(destination / OUTPUT_NAMES["matches"])
    scored_misses = _read_csv(destination / OUTPUT_NAMES["misses"])
    recommendations = _read_csv(destination / OUTPUT_NAMES["recommendations"])
    crawl_audit = _read_csv(destination / "crawl_audit.csv")
    match_summary = _validate_score_file(
        scored_matches, MATCH_COLUMNS, OUTPUT_NAMES["matches"],
        matches_source["url"].tolist(), "match_log.csv",
    )
    miss_summary = _validate_score_file(
        scored_misses, MISS_COLUMNS, OUTPUT_NAMES["misses"],
        misses_source["url"].tolist(), "miss_log.csv",
    )
    _require_columns(crawl_audit, CRAWL_AUDIT_COLUMNS, "crawl_audit.csv")
    expected_audit_rows = len(matches_source) + len(misses_source)
    if len(crawl_audit) != expected_audit_rows:
        raise ValueError(f"crawl_audit.csv must contain {expected_audit_rows} rows; found {len(crawl_audit)}")
    for dataset, source_frame, scored_frame in (
        ("matches", matches_source, scored_matches),
        ("misses", misses_source, scored_misses),
    ):
        audit_rows = crawl_audit[crawl_audit["dataset"] == dataset]
        if audit_rows["url"].tolist() != source_frame["url"].tolist():
            raise ValueError(f"crawl_audit.csv URL rows do not align with {dataset}")
        if audit_rows["scored_from"].tolist() != scored_frame["scored_from"].tolist():
            raise ValueError(f"crawl_audit.csv scored_from values do not align with {dataset}")
    explanation_summaries: dict[str, dict[str, Any]] = {}
    for dataset, sidecar_name, scored_frame in (
        ("matches", "match_explanations.csv", scored_matches),
        ("misses", "miss_explanations.csv", scored_misses),
    ):
        explanations = _read_csv(destination / sidecar_name)
        _require_columns(explanations, EXPLANATION_COLUMNS, sidecar_name)
        if len(explanations) != len(scored_frame):
            raise ValueError(f"{sidecar_name} must have one row for every {dataset} score")
        if explanations["dataset"].tolist() != [dataset] * len(scored_frame):
            raise ValueError(f"{sidecar_name} has an incorrect dataset marker")
        expected_indices = [str(index) for index in range(1, len(scored_frame) + 1)]
        if explanations["row_index"].tolist() != expected_indices:
            raise ValueError(f"{sidecar_name} row indices do not align with the scored output")
        if explanations["url"].tolist() != scored_frame["url"].tolist():
            raise ValueError(f"{sidecar_name} URLs do not align with the scored output")
        if explanations["final_score"].tolist() != scored_frame["score"].tolist():
            raise ValueError(f"{sidecar_name} final scores do not align with the scored output")
        if explanations["evidence_source"].tolist() != scored_frame["scored_from"].tolist():
            raise ValueError(f"{sidecar_name} evidence sources do not align with the scored output")
        if not set(explanations["confidence_level"]).issubset(CONFIDENCE_LEVELS):
            raise ValueError(f"{sidecar_name} contains an unsupported confidence level")
        if any(not value.strip() for value in explanations["explanation"].tolist()):
            raise ValueError(f"{sidecar_name} contains an empty explanation")
        explanation_summaries[sidecar_name] = {
            "rows": len(explanations),
            "confidence_counts": {
                level: int(explanations["confidence_level"].eq(level).sum())
                for level in sorted(CONFIDENCE_LEVELS)
            },
        }
    allowed_decisions = {"eligible", "skipped"}
    allowed_geography = {"explicitly_us", "explicitly_non_us", "unknown", "mixed_or_conflicting"}
    allowed_priorities = {"high", "medium", "low", "none"}
    allowed_crawl_statuses = {
        "crawled_successfully", "crawling_failed", "crawling_blocked",
        "selected_but_not_attempted", "skipped",
    }
    if not set(crawl_audit["crawl_decision"]).issubset(allowed_decisions):
        raise ValueError("crawl_audit.csv contains an unsupported crawl decision")
    if not set(crawl_audit["geography_category"]).issubset(allowed_geography):
        raise ValueError("crawl_audit.csv contains an unsupported geography category")
    if not set(crawl_audit["priority"]).issubset(allowed_priorities):
        raise ValueError("crawl_audit.csv contains an unsupported crawl priority")
    if not set(crawl_audit["crawl_status"]).issubset(allowed_crawl_statuses):
        raise ValueError("crawl_audit.csv contains an unsupported crawl status")
    if any(not value.strip() for value in crawl_audit["decision_reason"].tolist()):
        raise ValueError("crawl_audit.csv contains a missing decision reason")
    if not set(crawl_audit["record_basis"]).issubset({
        "saved_scored_output", "current_offline_decision"
    }):
        raise ValueError("crawl_audit.csv contains an unsupported record basis")
    if crawl_audit.isna().any().any():
        raise ValueError("crawl_audit.csv contains missing values; optional fields must be empty strings")
    for row in crawl_audit.itertuples(index=False):
        if row.crawl_eligible not in {"true", "false"} or row.selected_for_pilot not in {"true", "false"} or row.actually_attempted not in {"true", "false"}:
            raise ValueError("crawl_audit.csv boolean fields must be true or false")
        if (row.crawl_decision == "eligible") != (row.crawl_eligible == "true"):
            raise ValueError("crawl decision must agree with crawl eligibility")
        if row.actually_attempted == "true" and row.selected_for_pilot != "true":
            raise ValueError("an attempted URL must have been selected for the pilot")
        if row.crawl_status in {"crawled_successfully", "crawling_failed", "crawling_blocked"} and row.actually_attempted != "true":
            raise ValueError("completed crawl statuses must be marked attempted")
        if row.crawl_status == "selected_but_not_attempted" and row.selected_for_pilot != "true":
            raise ValueError("selected-but-not-attempted status must be selected for the pilot")
        if row.scored_from == "url" and row.crawl_status not in {"selected_but_not_attempted", "skipped"}:
            raise ValueError("URL-only crawl audit rows must be skipped or selected-but-not-attempted")
        if row.scored_from == "crawl" and row.crawl_status != "crawled_successfully":
            raise ValueError("scored_from=crawl must have crawled_successfully status")
        if row.scored_from == "crawl_failed" and row.crawl_status not in {"crawling_failed", "crawling_blocked"}:
            raise ValueError("scored_from=crawl_failed must have a failed or blocked status")
        if row.crawl_status == "skipped" and row.selected_for_pilot != "false":
            raise ValueError("skipped URLs cannot be selected for the pilot")
    _require_columns(recommendations, RECOMMENDATION_COLUMNS, OUTPUT_NAMES["recommendations"])
    if recommendations.isna().any().any():
        raise ValueError("recommendations.csv contains missing values")
    for column in RECOMMENDATION_COLUMNS:
        if column != "reason" and any(not value.strip() for value in recommendations[column].tolist()):
            raise ValueError(f"recommendations.csv contains an empty {column}")
    recommendation_scores = _integer_column(recommendations, "score", OUTPUT_NAMES["recommendations"], 0, 100)
    recommendation_urls = _integer_column(recommendations, "url_count", OUTPUT_NAMES["recommendations"], 1)
    recommendation_samples = _integer_column(recommendations, "sampled_count", OUTPUT_NAMES["recommendations"], 0)
    del recommendation_urls, recommendation_samples

    targets = [value for value in targets_source["target"].tolist() if value]
    target_set = set(targets)
    matcher = TargetMatcher(targets)
    actual_matches = scored_matches["matched_target"].tolist()
    expected_matches = [matcher.find(url) for url in scored_matches["url"].tolist()]
    if actual_matches != expected_matches:
        raise ValueError("scored_matches.csv matched_target values do not follow exact/slash-boundary longest-match logic")
    matched_count = sum(bool(value) for value in expected_matches)

    if any(action not in {"add", "remove"} for action in recommendations["action"].tolist()):
        raise ValueError("recommendations.csv action must be add or remove")
    if any(level not in {"site", "section", "page"} for level in recommendations["level"].tolist()):
        raise ValueError("recommendations.csv level must be site, section, or page")
    if recommendations["target"].duplicated().any():
        duplicate_targets = recommendations.loc[recommendations["target"].duplicated(), "target"].tolist()
        raise ValueError(f"recommendations.csv has duplicate targets: {duplicate_targets[:5]}")
    removals = recommendations.loc[recommendations["action"] == "remove", "target"].tolist()
    if not set(removals).issubset(target_set):
        raise ValueError("Every removal recommendation must exist in target_list.csv")
    additions = recommendations.loc[recommendations["action"] == "add", "target"].tolist()
    already_covered = [target for target in additions if matcher.find(target)]
    if already_covered:
        raise ValueError(f"An addition is already covered by an existing target: {already_covered[:5]}")
    del recommendation_scores

    return {
        "valid": True,
        "mode": "validated_existing_outputs",
        "input_rows": {
            "match_log": len(matches_source), "miss_log": len(misses_source),
            "target_list": len(targets_source),
        },
        "outputs": {
            OUTPUT_NAMES["matches"]: match_summary,
            OUTPUT_NAMES["misses"]: miss_summary,
            "crawl_audit.csv": {
                "rows": len(crawl_audit),
                "status_counts": {str(key): int(value) for key, value in crawl_audit["crawl_status"].value_counts().to_dict().items()},
                "historical_per_url_outcomes_included": int(crawl_audit["record_basis"].eq("saved_scored_output").sum()),
            },
            **explanation_summaries,
            OUTPUT_NAMES["recommendations"]: {
                "rows": len(recommendations),
                "additions": int((recommendations["action"] == "add").sum()),
                "removals": int((recommendations["action"] == "remove").sum()),
                "score_min": min(_integer_column(recommendations, "score", OUTPUT_NAMES["recommendations"], 0, 100), default=None),
                "score_max": max(_integer_column(recommendations, "score", OUTPUT_NAMES["recommendations"], 0, 100), default=None),
            },
        },
        "matched_urls_with_target": matched_count,
        "unmatched_urls": len(scored_matches) - matched_count,
        "checks_passed": [
            "exact columns and order", "integer score ranges", "allowed scored_from values",
            "original URL values and order", "matched_target matching rule", "non-empty reasons",
            "recommendation action and level values", "removals exist in target_list.csv",
            "no duplicate recommendation targets", "additions are not already covered",
            "crawl audit schema and source-aligned rows", "geography, priority, eligibility, and pilot fields are valid",
            "crawl statuses match saved score provenance", "attempt and selection counts are distinct",
            "explanation sidecars align with scores, URLs, sources, and confidence labels",
        ],
    }


def generate_outputs(
    data_dir: str | Path = "data",
    output_dir: str | Path = "outputs",
    rebuild_offline: bool = False,
) -> dict[str, Any]:
    """Validate current artifacts, or deterministically rebuild them without crawling."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    if rebuild_offline:
        audit_match_log(data_dir=data_dir, output_path=destination / OUTPUT_NAMES["matches"])
        mine_miss_log(
            data_dir=data_dir,
            output_path=destination / OUTPUT_NAMES["misses"],
            crawler=None,
            settings=MissMiningSettings(),
        )
        recommend_targets(data_dir=data_dir, output_path=destination / OUTPUT_NAMES["recommendations"])
    crawl_audit_summary = write_crawl_audit(data_dir, destination)
    summary = validate_outputs(data_dir, destination)
    summary["crawl_audit_generation"] = crawl_audit_summary
    summary["mode"] = "rebuilt_offline_from_original_inputs" if rebuild_offline else "validated_existing_outputs"
    summary_path = destination / "final_execution_summary.json"
    summary["summary_file"] = str(summary_path)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info("Final output checks passed; summary saved to %s", summary_path)
    return summary


def main() -> None:
    """Validate existing outputs; pass --rebuild-offline for deterministic regeneration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument(
        "--rebuild-offline", action="store_true",
        help="recreate matches, misses, and recommendations from CSV inputs without web requests",
    )
    arguments = parser.parse_args()
    result = generate_outputs(arguments.data_dir, arguments.output_dir, arguments.rebuild_offline)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
