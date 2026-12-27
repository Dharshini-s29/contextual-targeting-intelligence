"""Audit match-log URLs against URL relevance and the target-list matching rule."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.crawler import (
    PilotSelectionSettings, SelectiveCrawler, decide_crawl,
)
from src.explainability import build_explanation_record, write_explanation_sidecar
from src.pilot_selection import select_shared_pilot_for_dataset
from src.relevance_scorer import assign_score_band, score_url

logger = logging.getLogger(__name__)
OUTPUT_COLUMNS = ["url", "score", "scored_from", "reason", "matched_target"]


@dataclass(frozen=True)
class AuditSettings:
    """Controls optional live crawling and investigation-summary size."""

    max_crawls: int | None = 100
    max_per_domain: int | None = 10
    max_per_domain_section: int | None = 5
    top_targets_to_report: int = 20

    def __post_init__(self) -> None:
        if self.max_crawls is not None and self.max_crawls < 0:
            raise ValueError("max_crawls must be zero or greater")
        if self.max_per_domain is not None and self.max_per_domain < 0:
            raise ValueError("max_per_domain must be zero or greater")
        if self.max_per_domain_section is not None and self.max_per_domain_section < 0:
            raise ValueError("max_per_domain_section must be zero or greater")
        if self.top_targets_to_report < 1:
            raise ValueError("top_targets_to_report must be at least 1")


class TargetMatcher:
    """Match exact target URLs or slash-delimited descendants, longest first."""

    def __init__(self, targets: list[str]) -> None:
        self.targets = sorted(
            {target for target in targets if target},
            key=lambda target: (-len(target), target),
        )

    def find(self, url: str) -> str:
        """Return the most specific matching target, or an empty string."""
        for target in self.targets:
            boundary_prefix = target.rstrip("/") + "/"
            if url == target or url.startswith(boundary_prefix):
                return target
        return ""


def match_target(url: str, targets: list[str]) -> str:
    """Apply the assignment's exact-or-slash-prefix rule and choose longest."""
    return TargetMatcher(targets).find(url)


def _read_inputs(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read source files as strings so original URL text is preserved."""
    directory = Path(data_dir)
    match_path = directory / "match_log.csv"
    target_path = directory / "target_list.csv"
    if not match_path.is_file():
        raise FileNotFoundError(f"Match log was not found: {match_path}")
    if not target_path.is_file():
        raise FileNotFoundError(f"Target list was not found: {target_path}")
    matches = pd.read_csv(match_path, dtype=str, keep_default_na=False)
    targets = pd.read_csv(target_path, dtype=str, keep_default_na=False)
    if "url" not in matches.columns:
        raise ValueError("match_log.csv must contain a 'url' column")
    if "sampled_count" not in matches.columns:
        raise ValueError("match_log.csv must contain a 'sampled_count' column")
    if "target" not in targets.columns:
        raise ValueError("target_list.csv must contain a 'target' column")
    return matches, targets


def _summary(
    rows: pd.DataFrame,
    sampled_counts: list[int],
    decisions: list[dict[str, object]],
    settings: AuditSettings,
    crawler: SelectiveCrawler | None,
    invalid_sampled_count_rows: int,
    unmatched_url_count: int,
) -> dict[str, object]:
    """Summarize scores, traffic, eligibility, pilot selection, and outcomes."""
    band_counts = rows["score"].map(lambda score: assign_score_band(int(score))).value_counts().to_dict()
    traffic_by_band: dict[str, int] = {band: 0 for band in ("Relevant", "Needs review", "Not relevant")}
    for score, sampled_count in zip(rows["score"].tolist(), sampled_counts):
        traffic_by_band[assign_score_band(int(score))] += sampled_count

    target_frame = rows.assign(sampled_count=sampled_counts)
    target_frame = target_frame[target_frame["matched_target"] != ""]
    if target_frame.empty:
        target_summary = pd.DataFrame(
            columns=["matched_target", "matched_url_count", "irrelevant_url_count", "irrelevant_sampled_count"]
        )
    else:
        target_summary = target_frame.groupby("matched_target", as_index=False).agg(
            matched_url_count=("url", "size"),
            irrelevant_url_count=("score", lambda values: int((values < 40).sum())),
            irrelevant_sampled_count=(
                "sampled_count",
                lambda values: int(values[target_frame.loc[values.index, "score"] < 40].sum()),
            ),
        ).sort_values(
            ["irrelevant_sampled_count", "irrelevant_url_count", "matched_url_count"],
            ascending=False,
        )
    investigation_targets = target_summary[target_summary["irrelevant_url_count"] > 0]
    eligible = sum(bool(decision.get("eligible_for_pilot", False)) for decision in decisions)
    selected = sum(bool(decision.get("selected_for_pilot", False)) for decision in decisions)
    attempted = len(crawler.stats.selected_urls) if crawler else 0
    successful = len(crawler.stats.successful_urls) if crawler else 0
    failed = len(crawler.stats.failed_urls) if crawler else 0
    blocked = len(crawler.stats.blocked_urls) if crawler else 0
    return {
        "total_urls": int(len(rows)),
        "score_band_counts": {str(key): int(value) for key, value in band_counts.items()},
        "sampled_count_total": int(sum(sampled_counts)),
        "sampled_count_by_score_band": traffic_by_band,
        "unmatched_url_count": int(unmatched_url_count),
        "invalid_sampled_count_rows": int(invalid_sampled_count_rows),
        "urls_eligible_for_crawling": int(eligible),
        "urls_selected_for_pilot": int(selected),
        "urls_attempted_live_crawl": int(attempted),
        "urls_successfully_crawled": int(successful),
        "urls_failed": int(max(0, failed - blocked)),
        "urls_blocked": int(blocked),
        "urls_skipped_by_decision": int(len(rows) - eligible),
        "eligible_urls_not_selected_by_budget_or_quotas": int(max(0, eligible - selected)),
        "selected_urls_not_attempted": int(max(0, selected - attempted)),
        "urls_selected_for_crawling": int(selected),
        "urls_with_irrelevant_matches": int(len(investigation_targets)),
        "targets_for_further_investigation": investigation_targets.head(settings.top_targets_to_report).to_dict("records"),
        "pilot_limits": {
            "maximum_urls": settings.max_crawls,
            "maximum_per_domain": settings.max_per_domain,
            "maximum_per_domain_section": settings.max_per_domain_section,
        },
        "crawl_stats": crawler.stats.as_dict() if crawler else None,
    }


def audit_match_log(
    data_dir: str | Path = "data",
    output_path: str | Path = "outputs/scored_matches.csv",
    crawler: SelectiveCrawler | None = None,
    settings: AuditSettings | None = None,
) -> dict[str, object]:
    """Score matches and select a quota-limited pilot independently of eligibility."""
    config = settings or AuditSettings()
    matches, target_frame = _read_inputs(data_dir)
    matcher = TargetMatcher(target_frame["target"].tolist())
    urls = matches["url"].astype(str).tolist()
    sampled_counts: list[int] = []
    invalid_sampled_count_rows = 0
    unmatched_url_count = 0
    matched_targets: list[str] = []
    url_results: list[dict[str, object] | None] = []
    decisions: list[dict[str, object]] = []

    for row in matches.itertuples(index=False):
        url = str(row.url)
        numeric_sample_count = pd.to_numeric(getattr(row, "sampled_count"), errors="coerce")
        if pd.isna(numeric_sample_count):
            sampled_counts.append(0)
            invalid_sampled_count_rows += 1
        else:
            sampled_counts.append(max(0, int(numeric_sample_count)))
        matched_target = matcher.find(url)
        matched_targets.append(matched_target)
        if not matched_target:
            unmatched_url_count += 1
        if not url:
            url_results.append(None)
            decisions.append({
                "should_crawl": False, "eligible_for_pilot": False,
                "priority": "none", "reason": "Skipped: URL field is empty.",
            })
            continue
        result = score_url(url)
        url_results.append(result)
        decisions.append(decide_crawl(url, result))

    shared_selection = select_shared_pilot_for_dataset(
        data_dir,
        "matches",
        urls,
        sampled_counts,
        decisions,
        PilotSelectionSettings(
            maximum_urls=config.max_crawls,
            maximum_per_domain=config.max_per_domain,
            maximum_per_domain_section=config.max_per_domain_section,
        ),
    )
    selected_indices = shared_selection.selected_indices.get("matches", set())
    for index, decision in enumerate(decisions):
        decision["selected_for_pilot"] = index in selected_indices

    output_records: list[dict[str, object]] = []
    explanation_records: list[dict[str, object]] = []
    attempted_live = 0
    not_attempted_due_to_limit = 0
    for index, url in enumerate(urls):
        url_result = url_results[index]
        decision = decisions[index]
        matched_target = matched_targets[index]
        if url_result is None:
            result: dict[str, object] = {
                "relevance_score": 0, "scored_from": "url",
                "reason": "URL field is empty; row retained without scoring.",
            }
        elif not decision["eligible_for_pilot"]:
            result = {
                "relevance_score": url_result["relevance_score"], "scored_from": "url",
                "reason": f"{url_result['reason']} {decision['reason']}",
            }
        elif index not in selected_indices:
            result = {
                "relevance_score": url_result["relevance_score"], "scored_from": "url",
                "reason": (
                    f"{url_result['reason']} Eligible at {decision['priority']} priority, "
                    "but not selected for the pilot because of its total or diversity quota; "
                    "URL-only score retained."
                ),
            }
        elif crawler is None:
            result = {
                "relevance_score": url_result["relevance_score"], "scored_from": "url",
                "reason": (
                    f"{url_result['reason']} Selected for the pilot at {decision['priority']} priority, "
                    "but no live crawl was requested; URL-only score retained."
                ),
            }
        else:
            try:
                result = crawler.crawl(url, selected_for_pilot=True)
                attempted_live += 1
            except Exception as error:
                logger.exception("Unexpected crawl error for %s", url)
                attempted_live += 1
                result = {
                    "final_score": url_result["relevance_score"],
                    "scored_from": "crawl_failed",
                    "reason": f"Crawling failed ({type(error).__name__}); retained the URL-only score.",
                }

        score = int(result.get("final_score", result.get("relevance_score", 0)))
        if not 0 <= score <= 100:
            raise ValueError(f"Scorer returned an out-of-range score for {url!r}: {score}")
        scored_from = str(result.get("scored_from", "url"))
        if scored_from not in {"url", "crawl", "crawl_failed"}:
            raise ValueError(f"Unsupported scored_from value: {scored_from}")
        output_records.append({
            "url": url, "score": score, "scored_from": scored_from,
            "reason": str(result.get("reason", "No reason was returned by the scorer.")),
            "matched_target": matched_target,
        })
        explanation_records.append(build_explanation_record(
            dataset="matches",
            row_index=index + 1,
            url=url,
            url_result=url_result,
            final_result=result,
        ))
        if decision["eligible_for_pilot"] and index in selected_indices:
            not_attempted_due_to_limit += int(crawler is None)

    output = pd.DataFrame(output_records, columns=OUTPUT_COLUMNS)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False, encoding="utf-8")
    explanation_path = write_explanation_sidecar(
        explanation_records, destination.with_name("match_explanations.csv")
    )
    summary = _summary(
        output, sampled_counts, decisions, config, crawler,
        invalid_sampled_count_rows, unmatched_url_count,
    )
    summary["urls_attempted_live_crawl"] = int(attempted_live)
    summary["selected_urls_not_attempted"] = int(max(0, len(selected_indices) - attempted_live))
    summary["shared_pilot_selected_total"] = shared_selection.total_selected
    summary["shared_pilot_selected_by_dataset"] = shared_selection.selected_counts
    summary["shared_pilot_maximum_urls"] = min(100, config.max_crawls) if config.max_crawls is not None else 100
    summary["explanation_sidecar"] = str(explanation_path)
    logger.info("Saved %d scored rows to %s", len(output), destination)
    return {"output_path": str(destination), "summary": summary, "rows": output}


def main() -> None:
    """Command-line entry point; live crawling must be explicitly enabled."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", default="outputs/scored_matches.csv")
    parser.add_argument(
        "--crawl-selected", action="store_true",
        help="make live requests for selected URLs (robots rules still apply)",
    )
    parser.add_argument("--max-crawls", type=int, default=100)
    parser.add_argument("--max-per-domain", type=int, default=10)
    parser.add_argument("--max-per-domain-section", type=int, default=5)
    args = parser.parse_args()
    crawler = None
    if args.crawl_selected:
        crawler = SelectiveCrawler()
    result = audit_match_log(
        args.data_dir,
        args.output,
        crawler=crawler,
        settings=AuditSettings(
            max_crawls=args.max_crawls,
            max_per_domain=args.max_per_domain,
            max_per_domain_section=args.max_per_domain_section,
        ),
    )
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

