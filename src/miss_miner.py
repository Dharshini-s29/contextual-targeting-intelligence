"""Score miss-log URLs and summarize relevant inventory by domain and section."""

from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

import pandas as pd

from src.crawler import (
    PilotSelectionSettings, SelectiveCrawler, decide_crawl,
)
from src.explainability import build_explanation_record, write_explanation_sidecar
from src.pilot_selection import select_shared_pilot_for_dataset
from src.relevance_scorer import assign_score_band, score_url
from src.url_parser import preprocess_url

logger = logging.getLogger(__name__)
OUTPUT_COLUMNS = ["url", "score", "scored_from", "reason"]
_GENERIC_PATH_LABELS = {"article", "story", "post", "content", "page"}
_HASH_SEGMENT = re.compile(r"^(?:[0-9a-f]{8,}|[0-9a-f-]{36})$", re.IGNORECASE)


@dataclass(frozen=True)
class MissMiningSettings:
    """Settings for a miss-log run, including an optional live-crawl budget."""

    max_crawls: int | None = 100
    max_per_domain: int | None = 10
    max_per_domain_section: int | None = 5
    top_groups_to_report: int = 20

    def __post_init__(self) -> None:
        if self.max_crawls is not None and self.max_crawls < 0:
            raise ValueError("max_crawls must be zero or greater")
        if self.max_per_domain is not None and self.max_per_domain < 0:
            raise ValueError("max_per_domain must be zero or greater")
        if self.max_per_domain_section is not None and self.max_per_domain_section < 0:
            raise ValueError("max_per_domain_section must be zero or greater")
        if self.top_groups_to_report < 1:
            raise ValueError("top_groups_to_report must be at least 1")


def extract_domain_and_section(url: str) -> tuple[str, str]:
    """Use the shared parser for the host and choose the first descriptive path part."""
    parsed = preprocess_url(url)
    domain = parsed.get("domain") or "(unknown domain)"
    path = str(parsed.get("path") or "")
    for raw_segment in path.split("/"):
        segment = unquote(raw_segment).strip().casefold()
        if not segment or segment in _GENERIC_PATH_LABELS:
            continue
        if segment.isdigit() or _HASH_SEGMENT.fullmatch(segment):
            continue
        if re.fullmatch(r"20\d{2}", segment):
            continue
        return str(domain), segment
    return str(domain), "(root)"


def _read_miss_log(data_dir: str | Path) -> pd.DataFrame:
    """Read miss-log fields as text so original URLs are preserved exactly."""
    path = Path(data_dir) / "miss_log.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Miss log was not found: {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing_columns = {"url", "sampled_count"} - set(frame.columns)
    if missing_columns:
        raise ValueError("miss_log.csv is missing required columns: " + ", ".join(sorted(missing_columns)))
    return frame


def _group_summaries(
    internal_rows: pd.DataFrame, top_groups: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Count URL and sampled traffic by domain/section and by domain."""
    band = internal_rows["score"].map(lambda value: assign_score_band(int(value)))
    details = internal_rows.assign(score_band=band)
    # Compute relevant traffic separately to keep the grouped aggregation readable.
    details["relevant_sampled_count"] = details["sampled_count"].where(
        details["score_band"] == "Relevant", 0
    )
    details["relevant_url_flag"] = (details["score_band"] == "Relevant").astype(int)
    group_summary = details.groupby(["domain", "section"], as_index=False).agg(
        url_count=("url", "size"),
        sampled_count_total=("sampled_count", "sum"),
        relevant_url_count=("relevant_url_flag", "sum"),
        relevant_sampled_count=("relevant_sampled_count", "sum"),
        review_url_count=("score_band", lambda values: int((values == "Needs review").sum())),
        irrelevant_url_count=("score_band", lambda values: int((values == "Not relevant").sum())),
    ).sort_values(
        ["relevant_sampled_count", "relevant_url_count", "sampled_count_total", "url_count"],
        ascending=False,
    )
    domain_summary = details.groupby("domain", as_index=False).agg(
        url_count=("url", "size"),
        sampled_count_total=("sampled_count", "sum"),
        relevant_url_count=("relevant_url_flag", "sum"),
        relevant_sampled_count=("relevant_sampled_count", "sum"),
        review_url_count=("score_band", lambda values: int((values == "Needs review").sum())),
        irrelevant_url_count=("score_band", lambda values: int((values == "Not relevant").sum())),
        sections=("section", lambda values: sorted(set(values))),
    ).sort_values(
        ["relevant_url_count", "relevant_sampled_count", "url_count"], ascending=False
    )
    return group_summary, domain_summary


def mine_miss_log(
    data_dir: str | Path = "data",
    output_path: str | Path = "outputs/scored_misses.csv",
    crawler: SelectiveCrawler | None = None,
    settings: MissMiningSettings | None = None,
    prior_results: dict[str, dict[str, object]] | None = None,
) -> dict[str, object]:
    """Score every miss URL, optionally crawl selected URLs, and save exact columns.

    When a crawl budget is supplied, selected URLs with the largest sampled_count
    are attempted first. Output rows remain in their original CSV order.
    """
    config = settings or MissMiningSettings()
    prior = prior_results or {}
    miss_log = _read_miss_log(data_dir)
    sample_counts: list[int] = []
    invalid_sample_counts = 0
    url_results: list[dict[str, object] | None] = []
    decisions: list[dict[str, object] | None] = []
    domains: list[str] = []
    sections: list[str] = []

    for row in miss_log.itertuples(index=False):
        url = str(row.url)
        numeric_sample_count = pd.to_numeric(row.sampled_count, errors="coerce")
        if pd.isna(numeric_sample_count):
            sample_counts.append(0)
            invalid_sample_counts += 1
        else:
            sample_counts.append(max(0, int(numeric_sample_count)))
        domain, section = extract_domain_and_section(url) if url else ("(unknown domain)", "(root)")
        domains.append(domain)
        sections.append(section)
        if url:
            url_result = score_url(url)
            url_results.append(url_result)
            decisions.append(decide_crawl(url, url_result))
        else:
            url_results.append(None)
            decisions.append(None)

    eligible_indices = [
        index for index, decision in enumerate(decisions)
        if decision is not None and decision.get("eligible_for_pilot", False)
    ]
    urls = miss_log["url"].astype(str).tolist()
    shared_selection = select_shared_pilot_for_dataset(
        data_dir,
        "misses",
        urls,
        sample_counts,
        [decision or {"eligible_for_pilot": False, "priority": "none"} for decision in decisions],
        PilotSelectionSettings(
            maximum_urls=config.max_crawls,
            maximum_per_domain=config.max_per_domain,
            maximum_per_domain_section=config.max_per_domain_section,
        ),
    )
    pilot_indices = shared_selection.selected_indices.get("misses", set())
    for index, decision in enumerate(decisions):
        if decision is not None:
            decision["selected_for_pilot"] = index in pilot_indices
    attempted_indices = pilot_indices

    output_records: list[dict[str, object]] = []
    explanation_records: list[dict[str, object]] = []
    for index, row in enumerate(miss_log.itertuples(index=False)):
        url = str(row.url)
        url_result = url_results[index]
        decision = decisions[index]
        if url_result is None or decision is None:
            output_records.append({
                "url": url,
                "score": 0,
                "scored_from": "url",
                "reason": "URL field is empty; row retained without scoring.",
            })
            explanation_records.append(build_explanation_record(
                dataset="misses",
                row_index=index + 1,
                url=url,
                url_result=None,
                final_result={
                    "relevance_score": 0,
                    "scored_from": "url",
                    "reason": "URL field is empty; row retained without scoring.",
                },
            ))
            continue

        if not decision["eligible_for_pilot"]:
            result: dict[str, object] = {
                "final_score": url_result["relevance_score"],
                "scored_from": "url",
                "reason": f"{url_result['reason']} {decision['reason']}",
            }
        elif index not in pilot_indices:
            result = {
                "final_score": url_result["relevance_score"],
                "scored_from": "url",
                "reason": (
                    f"{url_result['reason']} Eligible at {decision['priority']} priority, "
                    "but not selected for the pilot because of its total or diversity quota; "
                    "URL-only score retained."
                ),
            }
        elif crawler is None:
            result = {
                "final_score": url_result["relevance_score"],
                "scored_from": "url",
                "reason": (
                    f"{url_result['reason']} Selected for the pilot at {decision['priority']} priority, "
                    "but no live crawl was requested; URL-only score retained."
                ),
            }
        elif url in prior:
            result = prior[url]
        else:
            try:
                result = crawler.crawl(url, selected_for_pilot=True)
            except Exception as error:
                logger.exception("Unexpected crawl error for %s", url)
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
            "url": url,
            "score": score,
            "scored_from": scored_from,
            "reason": str(result.get("reason", "No reason was returned by the scorer.")),
        })
        explanation_records.append(build_explanation_record(
            dataset="misses",
            row_index=index + 1,
            url=url,
            url_result=url_result,
            final_result=result,
        ))

    output = pd.DataFrame(output_records, columns=OUTPUT_COLUMNS)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False, encoding="utf-8")
    explanation_path = write_explanation_sidecar(
        explanation_records, destination.with_name("miss_explanations.csv")
    )

    internal = output.assign(
        sampled_count=sample_counts,
        domain=domains,
        section=sections,
    )
    group_summary, domain_summary = _group_summaries(internal, config.top_groups_to_report)
    destination.parent.mkdir(parents=True, exist_ok=True)
    group_summary.to_csv(destination.with_name('miss_group_summary.csv'), index=False, encoding='utf-8')
    domain_summary.to_csv(destination.with_name('miss_domain_summary.csv'), index=False, encoding='utf-8')
    bands = output["score"].map(lambda value: assign_score_band(int(value))).value_counts().to_dict()
    sampled_by_band = {band: 0 for band in ("Relevant", "Needs review", "Not relevant")}
    for score, count in zip(output["score"].tolist(), sample_counts):
        sampled_by_band[assign_score_band(int(score))] += count
    relevant_rows = output[output["score"] >= 70]
    mixed_signal_count = sum(
        bool(result and result["positive_topics"] and result["negative_topics"])
        for result in url_results
    )
    summary: dict[str, object] = {
        "total_urls": len(output),
        "score_band_counts": {str(key): int(value) for key, value in bands.items()},
        "sampled_count_total": int(sum(sample_counts)),
        "sampled_count_by_score_band": sampled_by_band,
        "invalid_sampled_count_rows": invalid_sample_counts,
        "urls_eligible_for_crawling": len(eligible_indices),
        "urls_selected_for_pilot": len(pilot_indices),
        "urls_attempted_live_crawl": len(crawler.stats.selected_urls) if crawler else 0,
        "urls_successfully_crawled": len(crawler.stats.successful_urls) if crawler else 0,
        "urls_failed": max(0, len(crawler.stats.failed_urls) - len(crawler.stats.blocked_urls)) if crawler else 0,
        "urls_blocked": len(crawler.stats.blocked_urls) if crawler else 0,
        "urls_skipped_by_decision": len(output) - len(eligible_indices),
        "eligible_urls_not_selected_by_budget_or_quotas": max(0, len(eligible_indices) - len(pilot_indices)),
        "selected_urls_not_attempted": max(0, len(pilot_indices) - (len(crawler.stats.selected_urls) if crawler else 0)),
        "previously_attempted_urls_accounted_for": len(prior),
        "live_crawling_enabled": crawler is not None,
        "urls_selected_for_crawling": len(pilot_indices),
        "shared_pilot_selected_total": shared_selection.total_selected,
        "shared_pilot_selected_by_dataset": shared_selection.selected_counts,
        "shared_pilot_maximum_urls": min(100, config.max_crawls) if config.max_crawls is not None else 100,
        "explanation_sidecar": str(explanation_path),
        "pilot_limits": {
            "maximum_urls": config.max_crawls,
            "maximum_per_domain": config.max_per_domain,
            "maximum_per_domain_section": config.max_per_domain_section,
        },
        "relevant_urls_with_conflicting_url_topics": int(
            sum(output.iloc[index]["score"] >= 70 and bool(
                url_results[index] and url_results[index]["positive_topics"]
                and url_results[index]["negative_topics"]
            ) for index in range(len(output)))
        ),
        "urls_with_positive_negative_keyword_conflicts": int(mixed_signal_count),
        "domains_with_repeated_relevant_urls": int(
            (domain_summary["relevant_url_count"] >= 2).sum()
        ),
        "repeated_relevant_domains": domain_summary[
            domain_summary["relevant_url_count"] >= 2
        ].head(config.top_groups_to_report).to_dict("records"),
        "top_domain_section_groups": group_summary.head(config.top_groups_to_report).to_dict("records"),
        "crawler_stats": crawler.stats.as_dict() if crawler else None,
    }
    logger.info("Saved %d miss-log scores to %s", len(output), destination)
    return {
        "output_path": str(destination),
        "summary": summary,
        "rows": output,
        "group_summary": group_summary,
        "domain_summary": domain_summary,
    }


def main() -> None:
    """Command-line entry point; live crawling requires an explicit flag."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", default="outputs/scored_misses.csv")
    parser.add_argument("--crawl-selected", action="store_true")
    parser.add_argument("--max-crawls", type=int, default=100)
    parser.add_argument("--max-per-domain", type=int, default=10)
    parser.add_argument("--max-per-domain-section", type=int, default=5)
    args = parser.parse_args()
    crawler = SelectiveCrawler() if args.crawl_selected else None
    result = mine_miss_log(
        args.data_dir,
        args.output,
        crawler=crawler,
        settings=MissMiningSettings(
            max_crawls=args.max_crawls,
            max_per_domain=args.max_per_domain,
            max_per_domain_section=args.max_per_domain_section,
        ),
    )
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()



