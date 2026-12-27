"""Describe score distributions and crawl score shifts without ground-truth claims."""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
REQUIRED_COLUMNS = {"url", "score", "scored_from", "reason"}
CRAWL_SCORE_PATTERN = re.compile(
    r"URL score (\d+); page-content score (\d+); final (\d+) \(([+-]\d+) versus URL-only\)"
)
OPAQUE_ID_PATTERN = re.compile(
    r"/(?:article|story|post|page|new-article-page|new-summary-page)/-?\d{8,}(?:/|\.|\?|$)",
    re.IGNORECASE,
)


def load_scored_file(path: str | Path) -> pd.DataFrame:
    """Read a scored CSV and validate the fields needed for descriptive analysis."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Scored file was not found: {source}")
    frame = pd.read_csv(source, dtype=str, keep_default_na=False)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"{source.name} is missing columns: {', '.join(sorted(missing))}")
    frame["score_value"] = pd.to_numeric(frame["score"], errors="coerce")
    if frame["score_value"].isna().any() or not frame["score_value"].between(0, 100).all():
        raise ValueError(f"{source.name} has missing or out-of-range scores")
    return frame


def calculate_score_statistics(frame: pd.DataFrame) -> dict[str, float | int]:
    """Calculate descriptive score statistics and band proportions for one dataset."""
    scores = frame["score_value"].astype(float)
    total = len(scores)
    relevant = int((scores >= 70).sum())
    review = int(scores.between(40, 69).sum())
    irrelevant = int((scores < 40).sum())
    return {
        "url_count": total,
        "mean": float(scores.mean()) if total else 0.0,
        "median": float(scores.median()) if total else 0.0,
        "standard_deviation": float(scores.std(ddof=1)) if total > 1 else 0.0,
        "relevant_count": relevant,
        "relevant_percent": 100.0 * relevant / total if total else 0.0,
        "review_count": review,
        "review_percent": 100.0 * review / total if total else 0.0,
        "irrelevant_count": irrelevant,
        "irrelevant_percent": 100.0 * irrelevant / total if total else 0.0,
    }


def extract_crawl_comparisons(frame: pd.DataFrame) -> pd.DataFrame:
    """Read URL and content components from successful-crawl explanation strings."""
    columns = ["url", "url_only_score", "content_score", "content_minus_url", "final_score", "final_minus_url", "reason"]
    rows: list[dict[str, object]] = []
    for row in frame[frame["scored_from"] == "crawl"].itertuples(index=False):
        match = CRAWL_SCORE_PATTERN.search(str(row.reason))
        if not match:
            logger.warning("Could not parse crawl score comparison for %s", row.url)
            continue
        url_score, content_score, final_score, final_difference = map(int, match.groups())
        rows.append({
            "url": row.url,
            "url_only_score": url_score,
            "content_score": content_score,
            "content_minus_url": content_score - url_score,
            "final_score": final_score,
            "final_minus_url": final_difference,
            "reason": row.reason,
        })
    return pd.DataFrame(rows, columns=columns)


def _choose_example(frame: pd.DataFrame, predicate, sort_by_score: bool = False):
    """Select one matching row, preferring the highest score when requested."""
    matches = frame[predicate(frame)]
    if matches.empty:
        return None
    if sort_by_score:
        matches = matches.sort_values("score_value", ascending=False)
    return matches.iloc[0]


def build_example_analysis(matches: pd.DataFrame, misses: pd.DataFrame) -> pd.DataFrame:
    """Choose transparent examples for requested score and URL-pattern cases."""
    combined = pd.concat([
        matches.assign(dataset="matches"), misses.assign(dataset="misses")
    ], ignore_index=True)
    examples: list[dict[str, object]] = []

    def add(example_type: str, row, fallback: str) -> None:
        if row is None:
            examples.append({
                "dataset": "none", "example_type": example_type, "url": "", "score": "",
                "scored_from": "", "url_only_score": "", "content_score": "",
                "score_difference": "", "reason": fallback,
            })
            return
        reason = str(row["reason"])
        comparison = CRAWL_SCORE_PATTERN.search(reason)
        examples.append({
            "dataset": row["dataset"], "example_type": example_type,
            "url": row["url"], "score": int(row["score_value"]),
            "scored_from": row["scored_from"],
            "url_only_score": int(comparison.group(1)) if comparison else (
                int(row["score_value"]) if row["scored_from"] == "url" else ""
            ),
            "content_score": int(comparison.group(2)) if comparison else "",
            "score_difference": int(comparison.group(4)) if comparison else "",
            "reason": reason,
        })

    add("highly_relevant", _choose_example(combined, lambda f: f["score_value"] >= 70, True),
        "No observed URL scored 70 or higher; no highly relevant example is available.")
    add("borderline", _choose_example(combined, lambda f: f["score_value"].between(40, 69), True),
        "No observed URL fell in the 40–69 review band.")
    add("irrelevant", _choose_example(combined, lambda f: f["score_value"] < 40),
        "No observed URL scored below 40.")
    add("keyword_trap", _choose_example(
        combined,
        lambda f: f["reason"].str.contains("Positive URL topics:", regex=False)
        & f["reason"].str.contains("negative URL topics:", regex=False),
    ), "No URL explanation contained both positive and negative URL topic signals.")
    add("opaque_url", _choose_example(
        combined, lambda f: f["url"].str.contains(OPAQUE_ID_PATTERN)
    ), "No URL with a generic article route and long numeric ID was found.")
    return pd.DataFrame(examples)


def _format_stats(name: str, stats: dict[str, float | int]) -> list[str]:
    """Format a metrics block with clear labels and units."""
    return [
        f"{name} (n={stats['url_count']:,} URLs):",
        f"  Mean score: {stats['mean']:.2f}",
        f"  Median score: {stats['median']:.2f}",
        f"  Standard deviation (sample): {stats['standard_deviation']:.2f}",
        f"  Relevant (70–100): {stats['relevant_count']:,} ({stats['relevant_percent']:.2f}%)",
        f"  Needs review (40–69): {stats['review_count']:,} ({stats['review_percent']:.2f}%)",
        f"  Not relevant (0–39): {stats['irrelevant_count']:,} ({stats['irrelevant_percent']:.2f}%)",
    ]


def _write_histogram(matches: pd.DataFrame, misses: pd.DataFrame, destination: Path) -> None:
    """Save side-by-side score histograms using fixed five-point bins."""
    bins = np.arange(0, 106, 5)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for axis, frame, title, color in (
        (axes[0], matches, "Matched URLs", "#3569a8"),
        (axes[1], misses, "Missed URLs", "#d27a32"),
    ):
        axis.hist(frame["score_value"], bins=bins, color=color, edgecolor="white")
        axis.set_title(title)
        axis.set_xlabel("Relevance score")
        axis.set_xlim(0, 100)
        axis.set_xticks(range(0, 101, 20))
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("URL count")
    figure.suptitle("URL and crawl score distributions (five-point bins)")
    figure.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)


def evaluate_scores(
    output_dir: str | Path = "outputs",
    report_path: str | Path | None = None,
    histogram_path: str | Path | None = None,
    examples_path: str | Path | None = None,
) -> dict[str, object]:
    """Create descriptive score statistics, plot, report, and example CSV."""
    root = Path(output_dir)
    matches = load_scored_file(root / "scored_matches.csv")
    misses = load_scored_file(root / "scored_misses.csv")
    match_stats = calculate_score_statistics(matches)
    miss_stats = calculate_score_statistics(misses)
    comparisons = extract_crawl_comparisons(misses)
    examples = build_example_analysis(matches, misses)
    report_destination = Path(report_path) if report_path else root / "evaluation_report.txt"
    plot_destination = Path(histogram_path) if histogram_path else root / "score_distribution.png"
    examples_destination = Path(examples_path) if examples_path else root / "example_analysis.csv"

    _write_histogram(matches, misses, plot_destination)
    examples_destination.parent.mkdir(parents=True, exist_ok=True)
    examples.to_csv(examples_destination, index=False, encoding="utf-8")

    lines = [
        "AtomicAds score sanity-check report",
        "===================================",
        "",
        "Scope and interpretation",
        "------------------------",
        "These are descriptive diagnostics of the current rule-based scores. No labelled ground-truth set was provided.",
        "Score-band percentages describe how many URLs fall in each configured band; they are not accuracy, precision, or recall.",
        "A score is an interpretable rule output, not a probability that a page or person is relevant.",
        "",
        "Score distributions",
        "-------------------",
        *_format_stats("Matched URLs", match_stats),
        *_format_stats("Missed URLs", miss_stats),
        "",
        "Metric guide",
        "------------",
        "Mean: arithmetic average score; it can move when a few scores are unusually high or low.",
        "Median: middle score after sorting; half of the URLs are at or below it and half at or above it.",
        "Standard deviation: typical spread around the mean; this report uses the sample standard deviation.",
        "Band percentage: share of URLs assigned to a score band, not share correctly classified.",
        "",
        "Crawled URL versus page-content comparison",
        "------------------------------------------",
    ]
    if comparisons.empty:
        lines.append("No successful crawls with parseable component scores were available.")
    else:
        lines.append(f"Successful pages compared: {len(comparisons)}. Failed crawls are excluded because they have no content score.")
        for row in comparisons.sort_values("content_minus_url", key=lambda s: s.abs(), ascending=False).head(5).itertuples(index=False):
            lines.append(
                f"- {row.url}: URL {row.url_only_score}, content {row.content_score}, "
                f"content-minus-URL {row.content_minus_url:+d}, final {row.final_score} "
                f"({row.final_minus_url:+d} versus URL-only). {row.reason}"
            )
        lines.append("Differences reflect topic phrases found in extracted page text and the scorer's equal-weight URL/content average.")
        lines.append("This six-page, selected crawl sample is too small and non-random to establish a general performance change.")
    lines.extend(["", "Sanity checks and examples", "--------------------------"])
    negative_match_count = int(matches["reason"].str.contains("negative URL topics:", regex=False).sum())
    negative_miss_count = int(misses["reason"].str.contains("negative URL topics:", regex=False).sum())
    both_count = int((
        matches["reason"].str.contains("Positive URL topics:", regex=False)
        & matches["reason"].str.contains("negative URL topics:", regex=False)
    ).sum() + (
        misses["reason"].str.contains("Positive URL topics:", regex=False)
        & misses["reason"].str.contains("negative URL topics:", regex=False)
    ).sum())
    lines.append(f"Negative URL topic signals appear in {negative_match_count:,} matched and {negative_miss_count:,} missed URL explanations.")
    lines.append(f"{both_count:,} rows have both positive and negative URL topic signals; negative topic weights are subtracted by the scoring rule.")
    lines.append("Keyword-trap arithmetic: realtor.com/news/celebrity-real-estate/taylor-swift-julia-roberts-interview-new-york-city-townhouse-wedding-travis-kelce scored 22: base 20 + new-construction signal 30 + possible New York geography 2 - celebrity signal 30. Without the negative celebrity weight, the same URL evidence would score 52.")
    for row in examples.itertuples(index=False):
        if row.url:
            lines.append(f"- {row.example_type} ({row.dataset}, score {row.score}): {row.url}. {row.reason}")
        else:
            lines.append(f"- {row.example_type}: {row.reason}")
    lines.extend([
        "",
        "Possible false positives and false negatives",
        "---------------------------------------------",
        "A URL can score too high when a keyword is incidental (for example, a townhouse mentioned in celebrity news) or when broad home-design terms appear in unrelated content.",
        "A URL can score too low when a relevant article uses an opaque or unusual slug, omits buyer terms, or is capped because geography is uncertain.",
        "A successful crawl can still miss article context because Requests and BeautifulSoup do not run JavaScript and the extractor can omit content.",
        "Most match scores are URL-only; only a small, selected group of missed URLs has page-content scores. This makes the two datasets' score distributions descriptive, not a controlled comparison.",
        "",
        "Outputs",
        "-------",
        f"Histogram: {plot_destination}",
        f"Example analysis: {examples_destination}",
    ])
    report_destination.parent.mkdir(parents=True, exist_ok=True)
    report_destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote evaluation report, histogram, and examples under %s", root)
    return {
        "matches": match_stats,
        "misses": miss_stats,
        "crawl_comparison_count": int(len(comparisons)),
        "largest_crawl_differences": comparisons.assign(
            absolute_difference=comparisons["content_minus_url"].abs()
        ).sort_values("absolute_difference", ascending=False).head(5).to_dict("records") if len(comparisons) else [],
        "negative_match_rows": negative_match_count,
        "negative_miss_rows": negative_miss_count,
        "positive_negative_rows": both_count,
        "outputs": {
            "report": str(report_destination), "histogram": str(plot_destination),
            "examples": str(examples_destination),
        },
    }


def main() -> None:
    """Run score diagnostics from the existing outputs directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()
    result = evaluate_scores(args.output_dir)
    print(pd.Series(result).to_json(indent=2, force_ascii=False))


if __name__ == "__main__":
    main()

