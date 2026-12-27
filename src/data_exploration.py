"""Create descriptive data-quality and URL-pattern reports for assignment CSVs.

These summaries describe the logged data only. They do not decide whether any URL
is relevant or irrelevant.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd

from src.data_loader import load_assignment_data

logger = logging.getLogger(__name__)
URL_COLUMN_NAMES = ("url", "page_url", "target_url", "site_url", "website", "domain", "target")
SAMPLE_COUNT_NAMES = ("sampled_count",)


def _normalized_name(value: object) -> str:
    """Normalize a column name for forgiving, case-insensitive matching."""
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def find_column(frame: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    """Find the first column whose normalized name matches a candidate."""
    lookup = {_normalized_name(column): str(column) for column in frame.columns}
    for candidate in candidates:
        found = lookup.get(_normalized_name(candidate))
        if found is not None:
            return found
    return None


def extract_domain(value: object) -> str | None:
    """Return a lower-case hostname from a URL or domain-like value."""
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    parsed = urlsplit(text if "://" in text else f"//{text}")
    host = (parsed.hostname or "").lower().strip(".")
    if host.startswith("www."):
        host = host[4:]
    return host or None


def _url_details(value: object) -> tuple[int | None, str]:
    """Return URL character length and a compact structural pattern."""
    if pd.isna(value):
        return None, "missing URL"
    text = str(value).strip()
    parsed = urlsplit(text if "://" in text else f"//{text}")
    path_depth = len([part for part in parsed.path.split("/") if part])
    scheme = parsed.scheme.lower() if parsed.scheme else "no-scheme"
    query = "with-query" if parsed.query else "no-query"
    return len(text), f"{scheme}; path-depth={path_depth}; {query}"


def _dataset_report(name: str, frame: pd.DataFrame) -> list[str]:
    """Build a readable quality and URL summary for one DataFrame."""
    lines = [f"## {name}", f"Shape: {len(frame)} rows x {len(frame.columns)} columns"]
    lines.append("Columns: " + (", ".join(map(str, frame.columns)) or "(none)"))
    lines.extend(["First five rows:", frame.head(5).to_string(index=False), ""])

    missing = frame.isna().sum()
    missing = missing[missing > 0]
    lines.append("Missing values by column: " + (
        ", ".join(f"{column}={int(count)}" for column, count in missing.items())
        if not missing.empty else "none"
    ))
    lines.append(f"Duplicate records (extra copies): {int(frame.duplicated().sum())}")

    url_column = find_column(frame, URL_COLUMN_NAMES)
    domains: set[str] = set()
    if url_column is None:
        lines.append("URL/domain analysis: skipped; no recognized URL or domain column found.")
    else:
        values = frame[url_column]
        domains = {domain for domain in values.map(extract_domain) if domain}
        details = values.map(_url_details)
        lengths = pd.Series([item[0] for item in details if item[0] is not None], dtype="int64")
        patterns = pd.Series([item[1] for item in details if item[0] is not None])
        lines.append(f"URL/domain column: {url_column}")
        lines.append(f"Unique domains: {len(domains)}")
        lines.append("Domains (alphabetical, first 20): " + (
            ", ".join(sorted(domains)[:20]) or "none"
        ))
        if len(domains) > 20:
            lines.append(f"Additional domains not listed: {len(domains) - 20}")
        if not lengths.empty:
            lines.append(
                "URL length in characters (min/median/mean/p90/max): "
                f"{lengths.min()} / {lengths.median():.1f} / {lengths.mean():.1f} / "
                f"{lengths.quantile(0.9):.1f} / {lengths.max()}"
            )
        lines.append("Common URL structures (scheme, path depth, query):")
        if patterns.empty:
            lines.append("  none")
        else:
            for pattern, count in patterns.value_counts().head(10).items():
                lines.append(f"  {pattern}: {count}")

    count_column = find_column(frame, SAMPLE_COUNT_NAMES)
    if count_column is not None:
        numeric = pd.to_numeric(frame[count_column], errors="coerce")
        invalid = int((frame[count_column].notna() & numeric.isna()).sum())
        total = numeric.sum(min_count=1)
        lines.append(f"Total {count_column}: {total if pd.notna(total) else 'unavailable'}")
        lines.append(f"Non-numeric {count_column} values: {invalid}")
    else:
        lines.append("sampled_count: column not present")
    return lines


def build_data_summary(datasets: dict[str, pd.DataFrame]) -> str:
    """Create a text report with first rows and basic data-quality findings."""
    sections = [
        "AtomicAds Contextual Targeting Feedback Loop — Data Exploration",
        "=" * 68,
        "This report describes logged data. A match or miss label alone does not "
        "establish whether a URL is relevant or irrelevant.",
        "",
    ]
    domain_sets: dict[str, set[str]] = {}
    for name, frame in datasets.items():
        sections.extend(_dataset_report(name, frame))
        url_column = find_column(frame, URL_COLUMN_NAMES)
        if url_column is not None:
            domain_sets[name] = {
                domain for domain in frame[url_column].map(extract_domain) if domain
            }
        sections.append("")

    match_domains = domain_sets.get("match_log", set())
    miss_domains = domain_sets.get("miss_log", set())
    shared = sorted(match_domains & miss_domains)
    sections.append("## Cross-log domain overlap")
    sections.append(f"Domains appearing in both match_log and miss_log: {len(shared)}")
    sections.append("Shared domains: " + (", ".join(shared) if shared else "none found"))
    sections.append(
        "Interpretation: overlap means a domain occurs in both logs; it does not "
        "mean every URL on that domain has the same outcome or relevance."
    )
    return "\n".join(sections) + "\n"


def generate_data_summary(data_dir: str | Path, output_path: str | Path) -> str:
    """Load the three source CSVs and save their descriptive report."""
    datasets = load_assignment_data(data_dir)
    report = build_data_summary(datasets)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report, encoding="utf-8")
    logger.info("Saved data summary to %s", destination)
    return report

