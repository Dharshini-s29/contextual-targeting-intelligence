"""Build evidence-based target-list add/remove recommendations."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd

from src.match_auditor import TargetMatcher
from src.url_parser import preprocess_url

logger = logging.getLogger(__name__)
OUTPUT_COLUMNS = ["target", "action", "level", "score", "url_count", "sampled_count", "reason"]


@dataclass(frozen=True)
class RecommendationSettings:
    """Evidence thresholds used to avoid broad recommendations from tiny samples."""

    minimum_removal_urls: int = 5
    minimum_removal_sampled_count: int = 100
    minimum_section_relevant_urls: int = 3
    minimum_site_relevant_urls: int = 10
    minimum_relevant_share: float = 0.80
    relevant_score_minimum: int = 70

    def __post_init__(self) -> None:
        if min(
            self.minimum_removal_urls,
            self.minimum_removal_sampled_count,
            self.minimum_section_relevant_urls,
            self.minimum_site_relevant_urls,
        ) < 1:
            raise ValueError("Recommendation count thresholds must be at least 1")
        if not 0 <= self.minimum_relevant_share <= 1:
            raise ValueError("minimum_relevant_share must be between 0 and 1")
        if not 0 <= self.relevant_score_minimum <= 100:
            raise ValueError("relevant_score_minimum must be within 0..100")


def _read_csv(path: Path, required_columns: set[str]) -> pd.DataFrame:
    """Load one CSV and fail clearly when a required field is missing."""
    if not path.is_file():
        raise FileNotFoundError(f"Required input was not found: {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = required_columns - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {', '.join(sorted(missing))}")
    return frame


def _aligned_scores(scored: pd.DataFrame, original: pd.DataFrame, file_name: str) -> pd.DataFrame:
    """Keep score/sample rows aligned and reject stale or reordered score files."""
    if len(scored) != len(original) or scored["url"].tolist() != original["url"].tolist():
        raise ValueError(
            f"{file_name} must have the same row count and URL order as its source log; "
            "rerun the corresponding auditor first."
        )
    result = scored.copy()
    result["score_value"] = pd.to_numeric(result["score"], errors="coerce")
    result["sampled_value"] = pd.to_numeric(original["sampled_count"], errors="coerce").fillna(0)
    result["sampled_value"] = result["sampled_value"].clip(lower=0).astype(int)
    if result["score_value"].isna().any() or not result["score_value"].between(0, 100).all():
        raise ValueError(f"{file_name} contains missing or out-of-range scores")
    if not result["scored_from"].isin(["url", "crawl", "crawl_failed"]).all():
        raise ValueError(f"{file_name} contains unsupported scored_from values")
    return result


def _traffic_weighted_score(rows: pd.DataFrame) -> int:
    """Summarize page scores, giving higher-traffic URLs more influence."""
    weights = rows["sampled_value"].astype(float)
    if weights.sum() == 0:
        return int(round(rows["score_value"].mean())) if len(rows) else 0
    return int(round((rows["score_value"] * weights).sum() / weights.sum()))


def _domain_for_target(target: str) -> str:
    """Read the hostname from a bare domain or a domain/path target."""
    parsed = preprocess_url(target)
    return str(parsed.get("domain") or "").casefold().rstrip(".")


def _target_level(target: str, rows: pd.DataFrame) -> str:
    """Call a target a site, section, or page based on its URL path and matches."""
    path = str(preprocess_url(target).get("path") or "").strip("/")
    if not path:
        return "site"
    exact_count = int((rows["url"] == target).sum())
    return "page" if exact_count == len(rows) else "section"


def _is_explicitly_non_us(target: str) -> bool:
    """Recognize clear non-U.S. country suffixes present in this assignment data."""
    domain = _domain_for_target(target)
    return domain.endswith(".ca") or domain.endswith(".co.uk")


def _miss_path_parts(url: str) -> tuple[str, str]:
    """Return the parsed host and first descriptive path section."""
    parsed = preprocess_url(url)
    domain = str(parsed.get("domain") or "").casefold()
    path = str(parsed.get("path") or "")
    generic = {"article", "story", "post", "content", "page", "news", "www"}
    for segment in path.split("/"):
        piece = segment.strip().casefold()
        if not piece or piece in generic or piece.isdigit():
            continue
        return domain, piece
    return domain, ""


def _recommend_removals(
    matches: pd.DataFrame,
    existing_targets: list[str],
    settings: RecommendationSettings,
) -> list[dict[str, object]]:
    """Recommend only repeated, high-traffic targets with clear non-U.S. scope.

    URL-only match scores can be incomplete. This conservative rule therefore
    requires an explicit non-U.S. hostname, repeated matched URLs, meaningful
    sampled traffic, and no Relevant-scored URLs before proposing removal.
    """
    existing = set(existing_targets)
    matched = matches[matches["matched_target"].isin(existing)]
    recommendations: list[dict[str, object]] = []
    for target, rows in matched.groupby("matched_target", sort=False):
        relevant_count = int((rows["score_value"] >= settings.relevant_score_minimum).sum())
        sample_total = int(rows["sampled_value"].sum())
        if (
            not _is_explicitly_non_us(str(target))
            or len(rows) < settings.minimum_removal_urls
            or sample_total < settings.minimum_removal_sampled_count
            or relevant_count > 0
        ):
            continue
        low_count = int((rows["score_value"] < 40).sum())
        review_count = int(((rows["score_value"] >= 40) & (rows["score_value"] < 70)).sum())
        suffix = ".ca" if _domain_for_target(str(target)).endswith(".ca") else ".co.uk"
        recommendations.append({
            "target": str(target),
            "action": "remove",
            "level": _target_level(str(target), rows),
            "score": _traffic_weighted_score(rows),
            "url_count": int(len(rows)),
            "sampled_count": sample_total,
            "reason": (
                f"Matched {len(rows)} URLs with {sample_total} sampled impressions. "
                f"The target has the explicit non-U.S. {suffix} suffix; {low_count} URLs "
                f"scored below 40, {review_count} need review, and none scored 70+. "
                "Scores are URL/page signals, so review the placement data before applying removal."
            ),
        })
    return recommendations


def _covered_by_existing(candidate: str, targets: list[str]) -> bool:
    """Return true when an existing target already matches the candidate URL."""
    return bool(TargetMatcher(targets).find(candidate))


def _recommend_additions(
    misses: pd.DataFrame,
    existing_targets: list[str],
    settings: RecommendationSettings,
) -> list[dict[str, object]]:
    """Recommend site/section targets only for repeated relevant evidence.

    If neither a site nor a section clears the consistency threshold, recommend
    individual Relevant pages. Existing target coverage is checked with the
    assignment's exact-or-slash-prefix matcher.
    """
    relevant = misses[misses["score_value"] >= settings.relevant_score_minimum].copy()
    if relevant.empty:
        return []
    details = [_miss_path_parts(url) for url in relevant["url"].tolist()]
    relevant["domain"] = [part[0] for part in details]
    relevant["section"] = [part[1] for part in details]
    all_urls = misses.copy()
    all_parts = [_miss_path_parts(url) for url in all_urls["url"].tolist()]
    all_urls["domain"] = [part[0] for part in all_parts]
    all_urls["section"] = [part[1] for part in all_parts]

    recommendations: list[dict[str, object]] = []
    covered_urls: set[str] = set()
    for domain, domain_rows in relevant.groupby("domain", sort=False):
        if not domain:
            continue
        observed_site = all_urls[all_urls["domain"] == domain]
        site_share = len(domain_rows) / len(observed_site) if len(observed_site) else 0
        if (
            len(domain_rows) >= settings.minimum_site_relevant_urls
            and site_share >= settings.minimum_relevant_share
            and not _covered_by_existing(domain, existing_targets)
        ):
            recommendations.append(_make_addition(domain, "site", domain_rows, site_share))
            covered_urls.update(domain_rows["url"].tolist())
            continue

        for section, section_rows in domain_rows.groupby("section", sort=False):
            if not section:
                continue
            observed_section = all_urls[
                (all_urls["domain"] == domain) & (all_urls["section"] == section)
            ]
            share = len(section_rows) / len(observed_section) if len(observed_section) else 0
            candidate = f"{domain}/{section}"
            if (
                len(section_rows) >= settings.minimum_section_relevant_urls
                and share >= settings.minimum_relevant_share
                and not _covered_by_existing(candidate, existing_targets)
            ):
                recommendations.append(_make_addition(candidate, "section", section_rows, share))
                covered_urls.update(section_rows["url"].tolist())

    for url, rows in relevant.groupby("url", sort=False):
        if url in covered_urls or _covered_by_existing(str(url), existing_targets):
            continue
        recommendations.append(_make_addition(str(url), "page", rows, 1.0))
    return recommendations


def _make_addition(
    target: str, level: str, rows: pd.DataFrame, relevant_share: float
) -> dict[str, object]:
    """Create a transparent add recommendation from a relevant evidence group."""
    return {
        "target": target,
        "action": "add",
        "level": level,
        "score": _traffic_weighted_score(rows),
        "url_count": int(len(rows)),
        "sampled_count": int(rows["sampled_value"].sum()),
        "reason": (
            f"{len(rows)} Relevant URLs account for {int(rows['sampled_value'].sum())} sampled "
            f"impressions; relevant share of observed URLs at this level is {relevant_share:.0%}."
        ),
    }


def recommend_targets(
    data_dir: str | Path = "data",
    output_path: str | Path = "outputs/recommendations.csv",
    settings: RecommendationSettings | None = None,
) -> dict[str, object]:
    """Create an evidence-based recommendation CSV without editing target_list.csv."""
    config = settings or RecommendationSettings()
    data_root = Path(data_dir)
    original_matches = _read_csv(data_root / "match_log.csv", {"url", "sampled_count"})
    original_misses = _read_csv(data_root / "miss_log.csv", {"url", "sampled_count"})
    target_frame = _read_csv(data_root / "target_list.csv", {"target"})
    scored_matches = _read_csv(
        Path(output_path).parent / "scored_matches.csv",
        {"url", "score", "scored_from", "matched_target"},
    )
    scored_misses = _read_csv(
        Path(output_path).parent / "scored_misses.csv",
        {"url", "score", "scored_from", "reason"},
    )
    matches = _aligned_scores(scored_matches, original_matches, "scored_matches.csv")
    misses = _aligned_scores(scored_misses, original_misses, "scored_misses.csv")
    targets = [value for value in target_frame["target"].tolist() if value]

    # Re-apply the same exact-or-slash-boundary, longest-target rule to every match.
    matcher = TargetMatcher(targets)
    matches["matched_target"] = [matcher.find(url) for url in matches["url"].tolist()]
    recommendations = _recommend_removals(matches, targets, config)
    recommendations.extend(_recommend_additions(misses, targets, config))

    # De-duplicate defensively and rank adds by higher relevance, removals by lower relevance.
    unique: dict[tuple[str, str], dict[str, object]] = {}
    for row in recommendations:
        unique[(str(row["target"]), str(row["action"]))] = row
    ordered = sorted(
        unique.values(),
        key=lambda row: (
            0 if row["action"] == "add" else 1,
            -int(row["score"]) if row["action"] == "add" else int(row["score"]),
            -int(row["sampled_count"]),
            str(row["target"]),
        ),
    )
    output = pd.DataFrame(ordered, columns=OUTPUT_COLUMNS)
    if not output.empty:
        output["score"] = output["score"].astype(int)
        output["url_count"] = output["url_count"].astype(int)
        output["sampled_count"] = output["sampled_count"].astype(int)
        if not output["action"].isin({"add", "remove"}).all():
            raise ValueError("Recommendation action must be add or remove")
        if not output["level"].isin({"site", "section", "page"}).all():
            raise ValueError("Recommendation level must be site, section, or page")
        if not output["score"].between(0, 100).all():
            raise ValueError("Recommendation score must be within 0..100")
        if not set(output.loc[output["action"] == "remove", "target"]).issubset(set(targets)):
            raise ValueError("A removal recommendation is not present in target_list.csv")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False, encoding="utf-8")
    summary = {
        "recommendations": int(len(output)),
        "additions": int((output["action"] == "add").sum()) if len(output) else 0,
        "removals": int((output["action"] == "remove").sum()) if len(output) else 0,
        "matched_targets_analyzed": int(matches["matched_target"].nunique()),
        "relevant_miss_urls": int((misses["score_value"] >= config.relevant_score_minimum).sum()),
        "review_miss_urls": int(misses["score_value"].between(40, 69).sum()),
        "output_path": str(destination),
    }
    logger.info("Saved %d target recommendations to %s", len(output), destination)
    return {"summary": summary, "rows": output}


def main() -> None:
    """Run recommendation analysis using saved Step 6 and Step 7 score files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", default="outputs/recommendations.csv")
    args = parser.parse_args()
    result = recommend_targets(args.data_dir, args.output)
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
