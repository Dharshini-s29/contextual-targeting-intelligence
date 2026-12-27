"""Build truthful score-breakdown and evidence-strength sidecars.

This module reads evidence returned by the existing parser, scorer, and crawler.
It does not change relevance scores or feed confidence back into classification.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.relevance_scorer import (
    BASE_SCORE,
    CORROBORATION_BONUS,
    NEGATIVE_TOPIC_INDICATORS,
    POSITIVE_TOPIC_INDICATORS,
    assign_score_band,
    combine_url_and_content_scores,
    identify_geographic_signal,
    score_content_text,
)
from src.url_parser import preprocess_url

logger = logging.getLogger(__name__)

EXPLANATION_COLUMNS = [
    "dataset", "row_index", "url", "original_url_score", "final_score",
    "classification", "positive_signals", "negative_signals",
    "signal_contributions", "domain", "path", "evidence_source",
    "confidence_level", "confidence_reasons", "explanation",
]
CONFIDENCE_LEVELS = {"High", "Medium", "Low"}
SPECIFIC_POSITIVE_TOPICS = {
    "home buying and selling",
    "new construction and floor plans",
    "mortgages and financing",
}


def _json(value: object) -> str:
    """Serialize structured evidence as readable Unicode JSON for a CSV cell."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _score_component_breakdown(
    url: str,
    score_result: dict[str, Any],
    score_field: str,
    *,
    content_tokens: list[str] | None = None,
) -> dict[str, Any]:
    """Reconstruct actual scorer arithmetic and reject any unexplained mismatch."""
    parsed_url = preprocess_url(url)
    tokens_value = content_tokens if content_tokens is not None else score_result.get(
        "extracted_tokens", parsed_url.get("extracted_tokens", [])
    )
    tokens = tokens_value if isinstance(tokens_value, list) else []
    geography_input = {
        "domain": parsed_url.get("domain"),
        "extracted_tokens": tokens,
    }
    geography = identify_geographic_signal(geography_input)
    positive_signals = score_result.get("matched_positive_indicators", {})
    negative_signals = score_result.get("matched_negative_indicators", {})
    positive_signals = positive_signals if isinstance(positive_signals, dict) else {}
    negative_signals = negative_signals if isinstance(negative_signals, dict) else {}

    positive_contributions = {
        str(topic): int(POSITIVE_TOPIC_INDICATORS[topic][0])
        for topic in positive_signals
        if topic in POSITIVE_TOPIC_INDICATORS
    }
    negative_deductions = {
        str(topic): int(NEGATIVE_TOPIC_INDICATORS[topic][0])
        for topic in negative_signals
        if topic in NEGATIVE_TOPIC_INDICATORS
    }
    applied_negative_contributions = {
        topic: -deduction for topic, deduction in negative_deductions.items()
    }
    geography_adjustment = int(geography["score_adjustment"])
    corroboration_bonus = (
        CORROBORATION_BONUS if len(positive_contributions) >= 2 else 0
    )
    raw_score = (
        BASE_SCORE
        + sum(positive_contributions.values())
        + geography_adjustment
        + corroboration_bonus
        - sum(negative_deductions.values())
    )
    clamped_score = max(0, min(100, raw_score))

    information_sufficient = (
        bool(parsed_url.get("url_information_sufficient"))
        if content_tokens is None
        else len(set(tokens)) >= 2
    )
    geography_status = str(geography["status"])
    cap_reasons: list[str] = []
    if not information_sufficient:
        cap_reasons.append("fewer than two distinct meaningful tokens")
    if geography_status.startswith("Uncertain"):
        cap_reasons.append("geography is uncertain")
    if geography_adjustment < 0:
        cap_reasons.append("negative or mixed geography adjustment")
    score_cap = 69 if cap_reasons else 100
    calculated_score = min(clamped_score, score_cap)

    actual_score = score_result.get(score_field)
    if not isinstance(actual_score, int) or isinstance(actual_score, bool):
        raise ValueError(f"Scorer evidence is missing integer {score_field!r}")
    if calculated_score != actual_score:
        raise ValueError(
            f"Could not reconstruct {score_field} for {url!r}: "
            f"evidence arithmetic gives {calculated_score}, scorer returned {actual_score}"
        )

    return {
        "base_score": BASE_SCORE,
        "positive_contributions": positive_contributions,
        "negative_deductions": negative_deductions,
        "applied_negative_contributions": applied_negative_contributions,
        "geography_adjustment": geography_adjustment,
        "geography_status": geography_status,
        "corroboration_bonus": corroboration_bonus,
        "raw_score_before_clamping": raw_score,
        "score_after_clamping": clamped_score,
        "maximum_score_cap": score_cap,
        "cap_reasons": cap_reasons,
        "final_score": calculated_score,
    }


def _flatten_indicators(signals: dict[str, Any]) -> list[str]:
    """Return only matched phrases that the scorer reports as evidence."""
    values: list[str] = []
    for topic, phrases in signals.items():
        if isinstance(phrases, list):
            values.extend(f"{topic}: {phrase}" for phrase in phrases)
    return values


def assess_evidence_strength(
    url: str,
    url_result: dict[str, Any] | None,
    evidence_source: str,
    crawl_result: dict[str, Any] | None = None,
    content_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assign an ordinal evidence-strength label, never a probability.

    The points below are transparent bookkeeping rules. They are not trained,
    calibrated, or interpreted as the chance that a URL is relevant.
    """
    parsed = preprocess_url(url)
    tokens_value = parsed.get("extracted_tokens", [])
    tokens = tokens_value if isinstance(tokens_value, list) else []
    distinct_token_count = len(set(tokens))
    points = 0
    reasons: list[str] = []

    if distinct_token_count >= 5:
        points += 2
        reasons.append(f"+2: URL has {distinct_token_count} distinct meaningful tokens")
    elif distinct_token_count >= 3:
        points += 1
        reasons.append(f"+1: URL has {distinct_token_count} distinct meaningful tokens")
    else:
        reasons.append(f"+0: URL has only {distinct_token_count} distinct meaningful tokens")

    url_positive = (url_result or {}).get("matched_positive_indicators", {})
    url_negative = (url_result or {}).get("matched_negative_indicators", {})
    url_positive = url_positive if isinstance(url_positive, dict) else {}
    url_negative = url_negative if isinstance(url_negative, dict) else {}
    content_positive = (content_result or {}).get("matched_positive_indicators", {})
    content_negative = (content_result or {}).get("matched_negative_indicators", {})
    content_positive = content_positive if isinstance(content_positive, dict) else {}
    content_negative = content_negative if isinstance(content_negative, dict) else {}
    positive_topics = set(url_positive) | set(content_positive)
    negative_topics = set(url_negative) | set(content_negative)

    specific_topics = positive_topics & SPECIFIC_POSITIVE_TOPICS
    if specific_topics:
        topic_points = min(3, 2 + int(len(specific_topics) >= 2))
        points += topic_points
        reasons.append(
            f"+{topic_points}: specific buyer, construction, or financing topics "
            f"matched ({', '.join(sorted(specific_topics))})"
        )
    elif positive_topics or negative_topics:
        points += 1
        reasons.append("+1: a topic group matched, but no specific buyer-intent group matched")
    else:
        reasons.append("+0: no positive or negative topic group matched")

    signal_groups = positive_topics | negative_topics
    if len(signal_groups) >= 2:
        points += 1
        reasons.append(f"+1: {len(signal_groups)} independent topic groups provide corroboration")

    if positive_topics and negative_topics:
        points -= 2
        reasons.append("-2: positive and negative topic evidence conflicts")

    geography_status = str((url_result or {}).get("geography_status", "Uncertain"))
    if geography_status.startswith("U.S. URL signal") or geography_status.startswith("Possible U.S. state"):
        points += 1
        reasons.append("+1: the URL contains an explicit, though unverified, U.S. geography clue")
    elif geography_status.startswith("Mixed URL geography"):
        points -= 1
        reasons.append("-1: U.S. and non-U.S. geography clues conflict")
    elif geography_status.startswith("Uncertain"):
        points -= 1
        reasons.append("-1: the URL does not establish geography")

    extraction = (crawl_result or {}).get("extraction")
    extraction = extraction if isinstance(extraction, dict) else None
    if evidence_source == "crawl_failed":
        points -= 2
        failure = (
            (crawl_result or {}).get("failure_reason")
            or (crawl_result or {}).get("reason")
            or "crawl outcome unavailable"
        )
        reasons.append(f"-2: crawled content is unavailable ({failure})")
    elif evidence_source == "crawl":
        if extraction is None:
            points -= 1
            reasons.append("-1: crawl source is recorded but extraction-quality details are missing")
        else:
            quality = int(extraction.get("quality_score", 0) or 0)
            sufficient = bool(extraction.get("sufficient", False))
            if sufficient and quality >= 80:
                points += 2
                reasons.append(f"+2: extracted content is sufficient (quality heuristic {quality}/100)")
            elif sufficient and quality >= 40:
                points += 1
                reasons.append(f"+1: extracted content is sufficient (quality heuristic {quality}/100)")
            else:
                points -= 1
                extraction_reason = extraction.get("reason", "insufficient content")
                reasons.append(f"-1: extracted content is weak ({extraction_reason})")
    else:
        reasons.append("+0: no crawled page text is available; assessment uses URL evidence only")

    if points >= 6:
        level = "High"
    elif points >= 3:
        level = "Medium"
    else:
        level = "Low"
    reasons.append("This is an evidence-strength label, not a probability of relevance.")
    return {
        "confidence_level": level,
        "evidence_strength_points": points,
        "distinct_meaningful_token_count": distinct_token_count,
        "confidence_reasons": reasons,
    }


def build_explanation_record(
    dataset: str,
    row_index: int,
    url: str,
    url_result: dict[str, Any] | None,
    final_result: dict[str, Any],
) -> dict[str, Any]:
    """Create one row of real score contributions, context, confidence, and text."""
    parsed = preprocess_url(url) if url else {
        "domain": None, "path": "", "extracted_tokens": [],
    }
    source = str(final_result.get("scored_from", "url"))
    final_score = int(final_result.get(
        "final_score", final_result.get("relevance_score", 0)
    ))
    url_score = int((url_result or {}).get("relevance_score", final_score))
    if url_result is not None and source in {"url", "crawl_failed"} and final_score != url_score:
        raise ValueError(
            f"URL-only or failed-crawl final score for {url!r} differs from its baseline score"
        )
    url_breakdown: dict[str, Any] | None = None
    content_breakdown: dict[str, Any] | None = None
    content_result: dict[str, Any] | None = None
    if url_result is not None and url:
        url_breakdown = _score_component_breakdown(url, url_result, "relevance_score")

    extraction = final_result.get("extraction")
    extraction = extraction if isinstance(extraction, dict) else None
    if source == "crawl" and url_result is not None and extraction is not None:
        text = extraction.get("text")
        if isinstance(text, str):
            content_result = score_content_text(text, domain=parsed.get("domain"))
            content_breakdown = _score_component_breakdown(
                url, content_result, "content_score",
                content_tokens=content_result.get("extracted_tokens", []),
            )
            combined = combine_url_and_content_scores(url_result, content_result)
            if int(combined["relevance_score"]) != final_score:
                raise ValueError(
                    f"Crawl score explanation for {url!r} does not match saved final score"
                )
            final_breakdown: dict[str, Any] = {
                "method": "rounded mean of URL and content scores, with existing geography cap",
                "url_score": url_score,
                "content_score": int(content_result["content_score"]),
                "mean_before_geography_cap": round(
                    (url_score + int(content_result["content_score"])) / 2
                ),
                "geography_cap_applied": int(combined["relevance_score"])
                < round((url_score + int(content_result["content_score"])) / 2),
                "final_score": final_score,
            }
        else:
            final_breakdown = {
                "method": "crawled score was saved, but text evidence is unavailable",
                "final_score": final_score,
                "detail": "No extracted text is available for an exact content contribution breakdown.",
            }
    else:
        final_breakdown = {
            "method": "URL-only score retained",
            "final_score": final_score,
        }

    url_positive = (url_result or {}).get("matched_positive_indicators", {})
    url_negative = (url_result or {}).get("matched_negative_indicators", {})
    url_positive = url_positive if isinstance(url_positive, dict) else {}
    url_negative = url_negative if isinstance(url_negative, dict) else {}
    content_positive = (content_result or {}).get("matched_positive_indicators", {})
    content_negative = (content_result or {}).get("matched_negative_indicators", {})
    content_positive = content_positive if isinstance(content_positive, dict) else {}
    content_negative = content_negative if isinstance(content_negative, dict) else {}
    positive_signals = {"url": url_positive}
    negative_signals = {"url": url_negative}
    if content_result is not None:
        positive_signals["crawled_content"] = content_positive
        negative_signals["crawled_content"] = content_negative

    confidence = assess_evidence_strength(
        url,
        url_result,
        source,
        final_result,
        content_result,
    )
    positive_phrases = _flatten_indicators(url_positive) + _flatten_indicators(content_positive)
    negative_phrases = _flatten_indicators(url_negative) + _flatten_indicators(content_negative)
    classification = assign_score_band(final_score)
    positive_text = ", ".join(positive_phrases) if positive_phrases else "none detected"
    negative_text = ", ".join(negative_phrases) if negative_phrases else "none detected"
    if positive_phrases and negative_phrases:
        decision_text = (
            f"{classification} classification at score {final_score}. Positive evidence: "
            f"{positive_text}. Negative evidence: {negative_text}; these signals reduce "
            "the score."
        )
    elif positive_phrases:
        decision_text = (
            f"{classification} classification at score {final_score}. Positive evidence: "
            f"{positive_text}. Negative evidence: none detected."
        )
    elif negative_phrases:
        decision_text = (
            f"{classification} classification at score {final_score}. Positive evidence: "
            f"none detected. Negative evidence: {negative_text}."
        )
    else:
        decision_text = (
            f"{classification} classification at score {final_score}. Positive evidence: "
            "none detected. Negative evidence: none detected. No configured topic phrase "
            "matched, so the score relies on the baseline and geography rules."
        )
    if source == "crawl_failed":
        failure = (
            final_result.get("failure_reason")
            or final_result.get("reason")
            or "failure detail not retained"
        )
        decision_text += f" Crawling failed ({failure}); the URL-only score was retained."
    elif source == "crawl" and content_result is not None:
        decision_text += " Extracted page text also contributed to the final score."
    elif source == "crawl":
        decision_text += " The saved crawl score has no retained text breakdown."

    if url_result is None:
        original_score: int | str = ""
        decision_text = "No URL score evidence is available for this row."
    else:
        original_score = url_score

    contributions = {
        "url": url_breakdown,
        "crawled_content": content_breakdown,
        "final": final_breakdown,
    }
    return {
        "dataset": dataset,
        "row_index": row_index,
        "url": url,
        "original_url_score": original_score,
        "final_score": final_score,
        "classification": classification,
        "positive_signals": _json(positive_signals),
        "negative_signals": _json(negative_signals),
        "signal_contributions": _json(contributions),
        "domain": parsed.get("domain") or "",
        "path": parsed.get("path") or "",
        "evidence_source": source,
        "confidence_level": confidence["confidence_level"],
        "confidence_reasons": _json(confidence["confidence_reasons"]),
        "explanation": decision_text,
    }


def write_explanation_sidecar(
    records: list[dict[str, Any]], destination: str | Path
) -> Path:
    """Write one dataset's detail rows without changing its scored CSV schema."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(records, columns=EXPLANATION_COLUMNS)
    frame.to_csv(path, index=False, encoding="utf-8")
    logger.info("Saved %d explanation rows to %s", len(frame), path)
    return path
