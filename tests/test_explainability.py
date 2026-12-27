"""Regression tests for genuine score breakdowns and evidence strength."""

import json

import pytest

from src.explainability import (
    EXPLANATION_COLUMNS,
    assess_evidence_strength,
    build_explanation_record,
    write_explanation_sidecar,
)
from src.relevance_scorer import combine_url_and_content_scores, score_content_text, score_url


def test_score_breakdown_uses_actual_positive_negative_and_geography_contributions():
    url = "example.com/home-buying/mortgage/recipes"
    scored = score_url(url)
    record = build_explanation_record(
        "matches", 1, url, scored,
        {"relevance_score": scored["relevance_score"], "scored_from": "url"},
    )
    detail = json.loads(record["signal_contributions"])
    url_detail = detail["url"]

    assert scored["relevance_score"] == 54
    assert url_detail["base_score"] == 20
    assert url_detail["positive_contributions"] == {
        "home buying and selling": 32,
        "mortgages and financing": 25,
    }
    assert url_detail["negative_deductions"] == {"recipes and cooking": 28}
    assert url_detail["corroboration_bonus"] == 5
    assert url_detail["raw_score_before_clamping"] == 54
    assert url_detail["final_score"] == scored["relevance_score"]
    assert record["original_url_score"] == 54
    assert record["final_score"] == 54
    assert record["classification"] == "Needs review"


def test_breakdown_records_the_existing_information_and_geography_caps():
    url = "example.com/home-buying/mortgage-pre-approval"
    scored = score_url(url)
    record = build_explanation_record(
        "misses", 2, url, scored,
        {"relevance_score": scored["relevance_score"], "scored_from": "url"},
    )
    detail = json.loads(record["signal_contributions"])["url"]

    assert scored["relevance_score"] == 69
    assert detail["maximum_score_cap"] == 69
    assert "geography is uncertain" in detail["cap_reasons"]


def test_explanation_has_real_positive_and_negative_phrase_evidence():
    url = "example.com/home-buying/mortgage/recipes"
    scored = score_url(url)
    record = build_explanation_record(
        "matches", 3, url, scored,
        {"relevance_score": scored["relevance_score"], "scored_from": "url"},
    )
    positive = json.loads(record["positive_signals"])
    negative = json.loads(record["negative_signals"])

    assert "home buying" in positive["url"]["home buying and selling"]
    assert "mortgage" in positive["url"]["mortgages and financing"]
    assert "recipes" in negative["url"]["recipes and cooking"]
    assert "Positive evidence: home buying and selling: home buying" in record["explanation"]
    assert "Negative evidence: recipes and cooking: recipes" in record["explanation"]
    assert "these signals reduce the score" in record["explanation"]


def test_confidence_levels_reflect_url_evidence_quality_not_relevance_probability():
    high_url = "builder.us/home-buying/new-construction/mortgage-preapproval/texas"
    high_score = score_url(high_url)
    high = assess_evidence_strength(high_url, high_score, "url")

    medium_url = "example.com/home-design/kitchen-remodel/texas"
    medium_score = score_url(medium_url)
    medium = assess_evidence_strength(medium_url, medium_score, "url")

    low_url = "example.com/article/8823491"
    low_score = score_url(low_url)
    low = assess_evidence_strength(low_url, low_score, "url")

    assert high["confidence_level"] == "High"
    assert medium["confidence_level"] == "Medium"
    assert low["confidence_level"] == "Low"
    assert all("not a probability" in reason for reason in [high["confidence_reasons"][-1]])
    assert any("distinct meaningful tokens" in reason for reason in low["confidence_reasons"])


def test_conflicting_signals_reduce_evidence_strength_and_are_explained():
    url = "example.com/home-buying/mortgage/recipes"
    score = score_url(url)
    confidence = assess_evidence_strength(url, score, "url")
    record = build_explanation_record(
        "matches", 4, url, score,
        {"relevance_score": score["relevance_score"], "scored_from": "url"},
    )

    assert confidence["confidence_level"] == "Low"
    assert any("conflicts" in reason for reason in confidence["confidence_reasons"])
    assert "Positive evidence:" in record["explanation"]
    assert "Negative evidence:" in record["explanation"]


def test_crawl_failure_lowers_evidence_strength_and_preserves_url_evidence():
    url = "builder.us/home-buying/new-construction/mortgage-preapproval/texas"
    score = score_url(url)
    url_confidence = assess_evidence_strength(url, score, "url")
    failed_result = {
        "final_score": score["relevance_score"],
        "scored_from": "crawl_failed",
        "failure_reason": "robots_unavailable",
    }
    failed_confidence = assess_evidence_strength(
        url, score, "crawl_failed", failed_result
    )
    record = build_explanation_record("misses", 5, url, score, failed_result)

    assert failed_confidence["confidence_level"] != "High"
    assert failed_confidence["evidence_strength_points"] < url_confidence["evidence_strength_points"]
    assert record["original_url_score"] == score["relevance_score"]
    assert record["final_score"] == score["relevance_score"]
    assert record["evidence_source"] == "crawl_failed"
    assert "URL-only score was retained" in record["explanation"]


def test_successful_crawl_breakdown_shows_url_and_content_components():
    url = "builder.us/home-buying/new-construction/texas"
    url_score = score_url(url)
    text = (
        "Texas home buyers can compare new construction floor plans and mortgage financing. "
        "A home buying guide explains townhome layouts, local communities, down payments, "
        "new home construction options, buyer questions, and neighborhood selection. "
    ) * 3
    extraction = {
        "text": text,
        "word_count": len(text.split()),
        "quality_score": 100,
        "sufficient": True,
        "reason": "ok",
    }
    content_score = score_content_text(text, domain="builder.us")
    combined = combine_url_and_content_scores(url_score, content_score)
    combined.update({"scored_from": "crawl", "extraction": extraction})
    record = build_explanation_record("misses", 6, url, url_score, combined)
    breakdown = json.loads(record["signal_contributions"])

    assert record["evidence_source"] == "crawl"
    assert breakdown["url"]["final_score"] == url_score["relevance_score"]
    assert breakdown["crawled_content"]["final_score"] == content_score["content_score"]
    assert breakdown["final"]["final_score"] == combined["relevance_score"]
    assert record["confidence_level"] == "High"
    assert "crawled_content" in json.loads(record["positive_signals"])


def test_sidecar_writer_preserves_the_declared_schema_and_unicode(tmp_path):
    url = "example.com/home-décor/kitchen-design"
    score = score_url(url)
    record = build_explanation_record(
        "matches", 1, url, score,
        {"relevance_score": score["relevance_score"], "scored_from": "url"},
    )
    path = write_explanation_sidecar([record], tmp_path / "match_explanations.csv")
    saved = path.read_text(encoding="utf-8")

    assert list(record) == EXPLANATION_COLUMNS
    assert "décor" in saved


def test_explainer_rejects_any_score_mismatch_instead_of_fabricating_a_breakdown():
    url = "builder.us/new-construction/townhomes-for-sale/texas"
    score = score_url(url)

    with pytest.raises(ValueError, match="differs|reconstruct"):
        build_explanation_record(
            "matches", 1, url, score,
            {"relevance_score": score["relevance_score"] - 1, "scored_from": "url"},
        )


@pytest.mark.parametrize(
    ("url", "expected_score"),
    [
        ("example.com/home-buying/mortgage/recipes", 54),
        ("builder.example/new-construction/townhomes-for-sale/texas", 89),
        ("example.com/recipes/easy-dinner-ideas", 0),
        ("example.com/home-design/kitchen-remodel", 40),
        ("example.com/home-buying/mortgage-pre-approval", 69),
    ],
)
def test_baseline_scores_remain_unchanged(url, expected_score):
    assert score_url(url)["relevance_score"] == expected_score
