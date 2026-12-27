"""Tests for URL-only homebuilder relevance scoring."""

import pytest

from src.relevance_scorer import assign_score_band, score_url


def test_high_relevance_url_has_independent_buyer_and_finance_signals():
    result = score_url(
        "example.com/home-buying/first-time-home-buyer/mortgage-pre-approval/texas"
    )

    assert result["relevance_score"] >= 70
    assert result["score_band"] == "Relevant"
    assert "home buying and selling" in result["positive_topics"]
    assert "mortgages and financing" in result["positive_topics"]
    assert "purchase timeline" in result["reason"]


def test_new_construction_and_for_sale_signals_are_relevant():
    result = score_url("builder.example/new-construction/townhomes-for-sale/texas")

    assert result["relevance_score"] >= 70
    assert result["score_band"] == "Relevant"
    assert "U.S." in result["geography_status"]


def test_clearly_irrelevant_recipe_content_scores_low():
    result = score_url("example.com/recipes/easy-dinner-ideas")

    assert result["relevance_score"] < 40
    assert result["score_band"] == "Not relevant"
    assert "recipes and cooking" in result["negative_topics"]


def test_commercial_property_signal_reduces_score():
    result = score_url("example.com/commercial-real-estate/office-space")

    assert result["relevance_score"] < 40
    assert "commercial real estate" in result["negative_topics"]


def test_ambiguous_home_design_url_needs_review():
    result = score_url("example.com/home-design/kitchen-remodel")

    assert result["score_band"] == "Needs review"
    assert 40 <= result["relevance_score"] <= 69


def test_keyword_trap_positive_and_negative_signals_offset():
    result = score_url("example.com/mortgage/celebrity-gossip")

    assert result["score_band"] != "Relevant"
    assert "mortgages and financing" in result["positive_topics"]
    assert "celebrity news" in result["negative_topics"]


def test_mixed_positive_and_negative_signals_produce_review_score():
    result = score_url("example.com/home-buying/mortgage/recipes")

    assert result["score_band"] == "Needs review"
    assert "home buying and selling" in result["positive_topics"]
    assert "mortgages and financing" in result["positive_topics"]
    assert "recipes and cooking" in result["negative_topics"]


def test_accented_words_match_without_losing_parser_token():
    result = score_url("example.com/home-décor/kitchen-design")

    assert result["score_band"] == "Needs review"
    assert "home design and renovation" in result["positive_topics"]
    assert "décor" in result["extracted_tokens"]


def test_meaningful_numeric_term_is_preserved_and_obvious_id_is_removed():
    result = score_url("example.com/floor-plans/4-bedroom/123456789")

    assert "4" in result["extracted_tokens"]
    assert "bedroom" in result["extracted_tokens"]
    assert "123456789" not in result["extracted_tokens"]


def test_strong_topic_signals_without_geography_are_capped_for_review():
    result = score_url("example.com/home-buying/mortgage-pre-approval")

    assert "Uncertain" in result["geography_status"]
    assert result["score_band"] == "Needs review"
    assert result["relevance_score"] == 69


def test_non_us_country_code_is_flagged_without_claiming_audience_location():
    result = score_url("builder.ca/new-construction/townhomes-for-sale")

    assert "non-U.S." in result["geography_status"]
    assert result["score_band"] == "Needs review"


def test_us_domain_is_an_explicit_but_unverified_signal():
    result = score_url("builder.us/new-construction/townhomes-for-sale")

    assert "U.S. URL signal" in result["geography_status"]
    assert "not verified" in result["geography_status"]


def test_one_positive_topic_group_cannot_reach_relevant_band():
    result = score_url("mortgage.example/mortgage/mortgage-rates/mortgage-guide")

    assert result["score_band"] == "Needs review"
    assert result["positive_topics"].count("mortgages and financing") == 1


def test_score_band_rejects_values_outside_supported_range():
    with pytest.raises(ValueError, match="integer between 0 and 100"):
        assign_score_band(101)

