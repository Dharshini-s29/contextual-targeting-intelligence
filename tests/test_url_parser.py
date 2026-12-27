"""Unit tests for URL parsing and topic-token extraction."""

import pytest

from src.url_parser import preprocess_url


def test_normal_url_keeps_meaningful_domain_and_path_words():
    result = preprocess_url("example.com/real-estate/2026/11/first-home")

    assert result["domain"] == "example.com"
    assert result["path"] == "/real-estate/2026/11/first-home"
    assert result["extracted_tokens"] == ["real", "estate", "first", "home"]
    assert result["meaningful_token_count"] == 4
    assert result["url_information_sufficient"] is True


def test_numeric_ids_and_dates_are_removed_but_topic_words_remain():
    result = preprocess_url(
        "https://homes.example/real-estate/2026/11/25/first-home/a29575988"
    )

    assert result["extracted_tokens"] == ["homes", "real", "estate", "first", "home"]


def test_hash_segments_are_removed():
    result = preprocess_url("https://news.example/story/real-life/deadbeefcafebabefeed123456789abc")

    assert "deadbeefcafebabefeed123456789abc" not in result["extracted_tokens"]
    assert "story" in result["extracted_tokens"]
    assert "real" in result["extracted_tokens"]
    assert "life" in result["extracted_tokens"]


def test_file_extension_and_tracking_noise_are_removed():
    result = preprocess_url(
        "https://garden.example/growing/rare-flowers-guide.pdf/utm_source/newsletter?fbclid=abc"
    )

    assert result["extracted_tokens"] == ["garden", "growing", "rare", "flowers", "guide"]
    assert "pdf" not in result["extracted_tokens"]
    assert "utm" not in result["extracted_tokens"]
    assert "newsletter" not in result["extracted_tokens"]


def test_uncommon_domain_and_article_terms_are_preserved():
    result = preprocess_url("https://xylophonic.example/quokka-conservation")

    assert "xylophonic" in result["extracted_tokens"]
    assert "quokka" in result["extracted_tokens"]
    assert "conservation" in result["extracted_tokens"]


def test_one_meaningful_word_is_not_enough_under_the_documented_heuristic():
    result = preprocess_url("https://example.com/gardening")

    assert result["extracted_tokens"] == ["gardening"]
    assert result["url_information_sufficient"] is False


def test_abbreviation_expansion_adds_common_meaningful_terms():
    result = preprocess_url("https://example.com/diy/hvac")

    assert result["extracted_tokens"] == ["do", "it", "yourself", "heating", "ventilation", "air", "conditioning"]
    assert result["url_information_sufficient"] is True


def test_non_string_input_raises_a_clear_error():
    with pytest.raises(TypeError, match="url must be a string"):
        preprocess_url(None)

def test_unicode_topic_words_are_preserved():
    from src.url_parser import preprocess_url

    result = preprocess_url("example.com/home-décor/küche")

    assert "décor" in result["extracted_tokens"]
    assert "küche" in result["extracted_tokens"]


def test_meaningful_house_numbers_are_kept_but_dates_and_ids_are_removed():
    from src.url_parser import preprocess_url

    result = preprocess_url(
        "example.com/4-bedroom/1200-sq-ft/2026/11/123456789"
    )

    assert "4" in result["extracted_tokens"]
    assert "1200" in result["extracted_tokens"]
    assert "bedroom" in result["extracted_tokens"]
    assert "2026" not in result["extracted_tokens"]
    assert "11" not in result["extracted_tokens"]
    assert "123456789" not in result["extracted_tokens"]

