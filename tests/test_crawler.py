"""Mocked tests for selective crawling, extraction, and caching."""

from __future__ import annotations

import requests

from src.cache_manager import CacheManager, normalize_cache_url
from src.content_extractor import extract_main_content
from src.crawler import (
    CrawlSettings,
    DomainRateLimiter,
    PilotSelectionSettings,
    SelectiveCrawler,
    classify_geography,
    decide_crawl,
    select_pilot_indices,
)
from src.relevance_scorer import score_url


class FakeResponse:
    def __init__(self, status_code=200, body=b"", headers=None):
        self.status_code = status_code
        self._body = body.encode("utf-8") if isinstance(body, str) else body
        self.headers = headers or {"Content-Type": "text/html; charset=utf-8"}
        self.encoding = "utf-8"
        self.closed = False

    def iter_content(self, chunk_size=65536):
        for start in range(0, len(self._body), chunk_size):
            yield self._body[start:start + chunk_size]

    def close(self):
        self.closed = True


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


ROBOTS_ALLOW = FakeResponse(
    200, "User-agent: *\nAllow: /\n", {"Content-Type": "text/plain"}
)
LONG_ARTICLE = """
<html><head><title>Texas home buying and mortgage guide</title></head>
<body><header>Global site navigation</header><nav>Home News Contact</nav>
<main><article><h1>Texas home buying and mortgage guide</h1>
<h2>Review new home floor plans</h2>
<p>People planning to buy a home can compare new construction townhomes, floor plans,
local neighborhoods, mortgage financing, down payments, and home buying costs. This
article explains how buyers can prepare a budget, compare builders, and learn about
Texas communities before choosing a newly built single family home. The information
covers financing questions, local housing options, construction timelines, and practical
steps for evaluating a home purchase. These details describe topics and do not predict
when any individual reader will buy a home.</p></article>
<div class="advertisement"><section><p>Nested ad text</p></section>Buy these unrelated products</div><div id="cookie-consent">Cookie banner</div><div class="related-items">Unrelated recommendations</div><script>hidden script text</script><style>hidden style text</style>
<footer>Privacy and site links</footer></body></html>
"""


def settings(**overrides):
    values = {
        "minimum_content_words": 10,
        "minimum_seconds_per_domain": 0,
        "maximum_response_bytes": 100_000,
    }
    values.update(overrides)
    return CrawlSettings(**values)


def test_decision_selects_insufficient_opaque_conflicting_and_uncertain_urls():
    insufficient = decide_crawl("example.com")
    opaque = decide_crawl("example.com/article/8823491")
    conflict = decide_crawl("example.com/kitchen-recipes")
    uncertain = decide_crawl("example.com/home-buying/mortgage-preapproval")

    assert insufficient["should_crawl"] is True
    assert opaque["should_crawl"] is True
    assert "opaque" in opaque["reason"]
    assert conflict["should_crawl"] is True
    assert "conflict" in conflict["reason"]
    assert uncertain["should_crawl"] is True


def test_high_confidence_url_is_skipped_with_a_reason():
    decision = decide_crawl("builder.us/new-construction/townhomes-for-sale/texas")

    assert decision["should_crawl"] is False
    assert "Skipped:" in decision["reason"]


def test_geography_classifier_covers_all_four_categories():
    assert classify_geography("U.S. URL signal; audience location is not verified") == "explicitly_us"
    assert classify_geography("Possible non-U.S. location signal from .ca domain") == "explicitly_non_us"
    assert classify_geography("Uncertain; no explicit U.S. URL signal found") == "unknown"
    assert classify_geography("Mixed URL geography signals (U.S. text and .ca domain)") == "mixed_or_conflicting"


def test_explicit_non_us_url_is_excluded_without_us_audience_evidence():
    decision = decide_crawl("https://homes.example.ca/buying-a-home/guide")

    assert decision["geography_category"] == "explicitly_non_us"
    assert decision["eligible_for_pilot"] is False
    assert decision["should_crawl"] is False


def test_us_non_us_geography_conflict_remains_eligible_for_review():
    decision = decide_crawl("https://homes.example.ca/texas/new-construction/townhomes")

    assert decision["geography_category"] == "mixed_or_conflicting"
    assert decision["eligible_for_pilot"] is True
    assert "mixed U.S. and non-U.S." in decision["reason"]


def test_unknown_geography_alone_is_low_priority_not_direct_crawl():
    decision = decide_crawl(
        "https://example.com/editorial/long-form/interview/market-report",
        {
            "relevance_score": 15,
            "positive_topics": [],
            "negative_topics": [],
            "geography_status": "Uncertain; no explicit U.S. URL signal found",
        },
    )

    assert decision["geography_category"] == "unknown"
    assert decision["priority"] == "low"
    assert decision["eligible_for_pilot"] is True
    assert decision["should_crawl"] is False


def test_pilot_quotas_prioritize_high_priority_and_cap_domain_and_section():
    urls = [
        "alpha.example/homes/one",
        "alpha.example/homes/two",
        "alpha.example/mortgages/three",
        "beta.example/homes/four",
        "gamma.example/homes/five",
    ]
    decisions = [
        {"eligible_for_pilot": True, "priority": "low"},
        {"eligible_for_pilot": True, "priority": "high"},
        {"eligible_for_pilot": True, "priority": "medium"},
        {"eligible_for_pilot": True, "priority": "high"},
        {"eligible_for_pilot": True, "priority": "low"},
    ]

    selected = select_pilot_indices(
        urls,
        [100, 1, 50, 20, 10],
        decisions,
        PilotSelectionSettings(maximum_urls=3, maximum_per_domain=2, maximum_per_domain_section=1),
    )

    assert selected == {1, 2, 3}


def test_geography_only_unknown_candidates_obey_pilot_limit():
    urls = [f"https://example{i}.com/editorial/long-form/interview" for i in range(4)]
    decisions = [
        {"eligible_for_pilot": True, "priority": "low"} for _ in urls
    ]

    selected = select_pilot_indices(
        urls, [4, 3, 2, 1], decisions,
        PilotSelectionSettings(maximum_urls=2, maximum_per_domain=10, maximum_per_domain_section=10),
    )

    assert selected == {0, 1}


def test_cache_url_normalization_preserves_path_and_query_meaning():
    assert normalize_cache_url("HTTP://EXAMPLE.COM:80/a?x=1#section") == (
        "http://example.com/a?x=1"
    )
    assert normalize_cache_url("example.com/a?x=1&x=2") == (
        "https://example.com/a?x=1&x=2"
    )


def test_cache_hits_and_expiration():
    current_time = [100.0]
    cache = CacheManager(ttl_seconds=5, clock=lambda: current_time[0])
    cache.put_success("https://EXAMPLE.com/path", {"text": "cached"})

    assert cache.get("https://example.com/path#ignored").payload["text"] == "cached"
    current_time[0] = 106.0
    assert cache.get("https://example.com/path") is None


def test_cache_records_failure_reason():
    cache = CacheManager(ttl_seconds=30)
    cache.put_failure("https://example.com/a", "robots_unavailable_http_503")

    entry = cache.get("https://example.com/a")

    assert entry.status == "failure"
    assert entry.failure_reason == "robots_unavailable_http_503"
    assert entry.payload["failure_reason"] == "robots_unavailable_http_503"


def test_domain_rate_limiter_waits_one_second_per_domain():
    current_time = [0.0]
    sleeps = []

    def sleep_for(seconds):
        sleeps.append(seconds)
        current_time[0] += seconds

    limiter = DomainRateLimiter(1.0, clock=lambda: current_time[0], sleep=sleep_for)
    assert limiter.wait("example.com") == 0
    assert limiter.wait("example.com") == 1
    assert limiter.wait("other.example") == 0
    assert sleeps == [1]


def test_extractor_keeps_article_text_and_removes_page_chrome():
    result = extract_main_content(LONG_ARTICLE, minimum_words=20)

    assert result["sufficient"] is True
    assert "Texas home buying" in result["text"]
    assert "Global site navigation" not in result["text"]
    assert "unrelated products" not in result["text"]
    assert "Privacy and site links" not in result["text"]
    assert "Cookie banner" not in result["text"]
    assert "Unrelated recommendations" not in result["text"]
    assert "hidden script text" not in result["text"]
    assert "hidden style text" not in result["text"]
    assert result["quality_score"] == 100


def test_extractor_handles_empty_and_malformed_html():
    empty = extract_main_content("", minimum_words=5)
    malformed = extract_main_content("<main><h1>Open homes", minimum_words=1)

    assert empty["sufficient"] is False
    assert empty["reason"] == "empty_html"
    assert malformed["sufficient"] is True
    assert "Open homes" in malformed["text"]


def test_javascript_only_page_is_marked_insufficient():
    result = extract_main_content(
        "<html><script>document.write('content')</script><div id='app'></div></html>",
        minimum_words=20,
    )

    assert result["sufficient"] is False
    assert result["reason"] == "javascript_only_or_rendered_content_missing"


def test_robots_disallowed_path_is_not_fetched():
    session = FakeSession([
        FakeResponse(200, "User-agent: *\nDisallow: /private\n", {"Content-Type": "text/plain"}),
        FakeResponse(200, LONG_ARTICLE),
    ])
    crawler = SelectiveCrawler(settings=settings(), session=session, contact="mentor@example.test")
    result = crawler.crawl("https://example.com/private/article/8823491")

    assert result["scored_from"] == "crawl_failed"
    assert result["failure_reason"] == "robots_disallowed"
    assert result["final_score"] == result["url_only_score"]
    assert len(session.calls) == 1
    assert crawler.stats.as_dict()["robots_disallowed_urls"] == [result["original_url"]]


def test_unavailable_robots_fails_closed_and_records_failure():
    session = FakeSession([FakeResponse(503, "temporarily unavailable", {"Content-Type": "text/plain"})])
    crawler = SelectiveCrawler(settings=settings(), session=session)

    result = crawler.crawl("https://example.com/article/8823491")

    assert result["scored_from"] == "crawl_failed"
    assert result["failure_reason"] == "robots_unavailable_http_503"
    assert result["final_score"] == result["url_only_score"]
    assert len(session.calls) == 1


def test_successful_fetch_rescores_and_second_call_uses_cache():
    session = FakeSession([ROBOTS_ALLOW, FakeResponse(200, LONG_ARTICLE)])
    crawler = SelectiveCrawler(settings=settings(), session=session, contact="mentor@example.test")
    url = "https://example.com/article/8823491"
    first = crawler.crawl(url)
    second = crawler.crawl(url)

    assert first["scored_from"] == "crawl"
    assert first["url_only_score"] != first["content_score"]
    assert first["final_score"] == first["relevance_score"]
    assert first["extraction"]["sufficient"] is True
    assert "mentor@example.test" in session.calls[1][1]["headers"]["User-Agent"]
    assert session.calls[1][1]["timeout"] == (3.05, 10.0)
    assert session.calls[1][1]["allow_redirects"] is False
    assert second["cache_hit"] is True
    assert len(session.calls) == 2
    assert crawler.stats.as_dict()["cache_hits"] == 1
    assert crawler.stats.as_dict()["urls_rescored"] == 1


def test_http_error_preserves_original_url_score():
    session = FakeSession([ROBOTS_ALLOW, FakeResponse(404, "not found")])
    crawler = SelectiveCrawler(settings=settings(), session=session)
    url = "https://example.com/article/8823491"
    expected = score_url(url)["relevance_score"]

    result = crawler.crawl(url)

    assert result["scored_from"] == "crawl_failed"
    assert result["failure_reason"] == "http_error_404"
    assert result["final_score"] == expected
    assert result["http_status_code"] == 404
    assert crawler.stats.as_dict()["http_status_codes"]["404"] == 1


def test_timeout_preserves_url_score_and_is_cached():
    session = FakeSession([requests.Timeout("slow robots")])
    crawler = SelectiveCrawler(settings=settings(), session=session)
    url = "https://example.com/article/8823491"

    first = crawler.crawl(url)
    second = crawler.crawl(url)

    assert first["failure_reason"] == "robots_unavailable_timeout"
    assert first["scored_from"] == "crawl_failed"
    assert second["cache_hit"] is True
    assert len(session.calls) == 1


def test_blocked_paywall_unsupported_and_oversized_pages_fail_safely():
    cases = [
        (FakeResponse(403, "forbidden"), "blocked_page"),
        (FakeResponse(402, "payment required"), "paywall_or_payment_required"),
        (FakeResponse(200, "<p>paywall</p>"), "paywall_detected"),
        (FakeResponse(200, b"pdf bytes", {"Content-Type": "application/pdf"}), "unsupported_content_type"),
        (FakeResponse(200, b"x" * 1000), "response_too_large"),
    ]
    for page_response, expected_reason in cases:
        session = FakeSession([ROBOTS_ALLOW, page_response])
        crawler = SelectiveCrawler(settings=settings(maximum_response_bytes=500), session=session)
        result = crawler.crawl("https://example.com/article/8823491")
        assert result["scored_from"] == "crawl_failed"
        assert result["failure_reason"] == expected_reason


def test_empty_html_extraction_failure_does_not_overwrite_url_score():
    session = FakeSession([ROBOTS_ALLOW, FakeResponse(200, "<html><body></body></html>")])
    crawler = SelectiveCrawler(settings=settings(), session=session)
    url = "https://example.com/article/8823491"
    expected = score_url(url)["relevance_score"]

    result = crawler.crawl(url)

    assert result["failure_reason"] == "empty_html"
    assert result["final_score"] == expected
    assert result["scored_from"] == "crawl_failed"
    assert crawler.stats.as_dict()["extraction_failures"] == 1


def test_cross_host_redirect_is_rejected():
    session = FakeSession([
        ROBOTS_ALLOW,
        FakeResponse(302, b"", {"Location": "https://other.example/article/1"}),
    ])
    crawler = SelectiveCrawler(settings=settings(), session=session)

    result = crawler.crawl("https://example.com/article/8823491")

    assert result["failure_reason"].startswith("unsafe_redirect_destination")
    assert len(session.calls) == 2
    assert result["final_score"] == result["url_only_score"]


def test_redirect_within_same_host_is_followed():
    session = FakeSession([
        ROBOTS_ALLOW,
        FakeResponse(301, b"", {"Location": "/article/final"}),
        FakeResponse(200, LONG_ARTICLE),
    ])
    crawler = SelectiveCrawler(settings=settings(), session=session)

    result = crawler.crawl("https://example.com/article/8823491")

    assert result["crawl_status"] == "success"
    assert result["redirect_count"] == 1
    assert result["final_url"] == "https://example.com/article/final"
    assert len(session.calls) == 3


def test_skipped_high_confidence_url_does_not_make_requests():
    session = FakeSession([])
    crawler = SelectiveCrawler(settings=settings(), session=session)

    result = crawler.crawl("builder.us/new-construction/townhomes-for-sale/texas")

    assert result["scored_from"] == "url"
    assert result["crawl_status"] == "skipped"
    assert "Skipped:" in result["decision_reason"]
    assert session.calls == []


def test_page_timeout_is_recorded_and_keeps_url_score():
    session = FakeSession([ROBOTS_ALLOW, requests.Timeout("slow page")])
    crawler = SelectiveCrawler(settings=settings(), session=session)
    url = "https://example.com/article/8823491"
    expected = score_url(url)["relevance_score"]

    result = crawler.crawl(url)

    assert result["failure_reason"] == "timeout"
    assert result["final_score"] == expected
    assert result["scored_from"] == "crawl_failed"



def test_dead_link_is_recorded_without_dropping_url_score():
    session = FakeSession([ROBOTS_ALLOW, requests.ConnectionError("host not found")])
    crawler = SelectiveCrawler(settings=settings(), session=session)
    url = "https://example.com/article/8823491"
    expected = score_url(url)["relevance_score"]

    result = crawler.crawl(url)

    assert result["failure_reason"] == "dead_link_or_connection_error"
    assert result["final_score"] == expected
    assert result["scored_from"] == "crawl_failed"
