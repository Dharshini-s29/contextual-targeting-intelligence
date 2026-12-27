"""Robots-aware, rate-limited selective crawler with explicit crawl results."""

from __future__ import annotations

import ipaddress
import logging
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from urllib.parse import unquote, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import requests

from src.cache_manager import CacheManager, normalize_cache_url
from src.content_extractor import extract_main_content
from src.relevance_scorer import (
    combine_url_and_content_scores,
    score_content_text,
    score_url,
)
from src.url_parser import preprocess_url

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CrawlSettings:
    """All decision and fetch thresholds, kept together for easy adjustment."""

    minimum_meaningful_tokens: int = 2
    uncertain_score_min: int = 40
    uncertain_score_max: int = 69
    opaque_path_labels: frozenset[str] = frozenset(
        {"article", "story", "post", "content", "page", "entry", "item", "id"}
    )
    minimum_content_words: int = 40
    connect_timeout_seconds: float = 3.05
    read_timeout_seconds: float = 10.0
    maximum_response_bytes: int = 1_000_000
    maximum_redirects: int = 5
    minimum_seconds_per_domain: float = 1.0
    cache_ttl_seconds: float = 3600.0

    def __post_init__(self) -> None:
        if self.minimum_meaningful_tokens < 1:
            raise ValueError("minimum_meaningful_tokens must be at least 1")
        if not 0 <= self.uncertain_score_min <= self.uncertain_score_max <= 100:
            raise ValueError("uncertain score range must be within 0..100")
        if self.minimum_content_words < 1 or self.maximum_response_bytes < 1:
            raise ValueError("content and response size limits must be positive")
        if self.connect_timeout_seconds <= 0 or self.read_timeout_seconds <= 0:
            raise ValueError("request timeouts must be positive")
        if self.maximum_redirects < 0 or self.minimum_seconds_per_domain < 0:
            raise ValueError("redirect and rate limits must be zero or greater")


@dataclass(frozen=True)
class PilotSelectionSettings:
    """Maximum pilot size and diversity quotas for a single batch selection."""

    maximum_urls: int | None = 100
    maximum_per_domain: int | None = 10
    maximum_per_domain_section: int | None = 5

    def __post_init__(self) -> None:
        for name, value in (
            ("maximum_urls", self.maximum_urls),
            ("maximum_per_domain", self.maximum_per_domain),
            ("maximum_per_domain_section", self.maximum_per_domain_section),
        ):
            if value is not None and value < 0:
                raise ValueError(f"{name} must be zero or greater")


def classify_geography(geography_status: str) -> str:
    """Map scorer geography wording into four crawl-policy categories."""
    status = geography_status.casefold()
    if "mixed url geography" in status:
        return "mixed_or_conflicting"
    if "non-u.s." in status:
        return "explicitly_non_us"
    if status.startswith("u.s. url signal"):
        return "explicitly_us"
    return "unknown"


def _pilot_domain_section(url: str) -> tuple[str, str]:
    """Return the parsed domain and first descriptive section for quotas."""
    parsed = preprocess_url(url)
    domain = str(parsed.get("domain") or "(unknown domain)").casefold()
    path = str(parsed.get("path") or "")
    generic = {"article", "story", "post", "content", "page", "entry", "item", "id"}
    for raw in path.split("/"):
        segment = unquote(raw).strip().casefold()
        if not segment or segment in generic or segment.isdigit():
            continue
        if re.fullmatch(r"20\d{2}", segment):
            continue
        return domain, segment
    return domain, "(root)"


def select_pilot_indices(
    urls: list[str],
    sampled_counts: list[int],
    decisions: list[dict[str, object]],
    settings: PilotSelectionSettings | None = None,
) -> set[int]:
    """Select eligible URLs by priority, traffic, then domain/section quotas."""
    config = settings or PilotSelectionSettings()
    if not (len(urls) == len(sampled_counts) == len(decisions)):
        raise ValueError("URLs, sampled counts, and crawl decisions must have equal lengths")
    priorities = {"high": 0, "medium": 1, "low": 2}
    candidates = [
        index for index, decision in enumerate(decisions)
        if bool(decision.get("eligible_for_pilot", decision.get("should_crawl", False)))
    ]
    candidates.sort(key=lambda index: (
        priorities.get(str(decisions[index].get("priority", "medium")), 3),
        -max(0, int(sampled_counts[index])),
        index,
    ))
    selected: set[int] = set()
    per_domain: Counter[str] = Counter()
    per_domain_section: Counter[tuple[str, str]] = Counter()
    for index in candidates:
        if config.maximum_urls is not None and len(selected) >= config.maximum_urls:
            break
        domain, section = _pilot_domain_section(urls[index])
        section_key = (domain, section)
        if config.maximum_per_domain is not None and per_domain[domain] >= config.maximum_per_domain:
            continue
        if (config.maximum_per_domain_section is not None
                and per_domain_section[section_key] >= config.maximum_per_domain_section):
            continue
        selected.add(index)
        per_domain[domain] += 1
        per_domain_section[section_key] += 1
    return selected


@dataclass
class CrawlStats:
    """Counters and URL lists for every decision made by one crawler instance."""

    considered_urls: list[str] = field(default_factory=list)
    selected_urls: list[str] = field(default_factory=list)
    skipped_urls: list[str] = field(default_factory=list)
    successful_urls: list[str] = field(default_factory=list)
    failed_urls: list[str] = field(default_factory=list)
    blocked_urls: list[str] = field(default_factory=list)
    robots_disallowed_urls: list[str] = field(default_factory=list)
    crawl_reason_counts: Counter[str] = field(default_factory=Counter)
    skip_reason_counts: Counter[str] = field(default_factory=Counter)
    failure_reason_counts: Counter[str] = field(default_factory=Counter)
    http_status_counts: Counter[str] = field(default_factory=Counter)
    cache_hits: int = 0
    extraction_failures: int = 0
    urls_rescored: int = 0

    def as_dict(self) -> dict[str, object]:
        """Return a serializable snapshot suitable for a report or JSON output."""
        return {
            "total_urls_considered": len(self.considered_urls),
            "urls_selected_for_crawling": len(self.selected_urls),
            "successfully_crawled_urls": len(self.successful_urls),
            "failed_crawl_attempts": len(self.failed_urls),
            "blocked_crawl_attempts": len(self.blocked_urls),
            "urls_skipped": len(self.skipped_urls),
            "selected_urls": list(self.selected_urls),
            "successful_urls": list(self.successful_urls),
            "failed_urls": list(self.failed_urls),
            "blocked_urls": list(self.blocked_urls),
            "skipped_urls": list(self.skipped_urls),
            "robots_disallowed_urls": list(self.robots_disallowed_urls),
            "crawl_reasons": dict(self.crawl_reason_counts),
            "skip_reasons": dict(self.skip_reason_counts),
            "failure_reasons": dict(self.failure_reason_counts),
            "http_status_codes": dict(self.http_status_counts),
            "cache_hits": self.cache_hits,
            "extraction_failures": self.extraction_failures,
            "urls_rescored": self.urls_rescored,
        }


class DomainRateLimiter:
    """Wait between requests to the same hostname; different hosts are independent."""

    def __init__(self, interval_seconds: float = 1.0, clock=time.monotonic, sleep=time.sleep):
        if interval_seconds < 0:
            raise ValueError("interval_seconds must be zero or greater")
        self.interval_seconds = interval_seconds
        self._clock = clock
        self._sleep = sleep
        self._last_request: dict[str, float] = {}

    def wait(self, domain: str) -> float:
        """Wait as needed and return the number of seconds slept."""
        key = domain.casefold()
        now = self._clock()
        last = self._last_request.get(key)
        delay = 0.0 if last is None else max(0.0, self.interval_seconds - (now - last))
        if delay:
            self._sleep(delay)
        self._last_request[key] = self._clock()
        return delay


def _is_opaque_path(path: str, markers: frozenset[str]) -> bool:
    """Recognize generic article routes paired with IDs or no descriptive slug."""
    segments = [segment.casefold() for segment in path.split("/") if segment]
    for index, segment in enumerate(segments):
        if segment not in markers:
            continue
        tail = segments[index + 1:]
        if not tail or any(
            part.isdigit() or re.fullmatch(r"[0-9a-f]{8,}", part) for part in tail
        ):
            return True
    return bool(segments and all(part.isdigit() for part in segments))


def decide_crawl(
    url: str,
    url_result: dict[str, object] | None = None,
    settings: CrawlSettings | None = None,
) -> dict[str, object]:
    """Separate crawl eligibility, priority, and direct-crawl decision.

    Unknown geography alone is eligible only for lower-priority pilot sampling.
    Explicit non-U.S. geography is excluded unless the scorer reports mixed
    geography evidence, which is handled as a separate category.
    """
    config = settings or CrawlSettings()
    parsed = preprocess_url(url)
    score_result = url_result or score_url(url)
    raw_tokens = parsed.get("extracted_tokens", [])
    tokens = raw_tokens if isinstance(raw_tokens, list) else []
    distinct_count = len(set(tokens))
    score = int(score_result.get("relevance_score", 0))
    positives = score_result.get("positive_topics", [])
    negatives = score_result.get("negative_topics", [])
    positive_topics = positives if isinstance(positives, list) else []
    negative_topics = negatives if isinstance(negatives, list) else []

    reasons: list[str] = []
    insufficient_tokens = (
        not parsed.get("url_information_sufficient")
        or distinct_count < config.minimum_meaningful_tokens
    )
    uncertain_score = config.uncertain_score_min <= score <= config.uncertain_score_max
    opaque_path = _is_opaque_path(str(parsed.get("path", "")), config.opaque_path_labels)
    topic_conflict = bool(positive_topics and negative_topics)
    if insufficient_tokens:
        reasons.append(f"only {distinct_count} distinct meaningful URL tokens")
    if uncertain_score:
        reasons.append(f"URL score {score} is in the uncertain score range")
    if opaque_path:
        reasons.append("path is opaque or uses a generic article route with an ID")
    if topic_conflict:
        reasons.append("positive and negative topic indicators conflict")

    geography_status = str(score_result.get("geography_status", "Uncertain"))
    geography_category = classify_geography(geography_status)
    if geography_category == "explicitly_non_us":
        reason = (
            "Skipped because the URL has an explicit non-U.S. geography signal and "
            "no mixed U.S. audience evidence. " + "; ".join(reasons)
        ).rstrip(" ;")
        return {
            "url": url, "should_crawl": False, "eligible_for_pilot": False,
            "priority": "none", "reason": reason, "reasons": reasons,
            "url_score": score, "url_score_result": score_result,
            "meaningful_token_count": parsed.get("meaningful_token_count", 0),
            "geography_status": geography_status,
            "geography_category": geography_category,
        }

    if geography_category == "mixed_or_conflicting":
        reasons.append("URL has mixed U.S. and non-U.S. geography signals")
    elif geography_category == "unknown":
        reasons.append("geography is unknown; this is a lower-priority sampling signal only")

    if insufficient_tokens or opaque_path or topic_conflict:
        priority = "high"
    elif uncertain_score or (geography_category == "mixed_or_conflicting" and positive_topics):
        priority = "medium"
    elif geography_category in {"unknown", "mixed_or_conflicting"}:
        priority = "low"
    else:
        priority = "none"

    eligible = priority != "none"
    direct_crawl = priority in {"high", "medium"}
    if direct_crawl:
        reason = f"Eligible for crawling at {priority} priority because " + "; ".join(reasons) + "."
    elif priority == "low":
        reason = "Eligible only for lower-priority pilot sampling because " + "; ".join(reasons) + "."
    else:
        reason = (
            f"Skipped: URL-only score {score} is outside the uncertain range, has "
            f"{distinct_count} distinct tokens, no conflicting topics, no opaque route, "
            f"and geography category is {geography_category}."
        )
    return {
        "url": url,
        "should_crawl": direct_crawl,
        "eligible_for_pilot": eligible,
        "priority": priority,
        "reason": reason,
        "reasons": reasons,
        "url_score": score,
        "url_score_result": score_result,
        "meaningful_token_count": parsed.get("meaningful_token_count", 0),
        "geography_status": geography_status,
        "geography_category": geography_category,
    }


def _validate_http_url(url: str, expected_hostname: str | None = None) -> str:
    """Validate an HTTP(S) URL and reject local addresses and cross-host redirects."""
    normalized = normalize_cache_url(url)
    parts = urlsplit(normalized)
    hostname = (parts.hostname or "").casefold()
    if parts.scheme not in {"http", "https"} or not hostname:
        raise ValueError("only absolute HTTP and HTTPS URLs are allowed")
    if hostname == "localhost" or hostname.endswith((".localhost", ".local", ".internal")):
        raise ValueError("local or internal destinations are not allowed")
    try:
        ip = ipaddress.ip_address(hostname)
    except ValueError:
        ip = None
    if ip is not None and not ip.is_global:
        raise ValueError("non-public IP destinations are not allowed")
    if expected_hostname and hostname != expected_hostname.casefold():
        raise ValueError("redirect destination changed hostname")
    return normalized


class SelectiveCrawler:
    """Fetch only uncertain URLs and retain every decision or failure."""

    def __init__(
        self,
        settings: CrawlSettings | None = None,
        session: requests.Session | None = None,
        cache: CacheManager | None = None,
        rate_limiter: DomainRateLimiter | None = None,
        contact: str | None = None,
    ) -> None:
        self.settings = settings or CrawlSettings()
        self.session = session or requests.Session()
        self.cache = cache or CacheManager(ttl_seconds=self.settings.cache_ttl_seconds)
        self.rate_limiter = rate_limiter or DomainRateLimiter(
            self.settings.minimum_seconds_per_domain
        )
        contact_value = contact or os.getenv("ATOMICADS_CRAWLER_CONTACT", "contact not configured")
        self.user_agent = f"AtomicAdsContextualFeedbackBot/1.0 (contact: {contact_value})"
        self.stats = CrawlStats()
        self._robots_by_origin: dict[str, tuple[RobotFileParser | None, str | None]] = {}

    def crawl(self, url: str, selected_for_pilot: bool = False) -> dict[str, object]:
        """Crawl high/medium candidates or a low-priority URL selected by a pilot."""
        url_result = score_url(url)
        decision = decide_crawl(url, url_result, self.settings)
        self.stats.considered_urls.append(url)
        can_crawl = bool(decision["should_crawl"]) or (
            bool(decision["eligible_for_pilot"]) and selected_for_pilot
        )
        if not can_crawl:
            self.stats.skipped_urls.append(url)
            self.stats.skip_reason_counts[str(decision["reason"])] += 1
            return self._url_only_result(url_result, decision)

        self.stats.selected_urls.append(url)
        for item in decision["reasons"]:
            self.stats.crawl_reason_counts[str(item)] += 1
        try:
            cached = self.cache.get(url)
        except ValueError as error:
            return self._failure_result(url_result, decision, f"invalid_url: {error}", cache=False)
        if cached is not None:
            self.stats.cache_hits += 1
            result = dict(cached.payload)
            result["cache_hit"] = True
            result["cached_at"] = cached.cached_at.isoformat()
            result["decision_reason"] = decision["reason"]
            return result

        fetched = self._fetch_page(url)
        if not fetched["success"]:
            return self._failure_result(
                url_result,
                decision,
                str(fetched["reason"]),
                http_status=fetched.get("http_status"),
                cache=True,
            )

        try:
            extraction = extract_main_content(
                str(fetched["html"]), minimum_words=self.settings.minimum_content_words
            )
        except Exception as error:
            logger.exception("Content extraction failed for %s", url)
            self.stats.extraction_failures += 1
            return self._failure_result(
                url_result, decision, f"extraction_error:{type(error).__name__}",
                http_status=fetched.get("http_status"),
                extra={"final_url": fetched.get("final_url")},
            )
        if not extraction["sufficient"]:
            self.stats.extraction_failures += 1
            return self._failure_result(
                url_result,
                decision,
                str(extraction["reason"]),
                http_status=fetched.get("http_status"),
                cache=True,
                extra={"extraction": extraction, "final_url": fetched.get("final_url")},
            )

        content_result = score_content_text(str(extraction["text"]), domain=url_result.get("domain"))
        combined = combine_url_and_content_scores(url_result, content_result)
        combined.update({
            "crawl_status": "success",
            "scored_from": "crawl",
            "decision_reason": decision["reason"],
            "final_url": fetched["final_url"],
            "http_status_code": fetched["http_status"],
            "redirect_count": fetched["redirect_count"],
            "content_type": fetched["content_type"],
            "extraction": extraction,
            "cache_hit": False,
            "final_score": combined["relevance_score"],
        })
        self.cache.put_success(url, combined)
        self.stats.successful_urls.append(url)
        self.stats.urls_rescored += 1
        return combined

    def crawl_many(self, urls) -> dict[str, object]:
        """Process a sequence in order and return each result plus cumulative stats."""
        results = [self.crawl(url) for url in urls]
        return {"results": results, "stats": self.stats.as_dict()}

    def _url_only_result(
        self, url_result: dict[str, object], decision: dict[str, object]
    ) -> dict[str, object]:
        return {
            "original_url": url_result["original_url"],
            "url_only_score": url_result["relevance_score"],
            "content_score": None,
            "score_difference": 0,
            "relevance_score": url_result["relevance_score"],
            "final_score": url_result["relevance_score"],
            "score_band": url_result["score_band"],
            "reason": url_result["reason"],
            "decision_reason": decision["reason"],
            "crawl_status": "skipped",
            "scored_from": "url",
            "cache_hit": False,
        }

    def _failure_result(
        self,
        url_result: dict[str, object],
        decision: dict[str, object],
        failure_reason: str,
        http_status: int | None = None,
        cache: bool = True,
        extra: dict[str, object] | None = None,
    ) -> dict[str, object]:
        url = str(url_result["original_url"])
        result: dict[str, object] = {
            "original_url": url,
            "url_only_score": url_result["relevance_score"],
            "content_score": None,
            "score_difference": 0,
            "relevance_score": url_result["relevance_score"],
            "final_score": url_result["relevance_score"],
            "score_band": url_result["score_band"],
            "url_only_reason": url_result["reason"],
            "reason": f"Crawling failed ({failure_reason}); retained the URL-only score.",
            "decision_reason": decision["reason"],
            "crawl_status": "failed",
            "failure_reason": failure_reason,
            "http_status_code": http_status,
            "scored_from": "crawl_failed",
            "cache_hit": False,
        }
        if extra:
            result.update(extra)
        self.stats.failed_urls.append(url)
        self.stats.failure_reason_counts[failure_reason] += 1
        if failure_reason in {
            "robots_disallowed", "blocked_page", "paywall_detected",
            "paywall_or_payment_required", "access_denied",
        }:
            self.stats.blocked_urls.append(url)
        if failure_reason == "robots_disallowed":
            self.stats.robots_disallowed_urls.append(url)
        if cache:
            try:
                self.cache.put_failure(url, failure_reason, result)
            except ValueError:
                logger.warning("Could not cache invalid URL %r", url)
        logger.info("Crawl failed for %s: %s", url, failure_reason)
        return result

    def _wait_for_domain(self, url: str) -> str:
        hostname = urlsplit(url).hostname or ""
        self.rate_limiter.wait(hostname)
        return hostname

    def _request_once(self, url: str):
        """Issue one bounded request without automatic redirect following."""
        self._wait_for_domain(url)
        try:
            response = self.session.get(
                url,
                headers={"User-Agent": self.user_agent},
                timeout=(self.settings.connect_timeout_seconds, self.settings.read_timeout_seconds),
                allow_redirects=False,
                stream=True,
            )
        except requests.Timeout:
            return None, "timeout"
        except requests.ConnectionError:
            return None, "dead_link_or_connection_error"
        except requests.RequestException as error:
            logger.warning("Request failed for %s: %s", url, error)
            return None, "request_error"
        status = int(response.status_code)
        self.stats.http_status_counts[str(status)] += 1
        return response, None

    def _read_limited_body(self, response) -> tuple[bytes | None, str | None]:
        """Read at most the configured byte limit from a streamed response."""
        body = bytearray()
        try:
            chunks = response.iter_content(chunk_size=65536)
            for chunk in chunks:
                if not chunk:
                    continue
                if len(body) + len(chunk) > self.settings.maximum_response_bytes:
                    return None, "response_too_large"
                body.extend(chunk)
        except requests.Timeout:
            return None, "timeout_while_reading"
        except requests.RequestException:
            return None, "response_read_error"
        finally:
            close = getattr(response, "close", None)
            if close:
                close()
        if not body:
            return None, "empty_response"
        return bytes(body), None

    def _robots_policy(self, url: str) -> tuple[RobotFileParser | None, str | None]:
        """Fetch and cache robots.txt rules, failing closed on any retrieval error."""
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin in self._robots_by_origin:
            return self._robots_by_origin[origin]
        robots_url = urlunsplit((parts.scheme, parts.netloc, "/robots.txt", "", ""))
        try:
            robots_url = _validate_http_url(robots_url, expected_hostname=parts.hostname)
        except ValueError as error:
            policy = (None, f"robots_url_invalid: {error}")
            self._robots_by_origin[origin] = policy
            return policy
        response, request_error = self._request_once(robots_url)
        if request_error:
            policy = (None, f"robots_unavailable_{request_error}")
            self._robots_by_origin[origin] = policy
            return policy
        if response.status_code != 200:
            status = int(response.status_code)
            close = getattr(response, "close", None)
            if close:
                close()
            policy = (None, f"robots_unavailable_http_{status}")
            self._robots_by_origin[origin] = policy
            return policy
        body, body_error = self._read_limited_body(response)
        if body_error:
            policy = (None, f"robots_unavailable_{body_error}")
            self._robots_by_origin[origin] = policy
            return policy
        parser = RobotFileParser()
        parser.set_url(robots_url)
        try:
            parser.parse(body.decode("utf-8", errors="replace").splitlines())
        except Exception as error:
            logger.warning("Could not parse robots.txt from %s: %s", robots_url, error)
            policy = (None, "robots_unavailable_parse_error")
            self._robots_by_origin[origin] = policy
            return policy
        policy = (parser, None)
        self._robots_by_origin[origin] = policy
        return policy

    def _robots_allows(self, url: str) -> tuple[bool, str | None]:
        parser, error = self._robots_policy(url)
        if error:
            return False, error
        if parser is None:
            return False, "robots_unavailable"
        try:
            allowed = parser.can_fetch(self.user_agent, url)
        except Exception as exception:
            logger.warning("robots.txt decision failed for %s: %s", url, exception)
            return False, "robots_unavailable_decision_error"
        return (True, None) if allowed else (False, "robots_disallowed")

    def _fetch_page(self, url: str) -> dict[str, object]:
        """Fetch HTML while checking robots, size, timeouts, and same-host redirects."""
        try:
            current = _validate_http_url(url)
        except ValueError as error:
            return {"success": False, "reason": f"invalid_url: {error}"}
        initial_host = urlsplit(current).hostname or ""
        redirects = 0
        while True:
            allowed, policy_error = self._robots_allows(current)
            if not allowed:
                return {"success": False, "reason": policy_error or "robots_unavailable"}
            response, request_error = self._request_once(current)
            if request_error:
                return {"success": False, "reason": request_error}
            status = int(response.status_code)
            if status in {301, 302, 303, 307, 308}:
                location = response.headers.get("Location")
                close = getattr(response, "close", None)
                if close:
                    close()
                if not location:
                    return {"success": False, "reason": "redirect_without_location", "http_status": status}
                if redirects >= self.settings.maximum_redirects:
                    return {"success": False, "reason": "too_many_redirects", "http_status": status}
                try:
                    next_url = _validate_http_url(
                        urljoin(current, location), expected_hostname=initial_host
                    )
                except ValueError as error:
                    return {"success": False, "reason": f"unsafe_redirect_destination: {error}", "http_status": status}
                current = next_url
                redirects += 1
                continue

            if status in {401, 403, 429}:
                close = getattr(response, "close", None)
                if close:
                    close()
                return {"success": False, "reason": "blocked_page", "http_status": status}
            if status == 402:
                close = getattr(response, "close", None)
                if close:
                    close()
                return {"success": False, "reason": "paywall_or_payment_required", "http_status": status}
            if status < 200 or status >= 300:
                close = getattr(response, "close", None)
                if close:
                    close()
                return {"success": False, "reason": f"http_error_{status}", "http_status": status}

            content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().casefold()
            if content_type not in {"text/html", "application/xhtml+xml"}:
                close = getattr(response, "close", None)
                if close:
                    close()
                return {
                    "success": False, "reason": "unsupported_content_type",
                    "http_status": status, "content_type": content_type,
                }
            body, body_error = self._read_limited_body(response)
            if body_error:
                return {"success": False, "reason": body_error, "http_status": status}
            encoding = getattr(response, "encoding", None) or "utf-8"
            html = body.decode(encoding, errors="replace")
            lowered = html.casefold()
            if any(marker in lowered for marker in (
                "subscribe to continue", "subscription required", "paywall",
                "sign in to continue reading", "subscribe now to continue reading",
            )):
                return {
                    "success": False, "reason": "paywall_detected",
                    "http_status": status, "content_type": content_type,
                }
            if any(marker in lowered for marker in (
                "verify you are human", "captcha", "access denied", "automated requests",
            )):
                return {
                    "success": False, "reason": "blocked_page",
                    "http_status": status, "content_type": content_type,
                }
            if not html.strip():
                return {"success": False, "reason": "empty_response", "http_status": status}
            return {
                "success": True,
                "html": html,
                "http_status": status,
                "final_url": current,
                "content_type": content_type,
                "redirect_count": redirects,
            }



