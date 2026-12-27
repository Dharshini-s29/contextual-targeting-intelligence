"""Small in-process cache for successful and failed crawl results."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import urlsplit, urlunsplit
from collections.abc import Callable


@dataclass(frozen=True)
class CacheEntry:
    """A cached crawl payload and the time it was recorded."""

    status: str
    payload: dict[str, object]
    cached_at: datetime
    failure_reason: str | None = None



def normalize_cache_url(url: str) -> str:
    """Normalize URL scheme/host for cache keys without rewriting path or query.

    Scheme-less assignment URLs are treated as HTTPS. Query parameter order and
    values are preserved because they may change the page returned by a server.
    Fragments are removed because browsers do not send them in HTTP requests.
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("url must be a non-empty string")

    candidate = url.strip()
    if candidate.startswith("//"):
        candidate = "https:" + candidate
    elif "://" not in candidate:
        candidate = "https://" + candidate

    parts = urlsplit(candidate)
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError("only HTTP and HTTPS URLs can be cached")
    if not parts.hostname or parts.username is not None or parts.password is not None:
        raise ValueError("URL must contain a host and no embedded credentials")
    try:
        port = parts.port
    except ValueError as error:
        raise ValueError("URL contains an invalid port") from error

    hostname = parts.hostname.lower().rstrip(".")
    if ":" in hostname and not hostname.startswith("["):
        hostname = f"[{hostname}]"
    default_port = (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
    netloc = hostname if port is None or default_port else f"{hostname}:{port}"
    path = parts.path or "/"
    return urlunsplit((scheme, netloc, path, parts.query, ""))


class CacheManager:
    """Cache crawl data for a configurable number of seconds (in this process)."""

    def __init__(
        self,
        ttl_seconds: float = 3600,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if ttl_seconds < 0:
            raise ValueError("ttl_seconds must be zero or greater")
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._entries: dict[str, CacheEntry] = {}

    def get(self, url: str) -> CacheEntry | None:
        """Return a fresh cache entry, or remove and return None when expired."""
        key = normalize_cache_url(url)
        entry = self._entries.get(key)
        if entry is None:
            return None
        now = self._clock()
        if now - entry.cached_at.timestamp() >= self.ttl_seconds:
            self._entries.pop(key, None)
            return None
        return copy.deepcopy(entry)

    def put_success(self, url: str, payload: dict[str, object]) -> CacheEntry:
        """Store a successful fetch and its extracted/scored metadata."""
        return self._put(url, "success", payload, None)

    def put_failure(
        self, url: str, reason: str, payload: dict[str, object] | None = None
    ) -> CacheEntry:
        """Store a failed attempt so repeated calls do not hammer a failing site."""
        failure_payload = dict(payload or {})
        failure_payload["failure_reason"] = reason
        return self._put(url, "failure", failure_payload, reason)

    def _put(
        self,
        url: str,
        status: str,
        payload: dict[str, object],
        failure_reason: str | None,
    ) -> CacheEntry:
        key = normalize_cache_url(url)
        timestamp = datetime.fromtimestamp(self._clock(), tz=timezone.utc)
        entry = CacheEntry(status, copy.deepcopy(payload), timestamp, failure_reason)
        self._entries[key] = entry
        return copy.deepcopy(entry)

    def clear(self) -> None:
        """Remove every cached success and failure."""
        self._entries.clear()
