"""Extract topic-oriented tokens and basic metadata from webpage URLs."""

from __future__ import annotations

import logging
import re
from urllib.parse import unquote, urlsplit

logger = logging.getLogger(__name__)

# These are URL suffixes or transport labels, not useful topic words.
_DOMAIN_SUFFIXES = {
    "com", "net", "org", "edu", "gov", "mil", "int", "io", "ai", "co",
    "uk", "us", "ca", "au", "nz", "ie", "de", "fr", "es", "it", "nl",
    "be", "ch", "se", "no", "dk", "fi", "jp", "in", "br", "mx", "za",
    "example",
}
_FILE_EXTENSIONS = {
    "html", "htm", "shtml", "php", "asp", "aspx", "jsp", "pdf", "xml",
    "rss", "json", "txt", "jpg", "jpeg", "png", "gif", "webp", "svg",
    "mp3", "mp4", "zip", "css", "js",
}
_TRACKING_MARKERS = {
    "ref", "referrer", "referral", "tracking", "track", "clickid", "sessionid",
    "session", "fbclid", "gclid", "dclid", "msclkid", "yclid", "mc_cid",
    "mc_eid", "_ga", "gad_source",
}
_ABBREVIATION_EXPANSIONS = {
    "diy": ("do", "it", "yourself"),
    "faq": ("frequently", "asked", "questions"),
    "hvac": ("heating", "ventilation", "air", "conditioning"),
}
_MIN_DISTINCT_TOKENS = 2
_HEX_HASH = re.compile(r"^(?:[0-9a-f]{16,}|[0-9a-f]{8}-[0-9a-f-]{27,})$", re.IGNORECASE)
_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)


def _is_numeric_identifier(token: str) -> bool:
    """Recognize pure numbers and long mixed tokens dominated by digits."""
    if token.isdigit():
        return True
    digit_count = sum(character.isdigit() for character in token)
    return len(token) >= 7 and digit_count / len(token) >= 0.5


def _is_noise_token(token: str) -> bool:
    """Return whether a split token is an ID, hash, extension, or tracker."""
    if not token or _is_numeric_identifier(token):
        return True
    if _HEX_HASH.fullmatch(token) or _UUID.fullmatch(token):
        return True
    if token in _FILE_EXTENSIONS or token in _TRACKING_MARKERS:
        return True
    return False


def _split_words(value: str) -> list[str]:
    """Split URL text while preserving Unicode letters and numeric components."""
    normalized_numbers = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", value)
    return [part.casefold() for part in re.findall(r"[^\W_]+", normalized_numbers, flags=re.UNICODE)]


def _path_tokens(path: str) -> list[str]:
    """Tokenize path segments and retain numbers only with clear word context."""
    tokens: list[str] = []
    skip_next_segment = False
    number_context = {
        "bedroom", "bedrooms", "bath", "baths", "bathroom", "bathrooms",
        "story", "stories", "storey", "storeys", "br", "bdrm", "room", "rooms",
        "sq", "ft", "feet", "acre", "acres", "car", "cars", "floor", "floors",
        "unit", "units", "level", "levels", "month", "months", "year", "years",
    }
    measurement_context = {"sq", "ft", "feet", "acre", "acres"}
    for segment in unquote(path).split("/"):
        if skip_next_segment:
            skip_next_segment = False
            continue
        cleaned_segment = segment.strip().casefold()
        compact_segment = re.sub(r"[^\w]+", "", cleaned_segment, flags=re.UNICODE)
        if not cleaned_segment:
            continue
        if _UUID.fullmatch(cleaned_segment) or _HEX_HASH.fullmatch(cleaned_segment):
            continue
        if compact_segment.startswith("utm_"):
            skip_next_segment = True
            continue
        words = _split_words(cleaned_segment)
        has_year = any(
            word.isdigit() and len(word) == 4 and 1900 <= int(word) <= 2099
            for word in words
        )
        for index, word in enumerate(words):
            if word.isdigit():
                neighbors = words[max(0, index - 1):index] + words[index + 1:index + 2]
                max_number_length = 4 if measurement_context.intersection(neighbors) else 3
                if (
                    not has_year
                    and len(word) <= max_number_length
                    and number_context.intersection(neighbors)
                ):
                    tokens.append(word)
                continue
            if not _is_noise_token(word):
                tokens.extend(_ABBREVIATION_EXPANSIONS.get(word, (word,)))
    return tokens


def _domain_tokens(domain: str | None) -> list[str]:
    """Tokenize hostname labels and omit common suffixes and www."""
    if not domain:
        return []
    if domain in {"example.com", "example.org", "example.net"}:
        return []
    tokens: list[str] = []
    for label in domain.split("."):
        if label == "www" or label in _DOMAIN_SUFFIXES:
            continue
        for word in _split_words(label):
            if not _is_noise_token(word):
                tokens.extend(_ABBREVIATION_EXPANSIONS.get(word, (word,)))
    return tokens


def preprocess_url(url: str) -> dict[str, object]:
    """Return URL metadata and lowercase topic tokens.

    Query strings and fragments are excluded from topic tokens because their
    contents are commonly tracking or session data. The complete parsed path is
    returned unchanged (apart from URL parsing's normal separation of query and
    fragment). A URL has enough information under this heuristic when it yields
    at least two distinct tokens after filtering.
    """
    if not isinstance(url, str):
        raise TypeError("url must be a string")

    original_url = url
    candidate = url.strip()
    parse_target = candidate if "://" in candidate or candidate.startswith("//") else f"//{candidate}"
    try:
        parsed = urlsplit(parse_target)
        domain = parsed.hostname
        if domain:
            domain = domain.lower().rstrip(".")
            if domain.startswith("www."):
                domain = domain[4:]
        path = parsed.path
    except ValueError:
        logger.warning("Could not parse URL host safely: %r", url)
        domain, path = None, ""

    tokens = _domain_tokens(domain) + _path_tokens(path)
    result: dict[str, object] = {
        "original_url": original_url,
        "domain": domain,
        "path": path,
        "extracted_tokens": tokens,
        "meaningful_token_count": len(tokens),
        "url_information_sufficient": len(set(tokens)) >= _MIN_DISTINCT_TOKENS,
    }
    logger.debug("Preprocessed URL %r into %d tokens", original_url, len(tokens))
    return result

