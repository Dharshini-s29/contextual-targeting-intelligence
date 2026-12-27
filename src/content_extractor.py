"""Extract readable main-page text from ordinary static HTML."""

from __future__ import annotations

import logging
import re
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

_REMOVE_TAGS = (
    "script", "style", "noscript", "nav", "header", "footer", "aside", "form",
    "button", "input", "select", "textarea", "iframe", "svg", "canvas",
)
_NOISE_WORDS = (
    "navigation", "menu", "advert", "advertisement", "sponsor", "cookie",
    "consent", "newsletter", "promo", "promotion", "related", "recommend",
    "breadcrumb", "share-buttons", "social-links",
)


def _looks_like_noise(element) -> bool:
    """Identify common ad, menu, cookie, and recommendation containers."""
    if getattr(element, "attrs", None) is None:
        return False
    labels = [str(element.get("id", ""))]
    labels.extend(str(value) for value in element.get("class", []))
    labels.append(str(element.get("role", "")))
    joined = " ".join(labels).casefold()
    return any(noise_word in joined for noise_word in _NOISE_WORDS)


def extract_main_content(html: str, minimum_words: int = 40) -> dict[str, object]:
    """Return title, headings, paragraphs, readable text, and a quality estimate.

    The quality value is a simple word-count completeness heuristic, not an
    accuracy metric. Pages with less than ``minimum_words`` are marked insufficient.
    """
    if minimum_words < 1:
        raise ValueError("minimum_words must be at least 1")
    if not isinstance(html, str) or not html.strip():
        return {
            "title": "", "headings": [], "paragraphs": [], "text": "",
            "word_count": 0, "quality_score": 0, "sufficient": False,
            "reason": "empty_html",
        }

    try:
        soup = BeautifulSoup(html, "html.parser")
    except Exception:
        logger.exception("Could not parse HTML")
        return {
            "title": "", "headings": [], "paragraphs": [], "text": "",
            "word_count": 0, "quality_score": 0, "sufficient": False,
            "reason": "malformed_html",
        }

    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    had_scripts = bool(soup.find("script"))
    for element in soup.find_all(_REMOVE_TAGS):
        element.decompose()
    for element in soup.find_all(True):
        if _looks_like_noise(element):
            element.decompose()

    main = soup.find("main") or soup.find("article") or soup.body or soup
    headings = [
        heading.get_text(" ", strip=True)
        for heading in main.find_all(["h1", "h2", "h3"])
        if heading.get_text(" ", strip=True)
    ]
    paragraphs = [
        paragraph.get_text(" ", strip=True)
        for paragraph in main.find_all("p")
        if paragraph.get_text(" ", strip=True)
    ]
    candidates: list[str] = []
    for value in [title, *headings, *paragraphs]:
        cleaned = re.sub(r"\s+", " ", value).strip()
        if cleaned and cleaned not in candidates:
            candidates.append(cleaned)
    text = "\n".join(candidates)
    words = re.findall(r"[^\W_]+", text, flags=re.UNICODE)
    word_count = len(words)
    sufficient = word_count >= minimum_words
    script_count = int(had_scripts)
    if sufficient:
        reason = "ok"
    elif script_count and word_count < max(10, minimum_words // 4):
        reason = "javascript_only_or_rendered_content_missing"
    elif not text.strip():
        reason = "empty_html"
    else:
        reason = "insufficient_readable_text"
    quality_score = min(100, round(100 * word_count / minimum_words))
    return {
        "title": title,
        "headings": headings,
        "paragraphs": paragraphs,
        "text": text,
        "word_count": word_count,
        "quality_score": quality_score,
        "sufficient": sufficient,
        "reason": reason,
    }





