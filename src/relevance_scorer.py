"""Interpretable URL-only relevance scoring for the AtomicAds homebuilder campaign."""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Sequence

from src.url_parser import preprocess_url

logger = logging.getLogger(__name__)

BASE_SCORE = 20
CORROBORATION_BONUS = 5

# Topic weights: buying and construction intent are stronger than lifestyle context.
POSITIVE_TOPIC_INDICATORS: dict[str, tuple[int, tuple[str, ...]]] = {
    "home buying and selling": (32, (
        "home buying", "home buyer", "home buyers", "home sale", "home selling",
        "first home", "first time buyer", "first time homebuyer", "homeownership",
        "home ownership", "buying a home", "buy a home", "selling a home",
        "sell a home", "buying a house", "house for sale", "home for sale",
        "homes for sale", "townhomes for sale", "townhouses for sale",
        "home purchase", "purchase a home",
    )),
    "new construction and floor plans": (30, (
        "new construction", "newly built", "newly constructed", "new build",
        "new builds", "new home", "new homes", "floor plan", "floor plans",
        "floorplan", "floorplans", "townhome", "townhomes", "townhouse",
        "townhouses", "home builder", "home builders", "homebuilder", "homebuilders",
        "homebuilding", "single family home", "single family homes",
    )),
    "mortgages and financing": (25, (
        "mortgage", "mortgages", "mortgage rate", "mortgage rates", "home loan",
        "home loans", "down payment", "preapproval", "preapproved", "pre approval",
        "pre approved", "home financing", "mortgage preapproval",
    )),
    "housing-market news": (18, (
        "housing market", "real estate market", "home prices", "housing prices",
        "housing inventory", "home values", "housing trends", "real estate news",
        "market report", "market trends",
    )),
    "local real estate and relocation": (18, (
        "local real estate", "neighborhood", "neighbourhood", "relocation", "relocating",
        "moving to", "city guide", "neighborhood guide", "neighbourhood guide",
        "best places to live", "moving guide", "relocation guide",
    )),
    "home design and renovation": (20, (
        "home design", "home decor", "home decorating", "home décor", "kitchen",
        "renovation", "renovations", "remodel", "remodeling", "remodelling",
        "kitchen design", "kitchen remodel", "bathroom remodel", "outdoor living",
        "landscaping", "backyard", "garden design",
    )),
}

NEGATIVE_TOPIC_INDICATORS: dict[str, tuple[int, tuple[str, ...]]] = {
    "recipes and cooking": (28, (
        "recipe", "recipes", "cooking", "cook", "meal", "meals", "dinner",
        "breakfast", "lunch", "ingredients", "baking",
    )),
    "gift guides and shopping": (24, (
        "gift guide", "gift ideas", "gifts", "shopping", "product roundup",
        "shopping roundup", "deals", "discounts",
    )),
    "celebrity news": (30, (
        "celebrity", "celebrities", "celebrity news", "gossip", "red carpet",
        "actor", "actress",
    )),
    "entertainment": (28, (
        "entertainment", "streaming", "movies", "movie", "television", "music",
        "concert", "awards",
    )),
    "sports": (32, (
        "sports", "football", "basketball", "baseball", "soccer", "nfl", "nba",
        "mlb", "nhl",
    )),
    "gaming": (32, (
        "gaming", "game", "games", "xbox", "playstation", "nintendo", "esports",
    )),
    "politics": (28, ("politics", "political", "election", "elections", "politician")),
    "crime": (30, ("crime", "murder", "police", "shooting", "arrest", "court")),
    "weather": (22, (
        "weather", "forecast", "hurricane", "tornado", "snowstorm", "temperature",
        "storm", "heatwave",
    )),
    "commercial real estate": (36, (
        "commercial real estate", "commercial property", "office space", "retail space",
        "industrial property", "warehouse",
    )),
    "rental-only content": (28, (
        "rental", "rentals", "for rent", "apartment", "apartments", "apartment rental",
        "apartment rentals", "rental market", "leasing", "lease",
    )),
}

_US_STATE_NAMES = {
    "alabama", "alaska", "arizona", "arkansas", "california", "colorado",
    "connecticut", "delaware", "florida", "georgia", "hawaii", "idaho", "illinois",
    "indiana", "iowa", "kansas", "kentucky", "louisiana", "maine", "maryland",
    "massachusetts", "michigan", "minnesota", "mississippi", "missouri", "montana",
    "nebraska", "nevada", "new hampshire", "new jersey", "new mexico", "new york",
    "north carolina", "north dakota", "ohio", "oklahoma", "oregon", "pennsylvania",
    "rhode island", "south carolina", "south dakota", "tennessee", "texas", "utah",
    "vermont", "virginia", "washington", "west virginia", "wisconsin", "wyoming",
    "district of columbia",
}
_NON_US_COUNTRY_SUFFIXES = {
    "uk", "ca", "au", "nz", "ie", "de", "fr", "es", "it", "nl", "be", "ch",
    "se", "no", "dk", "fi", "jp", "in", "br", "mx", "za",
}


def _fold_unicode(value: str) -> str:
    """Make matching accent-insensitive while leaving parser output untouched."""
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    return "".join(character for character in decomposed if not unicodedata.combining(character))


def _contains_phrase(tokens: Sequence[str], phrase: str) -> bool:
    """Check for a contiguous token phrase after Unicode accent folding."""
    normalized_tokens = [_fold_unicode(token) for token in tokens]
    phrase_tokens = [_fold_unicode(token) for token in phrase.split()]
    width = len(phrase_tokens)
    return any(
        normalized_tokens[index:index + width] == phrase_tokens
        for index in range(len(normalized_tokens) - width + 1)
    )


def _identify_signals(
    tokens: Sequence[str], indicators: dict[str, tuple[int, tuple[str, ...]]]
) -> dict[str, list[str]]:
    """Find matched phrases, returning at most one group entry per topic."""
    matched: dict[str, list[str]] = {}
    for topic, (_, phrases) in indicators.items():
        phrases_found = [phrase for phrase in phrases if _contains_phrase(tokens, phrase)]
        if phrases_found:
            matched[topic] = phrases_found
    return matched


def identify_positive_signals(tokens: Sequence[str]) -> dict[str, list[str]]:
    """Return matched buyer, construction, finance, and home-topic indicators."""
    return _identify_signals(tokens, POSITIVE_TOPIC_INDICATORS)


def identify_negative_signals(tokens: Sequence[str]) -> dict[str, list[str]]:
    """Return matched off-topic indicators such as recipes or rental-only content."""
    return _identify_signals(tokens, NEGATIVE_TOPIC_INDICATORS)


def identify_geographic_signal(parsed_url: dict[str, object]) -> dict[str, object]:
    """Describe explicit URL geography without claiming the audience is located there."""
    domain = parsed_url.get("domain")
    raw_tokens = parsed_url.get("extracted_tokens", [])
    tokens = raw_tokens if isinstance(raw_tokens, list) else []
    hostname = domain.lower() if isinstance(domain, str) else ""
    state_clue = any(_contains_phrase(tokens, state) for state in _US_STATE_NAMES)
    country_clue = (
        _contains_phrase(tokens, "united states")
        or "usa" in [_fold_unicode(token) for token in tokens]
        or any(_contains_phrase(tokens, phrase) for phrase in ("us homes", "us real estate"))
    )
    us_domain_clue = hostname.endswith(".us")
    foreign_suffix = next(
        (suffix for suffix in sorted(_NON_US_COUNTRY_SUFFIXES) if hostname.endswith(f".{suffix}")),
        None,
    )

    if foreign_suffix and (state_clue or country_clue or us_domain_clue):
        return {
            "status": f"Mixed URL geography signals (U.S. text and .{foreign_suffix} domain)",
            "score_adjustment": -4,
            "evidence": ["U.S. place text", f".{foreign_suffix} country-code domain"],
        }
    if us_domain_clue or country_clue:
        evidence = [".us domain"] if us_domain_clue else ["explicit U.S. text"]
        return {
            "status": "U.S. URL signal; audience location is not verified",
            "score_adjustment": 4,
            "evidence": evidence,
        }
    if state_clue:
        return {
            "status": "Possible U.S. state or district name; location is not verified",
            "score_adjustment": 2,
            "evidence": ["U.S. state or district name"],
        }
    if foreign_suffix:
        return {
            "status": f"Possible non-U.S. location signal from .{foreign_suffix} domain",
            "score_adjustment": -8,
            "evidence": [f".{foreign_suffix} country-code domain"],
        }
    return {
        "status": "Uncertain; no explicit U.S. URL signal found",
        "score_adjustment": 0,
        "evidence": [],
    }


def assign_score_band(score: int) -> str:
    """Map an integer score to the requested campaign band."""
    if not isinstance(score, int) or not 0 <= score <= 100:
        raise ValueError("score must be an integer between 0 and 100")
    if score >= 70:
        return "Relevant"
    if score >= 40:
        return "Needs review"
    return "Not relevant"


def generate_explanation(
    positive_signals: dict[str, list[str]],
    negative_signals: dict[str, list[str]],
    geography: dict[str, object],
    information_sufficient: bool,
    corroboration_bonus: int,
) -> str:
    """Create a short explanation from the evidence used by the scorer."""
    parts: list[str] = []
    if positive_signals:
        parts.append("Positive URL topics: " + ", ".join(positive_signals))
    else:
        parts.append("No clear homebuyer topic indicators matched")
    if negative_signals:
        parts.append("negative URL topics: " + ", ".join(negative_signals))
    if corroboration_bonus:
        parts.append(f"multiple positive topic groups add {corroboration_bonus} corroboration points")
    parts.append(f"geography: {geography['status']}")
    if int(geography["score_adjustment"]) < 0:
        parts.append("possible non-U.S. geography caps the maximum score at the review band")
    elif str(geography["status"]).startswith("Uncertain"):
        parts.append("uncertain geography caps the maximum score at the review band")
    if not information_sufficient:
        parts.append("URL topic information is limited")
    parts.append("topic evidence does not establish a person's purchase timeline")
    return "; ".join(parts) + "."


def score_url(url: str) -> dict[str, object]:
    """Score a URL using only tokens and metadata from :func:`preprocess_url`."""
    parsed = preprocess_url(url)
    tokens = parsed["extracted_tokens"]
    if not isinstance(tokens, list):
        raise TypeError("URL parser returned an invalid extracted_tokens value")

    positive_signals = identify_positive_signals(tokens)
    negative_signals = identify_negative_signals(tokens)
    geography = identify_geographic_signal(parsed)
    positive_points = sum(POSITIVE_TOPIC_INDICATORS[topic][0] for topic in positive_signals)
    negative_points = sum(NEGATIVE_TOPIC_INDICATORS[topic][0] for topic in negative_signals)
    corroboration_bonus = CORROBORATION_BONUS if len(positive_signals) >= 2 else 0
    raw_score = (
        BASE_SCORE + positive_points + geography["score_adjustment"]
        + corroboration_bonus - negative_points
    )
    score = max(0, min(100, int(raw_score)))

    information_sufficient = bool(parsed["url_information_sufficient"])
    geography_uncertain = str(geography["status"]).startswith("Uncertain")
    if not information_sufficient or geography_uncertain or int(geography["score_adjustment"]) < 0:
        score = min(score, 69)
    band = assign_score_band(score)
    explanation = generate_explanation(
        positive_signals,
        negative_signals,
        geography,
        information_sufficient,
        corroboration_bonus,
    )
    result: dict[str, object] = {
        "original_url": parsed["original_url"],
        "relevance_score": score,
        "score_band": band,
        "reason": explanation,
        "positive_topics": list(positive_signals),
        "negative_topics": list(negative_signals),
        "matched_positive_indicators": positive_signals,
        "matched_negative_indicators": negative_signals,
        "geography_status": geography["status"],
        "geography_evidence": geography["evidence"],
        "extracted_tokens": tokens,
    }
    logger.debug("Scored URL %r at %d (%s)", url, score, band)
    return result




def score_content_text(text: str, domain: str | None = None) -> dict[str, object]:
    """Score extracted page text with the same topic indicators as URL scoring."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    tokens = [token.casefold() for token in re.findall(r"[^\W_]+", text, flags=re.UNICODE)]
    positive_signals = identify_positive_signals(tokens)
    negative_signals = identify_negative_signals(tokens)
    geography = identify_geographic_signal({"domain": domain, "extracted_tokens": tokens})
    positive_points = sum(POSITIVE_TOPIC_INDICATORS[topic][0] for topic in positive_signals)
    negative_points = sum(NEGATIVE_TOPIC_INDICATORS[topic][0] for topic in negative_signals)
    corroboration_bonus = CORROBORATION_BONUS if len(positive_signals) >= 2 else 0
    score = max(0, min(100, BASE_SCORE + positive_points + int(geography["score_adjustment"])
                      + corroboration_bonus - negative_points))
    sufficient = len(set(tokens)) >= 2
    if not sufficient or str(geography["status"]).startswith("Uncertain") \
            or int(geography["score_adjustment"]) < 0:
        score = min(score, 69)
    return {
        "content_score": int(score),
        "score_band": assign_score_band(int(score)),
        "positive_topics": list(positive_signals),
        "negative_topics": list(negative_signals),
        "matched_positive_indicators": positive_signals,
        "matched_negative_indicators": negative_signals,
        "geography_status": geography["status"],
        "extracted_tokens": tokens,
        "reason": generate_explanation(
            positive_signals, negative_signals, geography, sufficient, corroboration_bonus
        ),
    }


def combine_url_and_content_scores(
    url_result: dict[str, object], content_result: dict[str, object]
) -> dict[str, object]:
    """Keep both component scores and return their simple, transparent mean."""
    url_score = url_result.get("relevance_score")
    content_score = content_result.get("content_score")
    if not isinstance(url_score, int) or not isinstance(content_score, int):
        raise ValueError("URL and content results must contain integer scores")
    final_score = round((url_score + content_score) / 2)
    url_geo = str(url_result.get("geography_status", "Uncertain"))
    content_geo = str(content_result.get("geography_status", "Uncertain"))
    geo_uncertain = url_geo.startswith("Uncertain") and content_geo.startswith("Uncertain")
    geo_non_us = "non-U.S." in url_geo or "non-U.S." in content_geo or "Mixed URL geography" in url_geo
    if geo_uncertain or geo_non_us:
        final_score = min(final_score, 69)
    difference = final_score - url_score
    url_topics = ", ".join(url_result.get("positive_topics", [])) or "no positive URL topics"
    content_topics = ", ".join(content_result.get("positive_topics", [])) or "no positive page topics"
    url_negative = ", ".join(url_result.get("negative_topics", []))
    content_negative = ", ".join(content_result.get("negative_topics", []))
    reason = (
        f"URL score {url_score}; page-content score {content_score}; "
        f"final {final_score} ({difference:+d} versus URL-only). "
        f"URL topics: {url_topics}; content topics: {content_topics}. "
        f"Negative URL topics: {url_negative or 'none'}; "
        f"negative content topics: {content_negative or 'none'}. "
        f"Geography: {content_geo}. Topic evidence does not establish personal purchase timing."
    )
    return {
        "original_url": url_result.get("original_url"),
        "url_only_score": url_score,
        "url_only_reason": url_result.get("reason", ""),
        "content_score": content_score,
        "content_score_difference": content_score - url_score,
        "score_difference": difference,
        "relevance_score": final_score,
        "score_band": assign_score_band(final_score),
        "reason": reason,
        "url_positive_topics": url_result.get("positive_topics", []),
        "url_negative_topics": url_result.get("negative_topics", []),
        "content_positive_topics": content_result.get("positive_topics", []),
        "content_negative_topics": content_result.get("negative_topics", []),
        "geography_status": content_geo if not content_geo.startswith("Uncertain") else url_geo,
        "scored_from": "crawl",
    }


