"""Optional, offline experimental scorer kept separate from the baseline."""

from __future__ import annotations

import argparse
import json
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.relevance_scorer import assign_score_band, score_url
from src.url_parser import preprocess_url

logger = logging.getLogger(__name__)

BASE_SCORE = 20
POSITIVE_TOPIC_PHRASES: dict[str, tuple[str, ...]] = {
    "home buying": (
        "home buying", "home buyer", "first time buyer", "buy a home",
        "buying a home", "homes for sale", "home purchase",
    ),
    "new construction": (
        "new construction", "new home", "new homes", "new build", "newly built",
    ),
    "homebuilders": (
        "home builder", "homebuilders", "homebuilder", "home building company",
    ),
    "mortgages and financing": (
        "mortgage", "home loan", "down payment", "preapproval", "home financing",
    ),
    "housing markets": (
        "housing market", "real estate market", "home prices", "housing inventory",
    ),
    "floor plans": ("floor plan", "floor plans", "floorplan", "house plans"),
    "home design": ("home design", "home decor", "home décor", "interior design"),
    "renovation and kitchens": (
        "renovation", "home renovation", "kitchen", "kitchen remodel", "remodeling",
    ),
    "outdoor living": (
        "outdoor living", "landscaping", "backyard", "patio design", "garden design",
    ),
    "relocation and neighbourhood guides": (
        "relocation", "moving to", "neighborhood guide", "neighbourhood guide",
        "city guide", "moving guide",
    ),
}
NEGATIVE_TOPIC_PHRASES: dict[str, tuple[str, ...]] = {
    "recipes": ("recipe", "recipes", "cooking", "dinner", "ingredients", "baking"),
    "entertainment": ("entertainment", "movies", "television", "streaming", "celebrity"),
    "sports": ("sports", "football", "basketball", "baseball", "soccer", "nfl", "nba"),
    "gaming": ("gaming", "video game", "xbox", "playstation", "esports"),
    "politics": ("politics", "election", "politician", "political news"),
    "crime": ("crime", "murder", "police", "arrest", "court case"),
    "rentals-only": ("for rent", "rental", "rentals", "apartment rental", "leasing"),
    "commercial real estate": (
        "commercial real estate", "commercial property", "office space", "warehouse",
    ),
}

DEFAULT_POSITIVE_WEIGHTS = {
    "home buying": 25,
    "new construction": 22,
    "homebuilders": 18,
    "mortgages and financing": 18,
    "housing markets": 12,
    "floor plans": 15,
    "home design": 9,
    "renovation and kitchens": 10,
    "outdoor living": 8,
    "relocation and neighbourhood guides": 10,
}
DEFAULT_NEGATIVE_WEIGHTS = {
    "recipes": 22,
    "entertainment": 20,
    "sports": 24,
    "gaming": 24,
    "politics": 18,
    "crime": 20,
    "rentals-only": 20,
    "commercial real estate": 25,
}
EXPERIMENTAL_COLUMNS = [
    "dataset", "row_index", "url", "baseline_score", "experimental_score",
    "score_delta", "experimental_classification", "positive_topics", "negative_topics",
    "topic_contributions", "tfidf_positive_similarity", "tfidf_negative_similarity",
    "tfidf_adjustment", "hostname_context_contribution",
    "section_context_contribution", "topic_combination_bonus",
    "topic_conflict_penalty", "content_quality_contribution", "content_status",
    "evidence_source", "reason",
]

_STOP_WORDS = frozenset(TfidfVectorizer(stop_words="english").get_stop_words() or ())
_GENERIC_SECTIONS = {
    "article", "articles", "story", "stories", "post", "posts", "page", "content",
    "news", "amp", "index",
}
_TRACKING_TERMS = {
    "utm", "utm_source", "utm_medium", "utm_campaign", "gclid", "fbclid", "msclkid",
    "ref", "tracking", "session", "sessionid", "clickid",
}
_DOMAIN_SUFFIXES = {
    "com", "net", "org", "edu", "gov", "us", "uk", "ca", "au", "io", "co",
}
_PHRASE_SPLITTER = re.compile(r"[^\w]+", flags=re.UNICODE)
_TOPIC_NAMES = [*POSITIVE_TOPIC_PHRASES, *NEGATIVE_TOPIC_PHRASES]
_TOPIC_DOCUMENTS = [
    " ".join(POSITIVE_TOPIC_PHRASES.get(topic, NEGATIVE_TOPIC_PHRASES.get(topic, ())))
    for topic in _TOPIC_NAMES
]
_TFIDF_VECTORIZER = TfidfVectorizer(
    lowercase=True,
    strip_accents="unicode",
    stop_words="english",
    ngram_range=(1, 2),
    token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9]+\b",
    norm="l2",
)
_TFIDF_TOPIC_MATRIX = _TFIDF_VECTORIZER.fit_transform(_TOPIC_DOCUMENTS)


@dataclass(frozen=True)
class ExperimentalScoringSettings:
    """Configurable weights for the experimental score only."""

    positive_weights: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_POSITIVE_WEIGHTS))
    negative_weights: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_NEGATIVE_WEIGHTS))
    base_score: int = BASE_SCORE
    topic_combination_bonus: int = 5
    topic_conflict_penalty: int = 5
    hostname_context_bonus: int = 3
    hostname_context_penalty: int = 3
    section_context_bonus: int = 2
    section_context_penalty: int = 2
    tfidf_scale: int = 20
    minimum_content_tokens: int = 20
    sufficient_content_bonus: int = 2
    insufficient_content_penalty: int = 2

    def __post_init__(self) -> None:
        unknown_positive = set(self.positive_weights) - set(POSITIVE_TOPIC_PHRASES)
        unknown_negative = set(self.negative_weights) - set(NEGATIVE_TOPIC_PHRASES)
        if unknown_positive or unknown_negative:
            raise ValueError(
                "Weights contain unknown topic categories: "
                f"positive={sorted(unknown_positive)}, negative={sorted(unknown_negative)}"
            )
        values = [
            self.base_score, self.topic_combination_bonus, self.topic_conflict_penalty,
            self.hostname_context_bonus, self.hostname_context_penalty,
            self.section_context_bonus, self.section_context_penalty, self.tfidf_scale,
            self.minimum_content_tokens, self.sufficient_content_bonus,
            self.insufficient_content_penalty,
            *self.positive_weights.values(), *self.negative_weights.values(),
        ]
        if any(value < 0 for value in values):
            raise ValueError("Experimental weights and thresholds must be non-negative")
        if self.minimum_content_tokens < 1:
            raise ValueError("minimum_content_tokens must be at least 1")


def _fold_text(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def _text_tokens(value: str) -> list[str]:
    """Split slugs and text, remove stop words, tracking terms, and bare numbers."""
    normalized = _fold_text(unquote(value)).replace("&", " ")
    tokens = [part for part in _PHRASE_SPLITTER.split(normalized) if part]
    return [
        token for token in tokens
        if token not in _STOP_WORDS
        and token not in _TRACKING_TERMS
        and not token.isdigit()
        and len(token) > 1
    ]


def _phrase_matches(tokens: list[str], phrase: str) -> bool:
    phrase_tokens = _text_tokens(phrase)
    width = len(phrase_tokens)
    return bool(width) and any(
        tokens[index:index + width] == phrase_tokens
        for index in range(len(tokens) - width + 1)
    )


def _match_categories(
    tokens_by_source: dict[str, list[str]], categories: dict[str, tuple[str, ...]]
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Return matched phrases and the evidence sources for every category."""
    matches: dict[str, list[str]] = {}
    sources: dict[str, list[str]] = {}
    for category, phrases in categories.items():
        matched_phrases: list[str] = []
        matched_sources: list[str] = []
        for phrase in phrases:
            phrase_hit = False
            for source, tokens in tokens_by_source.items():
                if _phrase_matches(tokens, phrase):
                    phrase_hit = True
                    if source not in matched_sources:
                        matched_sources.append(source)
            if phrase_hit:
                matched_phrases.append(phrase)
        if matched_phrases:
            matches[category] = matched_phrases
            sources[category] = matched_sources
    return matches, sources


def _section_name(path: str) -> str:
    """Choose the first meaningful path segment for section context."""
    for segment in path.split("/"):
        words = _text_tokens(segment)
        if not words:
            continue
        candidate = " ".join(words)
        if candidate in _GENERIC_SECTIONS:
            continue
        if re.fullmatch(r"20\d{2}", candidate):
            continue
        return candidate
    return "(root)"


def _tfidf_similarities(
    document: str,
    settings: ExperimentalScoringSettings,
) -> tuple[float, float, dict[str, float]]:
    """Compare one URL/content document with local positive/negative descriptions."""
    document_vector = _TFIDF_VECTORIZER.transform([document])
    # Both vector sets are L2-normalized, so their sparse dot product is cosine similarity.
    similarities = (document_vector @ _TFIDF_TOPIC_MATRIX.T).toarray().ravel()
    by_topic = {topic: float(similarities[index]) for index, topic in enumerate(_TOPIC_NAMES)}
    positive_weight_total = sum(settings.positive_weights.values()) or 1
    negative_weight_total = sum(settings.negative_weights.values()) or 1
    positive_similarity = sum(
        by_topic[topic] * settings.positive_weights.get(topic, 0)
        for topic in POSITIVE_TOPIC_PHRASES
    ) / positive_weight_total
    negative_similarity = sum(
        by_topic[topic] * settings.negative_weights.get(topic, 0)
        for topic in NEGATIVE_TOPIC_PHRASES
    ) / negative_weight_total
    return float(positive_similarity), float(negative_similarity), by_topic


def score_experimental_url(
    url: str,
    baseline_score: int | None = None,
    content_text: str | None = None,
    settings: ExperimentalScoringSettings | None = None,
) -> dict[str, Any]:
    """Return a deterministic experimental score without changing baseline output."""
    config = settings or ExperimentalScoringSettings()
    if not isinstance(url, str):
        raise TypeError("url must be a string")
    baseline_result = score_url(url)
    baseline = (
        int(baseline_result["relevance_score"])
        if baseline_score is None
        else int(baseline_score)
    )
    if not 0 <= baseline <= 100:
        raise ValueError("baseline_score must be between 0 and 100")

    parsed = preprocess_url(url)
    host = str(parsed.get("domain") or "")
    path = str(parsed.get("path") or "")
    host_tokens = [
        token for token in preprocess_url(host).get("extracted_tokens", [])
        if isinstance(token, str) and token not in _DOMAIN_SUFFIXES
    ]
    path_tokens = [
        token for token in preprocess_url(f"https://example.com{path}").get("extracted_tokens", [])
        if isinstance(token, str)
    ]
    content_tokens = _text_tokens(content_text or "") if content_text is not None else []
    tokens_by_source = {"hostname": host_tokens, "path": path_tokens}
    if content_text is not None and content_text.strip():
        tokens_by_source["crawled_content"] = content_tokens

    positive_matches, positive_sources = _match_categories(
        tokens_by_source, POSITIVE_TOPIC_PHRASES
    )
    negative_matches, negative_sources = _match_categories(
        tokens_by_source, NEGATIVE_TOPIC_PHRASES
    )
    positive_contributions = {
        topic: int(config.positive_weights.get(topic, 0)) for topic in positive_matches
    }
    negative_deductions = {
        topic: int(config.negative_weights.get(topic, 0)) for topic in negative_matches
    }
    positive_points = sum(positive_contributions.values())
    negative_points = sum(negative_deductions.values())

    combination_bonus = (
        config.topic_combination_bonus if len(positive_matches) >= 2 else 0
    )
    conflict_penalty = (
        config.topic_conflict_penalty if positive_matches and negative_matches else 0
    )
    host_positive = any(
        token in {"builder", "builders", "homebuilder", "homebuilders", "mortgage"}
        for token in host_tokens
    )
    host_negative = any(
        token in {"recipes", "recipe", "sports", "gaming", "games", "rentals"}
        for token in host_tokens
    )
    if host_positive and host_negative:
        hostname_delta = 0
    elif host_positive:
        hostname_delta = config.hostname_context_bonus
    elif host_negative:
        hostname_delta = -config.hostname_context_penalty
    else:
        hostname_delta = 0

    section = _section_name(path)
    section_tokens = _text_tokens(section)
    section_positive, _ = _match_categories({"section": section_tokens}, POSITIVE_TOPIC_PHRASES)
    section_negative, _ = _match_categories({"section": section_tokens}, NEGATIVE_TOPIC_PHRASES)
    if section_positive and section_negative:
        section_delta = 0
    elif section_positive:
        section_delta = config.section_context_bonus
    elif section_negative:
        section_delta = -config.section_context_penalty
    else:
        section_delta = 0

    content_distinct_tokens = len(set(content_tokens))
    if content_text is None:
        content_delta = 0
        content_status = "not_provided"
    elif content_distinct_tokens >= config.minimum_content_tokens:
        content_delta = config.sufficient_content_bonus
        content_status = "sufficient"
    elif content_distinct_tokens >= max(3, config.minimum_content_tokens // 2):
        content_delta = 0
        content_status = "limited"
    else:
        content_delta = -config.insufficient_content_penalty
        content_status = "insufficient"

    all_document_tokens = host_tokens + path_tokens + content_tokens
    tfidf_document = " ".join(all_document_tokens)
    positive_similarity, negative_similarity, topic_similarities = _tfidf_similarities(
        tfidf_document, config
    )
    tfidf_adjustment = round(
        config.tfidf_scale * (positive_similarity - negative_similarity)
    )
    raw_score = (
        config.base_score
        + positive_points
        - negative_points
        + combination_bonus
        - conflict_penalty
        + hostname_delta
        + section_delta
        + content_delta
        + tfidf_adjustment
    )
    experimental_score = max(0, min(100, int(raw_score)))
    evidence_source = "url_and_crawled_content" if content_text and content_text.strip() else "url"
    reason = (
        f"Experimental score {experimental_score} = base {config.base_score} "
        f"+ positive topic points {positive_points} - negative topic points {negative_points} "
        f"+ combination bonus {combination_bonus} - conflict penalty {conflict_penalty} "
        f"+ hostname context {hostname_delta} + section context {section_delta} "
        f"+ content quality {content_delta} + TF-IDF adjustment {tfidf_adjustment}; "
        f"clamped from {raw_score} to 0–100. TF-IDF similarity is lexical evidence, not probability."
    )
    return {
        "url": url,
        "baseline_score": baseline,
        "experimental_score": experimental_score,
        "score_delta": experimental_score - baseline,
        "experimental_classification": assign_score_band(experimental_score),
        "positive_topics": positive_matches,
        "negative_topics": negative_matches,
        "positive_topic_sources": positive_sources,
        "negative_topic_sources": negative_sources,
        "topic_contributions": {
            "positive": positive_contributions,
            "negative_deductions": negative_deductions,
        },
        "topic_similarities": topic_similarities,
        "tfidf_positive_similarity": positive_similarity,
        "tfidf_negative_similarity": negative_similarity,
        "tfidf_adjustment": tfidf_adjustment,
        "hostname": host,
        "path": path,
        "section": section,
        "hostname_context_contribution": hostname_delta,
        "section_context_contribution": section_delta,
        "topic_combination_bonus": combination_bonus,
        "topic_conflict_penalty": conflict_penalty,
        "content_quality_contribution": content_delta,
        "content_status": content_status,
        "content_distinct_token_count": content_distinct_tokens,
        "evidence_source": evidence_source,
        "baseline_positive_topics": baseline_result["positive_topics"],
        "baseline_negative_topics": baseline_result["negative_topics"],
        "reason": reason,
    }


def _read_content_sidecar(path: str | Path | None) -> dict[tuple[str, int], tuple[str, str]]:
    """Load optional crawled text keyed by dataset and one-based row index."""
    if path is None:
        return {}
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Content sidecar was not found: {source}")
    frame = pd.read_csv(source, dtype=str, keep_default_na=False)
    required = {"dataset", "row_index", "url", "text"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Content sidecar is missing columns: {', '.join(sorted(missing))}")
    records: dict[tuple[str, int], tuple[str, str]] = {}
    for row in frame.itertuples(index=False):
        key = (str(row.dataset), int(row.row_index))
        if key in records:
            raise ValueError(f"Duplicate content sidecar row: {key}")
        records[key] = (str(row.url), str(row.text))
    return records


def run_experimental_scoring(
    data_dir: str | Path = "data",
    output_dir: str | Path = "outputs",
    content_file: str | Path | None = None,
    settings: ExperimentalScoringSettings | None = None,
) -> dict[str, Any]:
    """Write experimental results beside, never over, existing baseline files."""
    data_root = Path(data_dir)
    output_root = Path(output_dir)
    content = _read_content_sidecar(content_file)
    records: list[dict[str, Any]] = []
    dataset_sizes: dict[str, int] = {}
    for dataset, file_name, score_name in (
        ("matches", "match_log.csv", "scored_matches.csv"),
        ("misses", "miss_log.csv", "scored_misses.csv"),
    ):
        source_path = data_root / file_name
        score_path = output_root / score_name
        if not source_path.is_file():
            raise FileNotFoundError(f"Input file was not found: {source_path}")
        if not score_path.is_file():
            raise FileNotFoundError(f"Baseline score file was not found: {score_path}")
        source_frame = pd.read_csv(source_path, dtype=str, keep_default_na=False)
        baseline_frame = pd.read_csv(score_path, dtype=str, keep_default_na=False)
        for frame, label in ((source_frame, file_name), (baseline_frame, score_name)):
            if "url" not in frame.columns:
                raise ValueError(f"{label} must contain a url column")
        if source_frame["url"].tolist() != baseline_frame["url"].tolist():
            raise ValueError(f"{score_name} URL rows do not align with {file_name}")
        if "score" not in baseline_frame.columns:
            raise ValueError(f"{score_name} must contain a score column")
        dataset_sizes[dataset] = len(source_frame)
        for row_index, (url, baseline_text) in enumerate(
            zip(source_frame["url"].tolist(), baseline_frame["score"].tolist()), start=1
        ):
            try:
                baseline_score = int(baseline_text)
            except ValueError as error:
                raise ValueError(f"Invalid baseline score in {score_name} row {row_index + 1}") from error
            content_row = content.get((dataset, row_index))
            content_text: str | None = None
            if content_row is not None:
                content_url, content_text = content_row
                if content_url != url:
                    raise ValueError(
                        f"Content sidecar URL mismatch for {dataset} row {row_index}"
                    )
            result = score_experimental_url(
                url, baseline_score=baseline_score, content_text=content_text, settings=settings
            )
            records.append({
                "dataset": dataset,
                "row_index": row_index,
                "url": url,
                "baseline_score": baseline_score,
                "experimental_score": result["experimental_score"],
                "score_delta": result["score_delta"],
                "experimental_classification": result["experimental_classification"],
                "positive_topics": json.dumps(result["positive_topics"], ensure_ascii=False),
                "negative_topics": json.dumps(result["negative_topics"], ensure_ascii=False),
                "topic_contributions": json.dumps(result["topic_contributions"], ensure_ascii=False, sort_keys=True),
                "tfidf_positive_similarity": f"{result['tfidf_positive_similarity']:.6f}",
                "tfidf_negative_similarity": f"{result['tfidf_negative_similarity']:.6f}",
                "tfidf_adjustment": result["tfidf_adjustment"],
                "hostname_context_contribution": result["hostname_context_contribution"],
                "section_context_contribution": result["section_context_contribution"],
                "topic_combination_bonus": result["topic_combination_bonus"],
                "topic_conflict_penalty": result["topic_conflict_penalty"],
                "content_quality_contribution": result["content_quality_contribution"],
                "content_status": result["content_status"],
                "evidence_source": result["evidence_source"],
                "reason": result["reason"],
            })

    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / "experimental_scores.csv"
    pd.DataFrame(records, columns=EXPERIMENTAL_COLUMNS).to_csv(
        destination, index=False, encoding="utf-8"
    )
    result_frame = pd.DataFrame(records, columns=EXPERIMENTAL_COLUMNS)
    summary = {
        "output_path": str(destination),
        "rows": len(result_frame),
        "dataset_rows": dataset_sizes,
        "experimental_score_min": int(result_frame["experimental_score"].min()) if records else None,
        "experimental_score_max": int(result_frame["experimental_score"].max()) if records else None,
        "evidence_source_counts": result_frame["evidence_source"].value_counts().to_dict(),
        "baseline_files_modified": False,
        "accuracy_claimed": False,
    }
    logger.info("Saved %d experimental scores to %s", len(records), destination)
    return {"summary": summary, "rows": result_frame}


def main() -> None:
    """Run the optional experiment without crawling or modifying baseline files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument(
        "--content-file",
        help="optional CSV sidecar with dataset,row_index,url,text from an existing crawl export",
    )
    args = parser.parse_args()
    result = run_experimental_scoring(args.data_dir, args.output_dir, args.content_file)
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
