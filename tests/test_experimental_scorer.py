"""Tests for the optional scorer and its separation from baseline artifacts."""

import hashlib
import json

import pandas as pd
import pytest

from src.experimental_scorer import (
    EXPERIMENTAL_COLUMNS,
    ExperimentalScoringSettings,
    run_experimental_scoring,
    score_experimental_url,
)
from src.relevance_scorer import score_url


def test_experimental_score_has_real_topic_contributions_and_context():
    url = "https://builder.example/new-construction/floor-plans/texas"
    result = score_experimental_url(url)

    assert result["experimental_score"] in range(101)
    assert "new construction" in result["positive_topics"]
    assert "floor plans" in result["positive_topics"]
    assert result["topic_contributions"]["positive"]["new construction"] == 22
    assert result["hostname_context_contribution"] == 3
    assert result["section"] == "new construction"
    assert result["baseline_score"] == score_url(url)["relevance_score"]
    assert result["evidence_source"] == "url"


def test_negative_topics_lower_the_experimental_score():
    positive = score_experimental_url("example.com/home-buying/mortgage")
    mixed = score_experimental_url("example.com/home-buying/mortgage/recipes")

    assert mixed["negative_topics"]["recipes"] == ["recipes"]
    assert mixed["topic_contributions"]["negative_deductions"]["recipes"] == 22
    assert mixed["experimental_score"] < positive["experimental_score"]
    assert mixed["topic_conflict_penalty"] == 5


def test_tfidf_is_bounded_and_uses_contextual_lexical_evidence():
    matching = score_experimental_url("example.com/new-construction/home-plans")
    unrelated = score_experimental_url("example.com/celebrity/award-show")

    for key in ("tfidf_positive_similarity", "tfidf_negative_similarity"):
        assert 0.0 <= matching[key] <= 1.0
        assert 0.0 <= unrelated[key] <= 1.0
    assert matching["tfidf_positive_similarity"] > unrelated["tfidf_positive_similarity"]
    assert "not probability" in matching["reason"]


def test_missing_and_insufficient_content_are_handled_without_network_access():
    missing = score_experimental_url("example.com/home-design")
    short = score_experimental_url("example.com/home-design", content_text="Kitchen ideas")

    assert missing["content_status"] == "not_provided"
    assert missing["evidence_source"] == "url"
    assert short["content_status"] == "insufficient"
    assert short["evidence_source"] == "url_and_crawled_content"
    assert short["content_quality_contribution"] < 0


def test_accented_url_text_matches_the_home_design_category():
    result = score_experimental_url("example.com/home-décor/interior-design")

    assert "home design" in result["positive_topics"]


def test_content_adds_observable_topic_evidence():
    result = score_experimental_url(
        "example.com/article/739201",
        content_text=(
            "A guide to buying a new home. Compare mortgage options and floor plans "
            "for newly built homes in growing neighborhoods with local market trends. "
            "Builders explain financing, relocation, kitchens, renovation, and planning."
        ),
        settings=ExperimentalScoringSettings(minimum_content_tokens=10),
    )

    assert result["content_status"] == "sufficient"
    assert "crawled_content" in result["positive_topic_sources"]["new construction"]
    assert result["positive_topics"]
    assert result["evidence_source"] == "url_and_crawled_content"


def test_experimental_results_are_deterministic_and_baseline_is_unchanged():
    url = "example.com/home-design/kitchen-remodel"
    baseline_before = score_url(url)
    first = score_experimental_url(url)
    second = score_experimental_url(url)
    baseline_after = score_url(url)

    assert first == second
    assert baseline_before == baseline_after
    assert first["baseline_score"] == baseline_before["relevance_score"]


def test_weight_settings_are_configurable_and_validated():
    settings = ExperimentalScoringSettings(
        positive_weights={"home buying": 40},
        negative_weights={"recipes": 35},
    )
    result = score_experimental_url("example.com/home-buying/recipes", settings=settings)
    assert result["topic_contributions"]["positive"]["home buying"] == 40
    assert result["topic_contributions"]["negative_deductions"]["recipes"] == 35

    with pytest.raises(ValueError):
        ExperimentalScoringSettings(positive_weights={"unknown": 2})


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_batch_runner_writes_separate_schema_without_changing_baselines(tmp_path):
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "outputs"
    data_dir.mkdir()
    output_dir.mkdir()
    pd.DataFrame({"url": ["example.com/home-buying", "example.com/recipes"]}).to_csv(
        data_dir / "match_log.csv", index=False
    )
    pd.DataFrame({"url": ["example.com/mortgage"]}).to_csv(
        data_dir / "miss_log.csv", index=False
    )
    match_baseline = pd.DataFrame({
        "url": ["example.com/home-buying", "example.com/recipes"],
        "score": [score_url(url)["relevance_score"] for url in (
            "example.com/home-buying", "example.com/recipes"
        )],
        "scored_from": ["url", "url"],
        "reason": ["baseline one", "baseline two"],
        "matched_target": ["example.com", "example.com"],
    })
    miss_baseline = pd.DataFrame({
        "url": ["example.com/mortgage"],
        "score": [score_url("example.com/mortgage")["relevance_score"]],
        "scored_from": ["url"],
        "reason": ["baseline miss"],
    })
    match_path = output_dir / "scored_matches.csv"
    miss_path = output_dir / "scored_misses.csv"
    match_baseline.to_csv(match_path, index=False)
    miss_baseline.to_csv(miss_path, index=False)
    before_hashes = (_sha256(match_path), _sha256(miss_path))

    summary = run_experimental_scoring(data_dir=data_dir, output_dir=output_dir)["summary"]
    experimental = pd.read_csv(output_dir / "experimental_scores.csv")

    assert summary["rows"] == 3
    assert summary["baseline_files_modified"] is False
    assert list(experimental.columns) == EXPERIMENTAL_COLUMNS
    assert experimental["experimental_score"].between(0, 100).all()
    assert json.loads(experimental.iloc[0]["positive_topics"])
    assert before_hashes == (_sha256(match_path), _sha256(miss_path))


def test_content_sidecar_must_align_to_dataset_row_and_url(tmp_path):
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "outputs"
    data_dir.mkdir()
    output_dir.mkdir()
    for name, urls in (("match_log.csv", ["example.com/home-buying"]),
                       ("miss_log.csv", ["example.com/recipes"])):
        pd.DataFrame({"url": urls}).to_csv(data_dir / name, index=False)
    for name, urls in (("scored_matches.csv", ["example.com/home-buying"]),
                       ("scored_misses.csv", ["example.com/recipes"])):
        pd.DataFrame({"url": urls, "score": [10]}).to_csv(output_dir / name, index=False)
    sidecar = tmp_path / "content.csv"
    pd.DataFrame({
        "dataset": ["matches"], "row_index": [1],
        "url": ["example.com/wrong"], "text": ["some article text"],
    }).to_csv(sidecar, index=False)

    with pytest.raises(ValueError, match="URL mismatch"):
        run_experimental_scoring(data_dir, output_dir, content_file=sidecar)
