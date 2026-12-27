"""Deterministic tests for recommendation thresholds and target matching."""

import pandas as pd

from src.recommender import (
    OUTPUT_COLUMNS,
    RecommendationSettings,
    _recommend_additions,
    _recommend_removals,
    recommend_targets,
)


def _frame(rows):
    return pd.DataFrame(rows, columns=["url", "score_value", "sampled_value", "matched_target", "scored_from"])


def test_removals_require_repeated_high_traffic_non_us_target():
    matches = _frame([
        {"url": f"remax.ca/listing/{i}", "score_value": 12, "sampled_value": 20,
         "matched_target": "remax.ca", "scored_from": "url"}
        for i in range(5)
    ])
    result = _recommend_removals(matches, ["remax.ca"], RecommendationSettings())

    assert len(result) == 1
    assert result[0]["target"] == "remax.ca"
    assert result[0]["action"] == "remove"
    assert result[0]["level"] == "site"
    assert result[0]["url_count"] == 5
    assert result[0]["sampled_count"] == 100


def test_removal_is_not_recommended_for_mixed_or_us_target():
    rows = [
        {"url": f"example.com/page/{i}", "score_value": 20, "sampled_value": 30,
         "matched_target": "example.com", "scored_from": "url"}
        for i in range(5)
    ]
    rows[-1]["score_value"] = 75
    assert _recommend_removals(_frame(rows), ["example.com"], RecommendationSettings()) == []


def test_one_relevant_miss_recommends_page_not_entire_site():
    misses = pd.DataFrame([{
        "url": "builder.us/new-homes/texas-model-one",
        "score_value": 82,
        "sampled_value": 14,
        "matched_target": "",
        "scored_from": "crawl",
    }])
    recommendations = _recommend_additions(misses, [], RecommendationSettings())

    assert len(recommendations) == 1
    assert recommendations[0]["level"] == "page"
    assert recommendations[0]["target"] == "builder.us/new-homes/texas-model-one"


def test_existing_parent_target_prevents_duplicate_addition():
    misses = pd.DataFrame([{
        "url": "builder.us/new-homes/texas-model-one",
        "score_value": 82,
        "sampled_value": 14,
        "matched_target": "",
        "scored_from": "crawl",
    }])
    assert _recommend_additions(misses, ["builder.us"], RecommendationSettings()) == []


def test_empty_results_still_write_exact_columns_and_preserve_target_list(tmp_path):
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "outputs"
    data_dir.mkdir()
    output_dir.mkdir()
    pd.DataFrame({"url": ["example.com/recipe"], "sampled_count": [4]}).to_csv(
        data_dir / "match_log.csv", index=False
    )
    pd.DataFrame({"url": ["example.com/home"], "sampled_count": [5]}).to_csv(
        data_dir / "miss_log.csv", index=False
    )
    target_path = data_dir / "target_list.csv"
    pd.DataFrame({"target": ["example.com"]}).to_csv(target_path, index=False)
    pd.DataFrame({
        "url": ["example.com/recipe"], "score": [0], "scored_from": ["url"],
        "reason": ["irrelevant"], "matched_target": ["example.com"],
    }).to_csv(output_dir / "scored_matches.csv", index=False)
    pd.DataFrame({
        "url": ["example.com/home"], "score": [40], "scored_from": ["url"],
        "reason": ["review"],
    }).to_csv(output_dir / "scored_misses.csv", index=False)

    result = recommend_targets(data_dir, output_dir / "recommendations.csv")

    assert list(result["rows"].columns) == OUTPUT_COLUMNS
    assert result["rows"].empty
    assert (output_dir / "recommendations.csv").is_file()
    assert pd.read_csv(target_path)["target"].tolist() == ["example.com"]


