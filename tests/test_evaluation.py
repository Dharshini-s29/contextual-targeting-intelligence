"""Unit tests for descriptive score diagnostics and example selection."""

import pandas as pd

from src.evaluation import (
    build_example_analysis,
    calculate_score_statistics,
    evaluate_scores,
    extract_crawl_comparisons,
)


def test_score_statistics_use_requested_bands_and_sample_standard_deviation():
    frame = pd.DataFrame({"score_value": [0, 40, 70, 100]})

    result = calculate_score_statistics(frame)

    assert result["url_count"] == 4
    assert result["mean"] == 52.5
    assert result["median"] == 55.0
    assert result["relevant_count"] == 2
    assert result["review_count"] == 1
    assert result["irrelevant_count"] == 1
    assert result["relevant_percent"] == 50.0


def test_crawl_comparison_reads_url_and_content_scores():
    frame = pd.DataFrame([{
        "url": "example.com/article/1", "score": "10", "scored_from": "crawl",
        "reason": "URL score 20; page-content score 0; final 10 (-10 versus URL-only). details",
    }])

    result = extract_crawl_comparisons(frame)

    assert result.loc[0, "url_only_score"] == 20
    assert result.loc[0, "content_score"] == 0
    assert result.loc[0, "content_minus_url"] == -20
    assert result.loc[0, "final_score"] == 10


def test_example_analysis_marks_missing_high_relevance_honestly():
    matches = pd.DataFrame([{
        "url": "example.com/recipes", "score_value": 0, "scored_from": "url",
        "reason": "No positive topics; negative URL topics: recipes",
    }])
    misses = pd.DataFrame([{
        "url": "example.com/article/8823491", "score_value": 20, "scored_from": "url",
        "reason": "No clear homebuyer topic indicators matched",
    }])

    result = build_example_analysis(matches, misses)

    high = result[result.example_type == "highly_relevant"].iloc[0]
    assert high.url == ""
    assert "No observed URL scored" in high.reason
    assert set(result.example_type) == {
        "highly_relevant", "borderline", "irrelevant", "keyword_trap", "opaque_url"
    }


def test_evaluation_writes_all_requested_artifacts(tmp_path):
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()
    pd.DataFrame([
        {"url": "example.com/recipe", "score": 0, "scored_from": "url", "reason": "negative URL topics: recipes"},
        {"url": "example.com/home", "score": 45, "scored_from": "url", "reason": "Positive URL topics: mortgages"},
    ]).to_csv(output_dir / "scored_matches.csv", index=False)
    pd.DataFrame([
        {"url": "example.com/page/8823491", "score": 10, "scored_from": "crawl", "reason": "URL score 20; page-content score 0; final 10 (-10 versus URL-only). Negative content topics: gaming"},
        {"url": "example.com/new-homes", "score": 70, "scored_from": "url", "reason": "Positive URL topics: new construction"},
    ]).to_csv(output_dir / "scored_misses.csv", index=False)

    result = evaluate_scores(output_dir)

    assert result["crawl_comparison_count"] == 1
    assert (output_dir / "score_distribution.png").is_file()
    assert (output_dir / "evaluation_report.txt").is_file()
    assert (output_dir / "example_analysis.csv").is_file()
    assert "not accuracy" in (output_dir / "evaluation_report.txt").read_text(encoding="utf-8")
