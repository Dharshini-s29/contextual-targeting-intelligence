"""Validation and reproducible output-generation tests."""

import json

import pandas as pd
import pytest

from src.output_generator import generate_outputs, validate_outputs


def _write_fixture(root):
    data = root / "data"
    output = root / "outputs"
    data.mkdir()
    output.mkdir()
    pd.DataFrame({
        "url": ["builder.us/new-homes/texas", "example.com/recipe"],
        "sampled_count": [8, 3],
    }).to_csv(data / "match_log.csv", index=False)
    pd.DataFrame({
        "url": ["example.com/article/8823491", "builder.us/new-homes/plan-a"],
        "sampled_count": [6, 5],
    }).to_csv(data / "miss_log.csv", index=False)
    pd.DataFrame({"target": ["builder.us", "example.com"]}).to_csv(
        data / "target_list.csv", index=False
    )
    return data, output


def test_offline_rebuild_creates_all_exact_schema_outputs(tmp_path):
    data, output = _write_fixture(tmp_path)

    summary = generate_outputs(data, output, rebuild_offline=True)

    assert summary["valid"] is True
    assert summary["mode"] == "rebuilt_offline_from_original_inputs"
    assert (output / "scored_matches.csv").is_file()
    assert (output / "scored_misses.csv").is_file()
    assert (output / "recommendations.csv").is_file()
    assert (output / "crawl_audit.csv").is_file()
    assert (output / "match_explanations.csv").is_file()
    assert (output / "miss_explanations.csv").is_file()
    assert (output / "final_execution_summary.json").is_file()
    saved_summary = json.loads((output / "final_execution_summary.json").read_text(encoding="utf-8"))
    assert saved_summary["summary_file"].endswith("final_execution_summary.json")
    assert saved_summary["outputs"]["crawl_audit.csv"]["rows"] == 4
    assert list(pd.read_csv(output / "scored_matches.csv").columns) == [
        "url", "score", "scored_from", "reason", "matched_target"
    ]
    assert list(pd.read_csv(output / "scored_misses.csv").columns) == [
        "url", "score", "scored_from", "reason"
    ]
    assert list(pd.read_csv(output / "recommendations.csv").columns) == [
        "target", "action", "level", "score", "url_count", "sampled_count", "reason"
    ]
    for name, scored_name in (
        ("match_explanations.csv", "scored_matches.csv"),
        ("miss_explanations.csv", "scored_misses.csv"),
    ):
        explanations = pd.read_csv(output / name, dtype=str, keep_default_na=False)
        scored = pd.read_csv(output / scored_name, dtype=str, keep_default_na=False)
        assert len(explanations) == len(scored)
        assert explanations["url"].tolist() == scored["url"].tolist()
        assert explanations["final_score"].tolist() == scored["score"].tolist()
        assert explanations["evidence_source"].tolist() == scored["scored_from"].tolist()
        assert set(explanations["confidence_level"]).issubset({"High", "Medium", "Low"})


def test_validation_rejects_explanation_score_that_differs_from_scored_output(tmp_path):
    data, output = _write_fixture(tmp_path)
    generate_outputs(data, output, rebuild_offline=True)
    path = output / "match_explanations.csv"
    explanations = pd.read_csv(path, dtype=str, keep_default_na=False)
    explanations.loc[0, "final_score"] = "101"
    explanations.to_csv(path, index=False)

    with pytest.raises(ValueError, match="final scores do not align"):
        validate_outputs(data, output)


def test_validation_rejects_mismatched_matched_target(tmp_path):
    data, output = _write_fixture(tmp_path)
    generate_outputs(data, output, rebuild_offline=True)
    matches_path = output / "scored_matches.csv"
    matches = pd.read_csv(matches_path, dtype=str, keep_default_na=False)
    matches.loc[0, "matched_target"] = ""
    matches.to_csv(matches_path, index=False)

    with pytest.raises(ValueError, match="matched_target"):
        validate_outputs(data, output)


def test_validation_rejects_non_integer_scores_and_duplicates(tmp_path):
    data, output = _write_fixture(tmp_path)
    generate_outputs(data, output, rebuild_offline=True)
    matches_path = output / "scored_matches.csv"
    matches = pd.read_csv(matches_path, dtype=str, keep_default_na=False)
    matches.loc[0, "score"] = "20.0"
    matches.to_csv(matches_path, index=False)
    with pytest.raises(ValueError, match="non-integer|non-canonical"):
        validate_outputs(data, output)

    generate_outputs(data, output, rebuild_offline=True)
    recommendations_path = output / "recommendations.csv"
    recommendations = pd.DataFrame([
        {"target": "same.example", "action": "remove", "level": "site", "score": 0,
         "url_count": 1, "sampled_count": 2, "reason": "reason"},
        {"target": "same.example", "action": "add", "level": "page", "score": 70,
         "url_count": 1, "sampled_count": 2, "reason": "reason"},
    ])
    recommendations.to_csv(recommendations_path, index=False)
    with pytest.raises(ValueError, match="duplicate targets"):
        validate_outputs(data, output)


def test_validation_rejects_bad_recommendation_level(tmp_path):
    data, output = _write_fixture(tmp_path)
    generate_outputs(data, output, rebuild_offline=True)
    path = output / "recommendations.csv"
    pd.DataFrame([{
        "target": "bad.example", "action": "add", "level": "domain", "score": 80,
        "url_count": 1, "sampled_count": 1, "reason": "reason",
    }]).to_csv(path, index=False)

    with pytest.raises(ValueError, match="level"):
        validate_outputs(data, output)

