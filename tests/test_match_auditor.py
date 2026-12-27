"""Unit tests for match-log auditing and target-prefix selection."""

import pandas as pd

from src.match_auditor import OUTPUT_COLUMNS, TargetMatcher, audit_match_log, match_target


def test_matching_requires_exact_or_slash_boundary():
    targets = ["example.com/home", "example.com/home/new-build"]

    assert match_target("example.com/home", targets) == "example.com/home"
    assert match_target("example.com/home/plan-a", targets) == "example.com/home"
    assert match_target("example.com/home/new-build/plan-a", targets) == (
        "example.com/home/new-build"
    )
    assert match_target("example.com/homeowner", targets) == ""


def test_target_matcher_chooses_longest_matching_entry():
    matcher = TargetMatcher([
        "example.com", "example.com/home", "example.com/home/new-build"
    ])

    assert matcher.find("example.com/home/new-build/plan-a") == (
        "example.com/home/new-build"
    )


def test_audit_preserves_rows_and_writes_exact_requested_columns(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pd.DataFrame({
        "url": [
            "builder.us/new-construction/townhomes-for-sale/texas",
            "example.com/kitchen-recipes",
        ],
        "sampled_count": [7, 11],
    }).to_csv(data_dir / "match_log.csv", index=False)
    pd.DataFrame({
        "target": ["builder.us", "example.com", "example.com/kitchen"]
    }).to_csv(data_dir / "target_list.csv", index=False)
    output_path = tmp_path / "outputs" / "scored_matches.csv"

    result = audit_match_log(data_dir, output_path)

    assert list(result["rows"].columns) == OUTPUT_COLUMNS
    assert result["rows"]["url"].tolist() == [
        "builder.us/new-construction/townhomes-for-sale/texas",
        "example.com/kitchen-recipes",
    ]
    assert result["rows"].loc[1, "matched_target"] == "example.com"
    assert result["rows"]["scored_from"].tolist() == ["url", "url"]
    assert output_path.is_file()
    assert result["summary"]["sampled_count_total"] == 18
    assert result["summary"]["urls_selected_for_crawling"] == 1


def test_audit_uses_longest_target_and_reports_traffic_for_investigation(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pd.DataFrame({
        "url": ["example.com/kitchen/recipes/dinner"],
        "sampled_count": [23],
    }).to_csv(data_dir / "match_log.csv", index=False)
    pd.DataFrame({"target": ["example.com", "example.com/kitchen"]}).to_csv(
        data_dir / "target_list.csv", index=False
    )

    result = audit_match_log(data_dir, tmp_path / "scores.csv")

    assert result["rows"].loc[0, "matched_target"] == "example.com/kitchen"
    assert result["summary"]["sampled_count_by_score_band"]["Not relevant"] == 23
    assert result["summary"]["targets_for_further_investigation"][0]["matched_target"] == (
        "example.com/kitchen"
    )


def test_audit_keeps_invalid_sample_count_rows_and_records_the_issue(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "match_log.csv").write_text(
        "url,sampled_count\nexample.com/kitchen-recipes,not-a-number\n", encoding="utf-8"
    )
    (data_dir / "target_list.csv").write_text("target\nexample.com\n", encoding="utf-8")

    result = audit_match_log(data_dir, tmp_path / "scores.csv")

    assert len(result["rows"]) == 1
    assert result["summary"]["invalid_sampled_count_rows"] == 1
    assert result["summary"]["sampled_count_total"] == 0
