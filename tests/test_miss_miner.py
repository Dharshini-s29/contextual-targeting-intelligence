"""Unit tests for miss-log scoring and domain/section grouping."""

import pandas as pd

from src.miss_miner import OUTPUT_COLUMNS, extract_domain_and_section, mine_miss_log


def test_extract_domain_and_skip_date_and_opaque_route_segments():
    assert extract_domain_and_section(
        "example.com/2026/11/09/real-estate/home-buying"
    ) == ("example.com", "real-estate")
    assert extract_domain_and_section("news.example/article/8823491") == (
        "news.example", "(root)"
    )


def test_miner_preserves_urls_and_writes_exact_columns(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    urls = [
        "builder.us/new-construction/townhomes-for-sale/texas",
        "example.com/kitchen-recipes",
        "builder.us/new-construction/floor-plans/texas",
    ]
    pd.DataFrame({"url": urls, "sampled_count": [8, 13, 5]}).to_csv(
        data_dir / "miss_log.csv", index=False
    )
    output_path = tmp_path / "outputs" / "scored_misses.csv"

    result = mine_miss_log(data_dir, output_path)

    assert list(result["rows"].columns) == OUTPUT_COLUMNS
    assert result["rows"]["url"].tolist() == urls
    assert result["rows"]["scored_from"].eq("url").all()
    assert output_path.is_file()
    assert result["summary"]["sampled_count_total"] == 26


def test_miner_groups_urls_by_domain_and_section(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pd.DataFrame({
        "url": [
            "builder.us/new-construction/townhomes-for-sale/texas",
            "builder.us/new-construction/floor-plans/texas",
            "builder.us/mortgages/down-payment-guide",
        ],
        "sampled_count": [8, 5, 3],
    }).to_csv(data_dir / "miss_log.csv", index=False)

    result = mine_miss_log(data_dir, tmp_path / "scores.csv")
    groups = result["group_summary"]
    construction = groups[
        (groups["domain"] == "builder.us") & (groups["section"] == "new-construction")
    ].iloc[0]

    assert construction["url_count"] == 2
    assert construction["sampled_count_total"] == 13
    assert result["domain_summary"].iloc[0]["url_count"] == 3


def test_miner_keeps_invalid_sample_count_row_and_marks_it_in_summary(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "miss_log.csv").write_text(
        "url,sampled_count\nexample.com/recipes,not-a-number\n", encoding="utf-8"
    )

    result = mine_miss_log(data_dir, tmp_path / "scores.csv")

    assert len(result["rows"]) == 1
    assert result["summary"]["invalid_sampled_count_rows"] == 1
    assert result["summary"]["sampled_count_total"] == 0
