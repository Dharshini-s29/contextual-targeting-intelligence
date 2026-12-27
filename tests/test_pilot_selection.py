"""Tests for one shared match-and-miss crawl pilot budget."""

from src.crawler import PilotSelectionSettings
from src.pilot_selection import (
    select_combined_pilot_indices,
    select_shared_pilot_for_dataset,
)
from src.match_auditor import audit_match_log
from src.miss_miner import mine_miss_log
import pandas as pd


def _eligible_decisions(count):
    return [
        {"eligible_for_pilot": True, "priority": "high"}
        for _ in range(count)
    ]


def _unique_urls(prefix, count):
    return [f"{prefix}{index}.example/homes/plan-{index}" for index in range(count)]


def test_100_match_and_100_miss_candidates_share_one_budget():
    match_urls = _unique_urls("match", 100)
    miss_urls = _unique_urls("miss", 100)
    selection = select_combined_pilot_indices({
        "matches": (match_urls, [200 - 2 * index for index in range(100)], _eligible_decisions(100)),
        "misses": (miss_urls, [199 - 2 * index for index in range(100)], _eligible_decisions(100)),
    })

    assert selection.total_selected == 100
    assert selection.selected_counts == {"matches": 50, "misses": 50}


def test_more_than_100_eligible_candidates_in_each_group_still_cap_at_100():
    match_urls = _unique_urls("match", 150)
    miss_urls = _unique_urls("miss", 180)
    selection = select_combined_pilot_indices({
        "matches": (match_urls, [400 - index for index in range(150)], _eligible_decisions(150)),
        "misses": (miss_urls, [399 - index for index in range(180)], _eligible_decisions(180)),
    })

    assert selection.total_selected == 100
    assert selection.selected_counts["matches"] < 100
    assert selection.selected_counts["misses"] < 100


def test_match_only_and_miss_only_runs_can_use_at_most_the_shared_budget(tmp_path):
    match_urls = _unique_urls("match", 130)
    match_selection = select_shared_pilot_for_dataset(
        tmp_path, "matches", match_urls, [1] * len(match_urls), _eligible_decisions(len(match_urls))
    )
    miss_urls = _unique_urls("miss", 125)
    miss_selection = select_shared_pilot_for_dataset(
        tmp_path, "misses", miss_urls, [1] * len(miss_urls), _eligible_decisions(len(miss_urls))
    )

    assert match_selection.selected_counts == {"matches": 100}
    assert match_selection.total_selected == 100
    assert miss_selection.selected_counts == {"misses": 100}
    assert miss_selection.total_selected == 100


def test_domain_and_section_quotas_apply_across_both_groups():
    match_urls = [f"shared.example/news/story-{index}" for index in range(8)]
    miss_urls = [f"shared.example/news/post-{index}" for index in range(8)]
    selection = select_combined_pilot_indices({
        "matches": (match_urls, [20] * 8, _eligible_decisions(8)),
        "misses": (miss_urls, [20] * 8, _eligible_decisions(8)),
    }, PilotSelectionSettings(
        maximum_urls=100,
        maximum_per_domain=6,
        maximum_per_domain_section=3,
    ))

    assert selection.total_selected == 3
    assert selection.selected_counts["matches"] + selection.selected_counts["misses"] == 3


def test_configured_budget_cannot_raise_the_global_cap_above_100():
    urls = _unique_urls("candidate", 120)
    selection = select_combined_pilot_indices({
        "matches": (urls, [1] * 120, _eligible_decisions(120)),
    }, PilotSelectionSettings(maximum_urls=500, maximum_per_domain=None, maximum_per_domain_section=None))

    assert selection.total_selected == 100


def test_independent_match_and_miss_entry_points_recompute_the_same_global_budget(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    match_urls = [f"match{index}.example/article/{index + 1000}" for index in range(120)]
    miss_urls = [f"miss{index}.example/article/{index + 2000}" for index in range(120)]
    pd.DataFrame({"url": match_urls, "sampled_count": list(range(240, 120, -1))}).to_csv(
        data_dir / "match_log.csv", index=False
    )
    pd.DataFrame({"target": ["match0.example"]}).to_csv(data_dir / "target_list.csv", index=False)
    pd.DataFrame({"url": miss_urls, "sampled_count": list(range(239, 119, -1))}).to_csv(
        data_dir / "miss_log.csv", index=False
    )

    match_result = audit_match_log(data_dir, tmp_path / "matches.csv")
    miss_result = mine_miss_log(data_dir, tmp_path / "misses.csv")

    match_selected = match_result["summary"]["urls_selected_for_pilot"]
    miss_selected = miss_result["summary"]["urls_selected_for_pilot"]
    assert match_selected + miss_selected <= 100
    assert match_result["summary"]["shared_pilot_selected_total"] == 100
    assert miss_result["summary"]["shared_pilot_selected_total"] == 100
    assert match_result["summary"]["shared_pilot_selected_by_dataset"] == {
        "matches": match_selected,
        "misses": miss_selected,
    }
    assert miss_result["summary"]["shared_pilot_selected_by_dataset"] == {
        "matches": match_selected,
        "misses": miss_selected,
    }
