"""Coordinate one bounded crawl pilot across match and miss URL logs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pandas as pd

from src.crawler import (
    PilotSelectionSettings,
    decide_crawl,
    select_pilot_indices,
)
from src.relevance_scorer import score_url

DATASET_FILES = {"matches": "match_log.csv", "misses": "miss_log.csv"}
GLOBAL_PILOT_LIMIT = 100


@dataclass(frozen=True)
class SharedPilotSelection:
    """Selected row indices for each dataset from one combined candidate pool."""

    selected_indices: dict[str, set[int]]

    @property
    def total_selected(self) -> int:
        return sum(len(indices) for indices in self.selected_indices.values())

    @property
    def selected_counts(self) -> dict[str, int]:
        return {dataset: len(indices) for dataset, indices in self.selected_indices.items()}


def select_combined_pilot_indices(
    candidate_groups: dict[
        str,
        tuple[list[str], list[int], list[dict[str, Any]]],
    ],
    settings: PilotSelectionSettings | None = None,
) -> SharedPilotSelection:
    """Select from all supplied groups under one total and shared set of quotas.

    Group order is stable and serves as the final tie-breaker after priority and
    sampled traffic. The shared cap is always at most 100, even if a caller asks
    for a larger or unlimited budget.
    """
    config = settings or PilotSelectionSettings()
    requested_limit = config.maximum_urls
    global_limit = GLOBAL_PILOT_LIMIT if requested_limit is None else min(
        GLOBAL_PILOT_LIMIT, requested_limit
    )
    combined_settings = replace(config, maximum_urls=global_limit)

    flat_urls: list[str] = []
    flat_counts: list[int] = []
    flat_decisions: list[dict[str, Any]] = []
    flat_refs: list[tuple[str, int]] = []
    normalized_groups: dict[str, tuple[list[str], list[int], list[dict[str, Any]]]] = {}
    for dataset, (urls, sampled_counts, decisions) in candidate_groups.items():
        if not (len(urls) == len(sampled_counts) == len(decisions)):
            raise ValueError(f"Candidate arrays must have equal lengths for {dataset}")
        normalized_groups[dataset] = (urls, sampled_counts, decisions)
        for index, (url, sampled_count, decision) in enumerate(
            zip(urls, sampled_counts, decisions)
        ):
            flat_urls.append(url)
            flat_counts.append(sampled_count)
            flat_decisions.append(decision)
            flat_refs.append((dataset, index))

    selected_flat = select_pilot_indices(
        flat_urls, flat_counts, flat_decisions, combined_settings
    )
    selected_by_dataset = {dataset: set() for dataset in normalized_groups}
    for flat_index in selected_flat:
        dataset, row_index = flat_refs[flat_index]
        selected_by_dataset[dataset].add(row_index)
    return SharedPilotSelection(selected_by_dataset)


def select_shared_pilot_for_dataset(
    data_dir: str | Path,
    current_dataset: str,
    current_urls: list[str],
    current_sampled_counts: list[int],
    current_decisions: list[dict[str, Any]],
    settings: PilotSelectionSettings | None = None,
) -> SharedPilotSelection:
    """Recreate the same combined match+miss selection from either run path.

    The current dataset uses its already computed decisions. The other dataset
    is read and scored as part of the same pool, so invoking match and miss
    processing independently cannot give each a separate 100-URL budget.
    Missing counterpart files are allowed for match-only or miss-only runs.
    """
    if current_dataset not in DATASET_FILES:
        raise ValueError(f"Unsupported pilot dataset: {current_dataset}")
    if not (
        len(current_urls) == len(current_sampled_counts) == len(current_decisions)
    ):
        raise ValueError("Current candidate arrays must have equal lengths")

    groups: dict[str, tuple[list[str], list[int], list[dict[str, Any]]]] = {}
    data_root = Path(data_dir)
    for dataset, filename in DATASET_FILES.items():
        source_path = data_root / filename
        if dataset == current_dataset:
            groups[dataset] = (
                current_urls,
                current_sampled_counts,
                current_decisions,
            )
            continue
        if not source_path.is_file():
            continue

        frame = pd.read_csv(source_path, dtype=str, keep_default_na=False)
        if "url" not in frame.columns:
            raise ValueError(f"{filename} must contain a 'url' column")
        urls = frame["url"].astype(str).tolist()
        raw_counts = frame.get("sampled_count", pd.Series(["0"] * len(frame)))
        sampled_counts = pd.to_numeric(raw_counts, errors="coerce").fillna(0)
        counts = [max(0, int(value)) for value in sampled_counts.tolist()]
        decisions = [decide_crawl(url, score_url(url)) if url else {
            "should_crawl": False,
            "eligible_for_pilot": False,
            "priority": "none",
            "reason": "Skipped: URL field is empty.",
        } for url in urls]
        groups[dataset] = (urls, counts, decisions)

    return select_combined_pilot_indices(groups, settings)
