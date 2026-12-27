"""Unit tests for assignment CSV loading."""

import pandas as pd
import pytest

from src.data_loader import load_assignment_data, load_csv


def test_load_csv_reads_rows_without_changing_values(tmp_path):
    csv_path = tmp_path / "small_input.csv"
    csv_path.write_text("url,sampled_count\nhttps://example.test/a,3\n", encoding="utf-8")

    frame = load_csv(csv_path)

    assert frame.to_dict(orient="records") == [
        {"url": "https://example.test/a", "sampled_count": 3}
    ]


def test_load_csv_raises_clear_error_for_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        load_csv(tmp_path / "missing.csv")


def test_load_assignment_data_loads_expected_file_names(tmp_path):
    for name in ("target_list", "match_log", "miss_log"):
        (tmp_path / f"{name}.csv").write_text("url\nhttps://example.test/\n", encoding="utf-8")

    datasets = load_assignment_data(tmp_path)

    assert set(datasets) == {"target_list", "match_log", "miss_log"}
    assert all(isinstance(frame, pd.DataFrame) for frame in datasets.values())
    assert all(len(frame) == 1 for frame in datasets.values())
