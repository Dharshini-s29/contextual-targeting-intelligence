"""Load the assignment CSV files without changing their contents."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)
ASSIGNMENT_FILES = ("target_list.csv", "match_log.csv", "miss_log.csv")


def load_csv(file_path: str | Path) -> pd.DataFrame:
    """Read one CSV file and return its rows as a pandas DataFrame.

    The input file is only read; this function never edits or removes records.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV file was not found: {path}")

    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        logger.exception("Could not read CSV file %s", path)
        raise

    logger.info("Loaded %s with %d rows and %d columns", path.name, *frame.shape)
    return frame


def load_assignment_data(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load all three required assignment CSVs, keyed by their file stems."""
    directory = Path(data_dir)
    return {
        Path(filename).stem: load_csv(directory / filename)
        for filename in ASSIGNMENT_FILES
    }
