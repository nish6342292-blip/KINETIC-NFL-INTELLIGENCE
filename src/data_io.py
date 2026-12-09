"""Safe, format-agnostic loading and validation for user-supplied tracking data.

The application never silently labels uploaded records as official NFL data.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import pandas as pd

ALIASES = {
    "nflId": "player_id", "nfl_id": "player_id", "gsis_id": "player_id",
    "frameId": "frame", "frame_id": "frame",
    "gameId": "game_id", "game_id": "game_id",
    "playId": "play_id", "play_id": "play_id",
    "x": "x", "y": "y",
}


@dataclass
class DataQualityReport:
    rows: int
    columns: int
    missing_cells: int
    duplicate_rows: int
    missing_required_columns: list[str]
    invalid_coordinate_rows: int
    source_labels: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_tracking_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize common NFL tracking column names without dropping raw fields."""
    out = frame.copy()
    rename = {column: ALIASES[column] for column in out.columns if column in ALIASES}
    out = out.rename(columns=rename)
    return out


def validate_tracking(frame: pd.DataFrame) -> tuple[pd.DataFrame, DataQualityReport]:
    """Return a normalized copy and a transparent quality report."""
    data = normalize_tracking_columns(frame)
    required = ["player_id", "x", "y"]
    missing = [column for column in required if column not in data.columns]
    invalid = 0
    if not any(column in missing for column in ("x", "y")):
        coords = data[["x", "y"]].apply(pd.to_numeric, errors="coerce")
        invalid = int(coords.isna().any(axis=1).sum())
    labels = sorted(data["source"].dropna().astype(str).unique().tolist()) if "source" in data else []
    report = DataQualityReport(
        rows=int(len(data)),
        columns=int(len(data.columns)),
        missing_cells=int(data.isna().sum().sum()),
        duplicate_rows=int(data.duplicated().sum()),
        missing_required_columns=missing,
        invalid_coordinate_rows=invalid,
        source_labels=labels,
    )
    return data, report


def load_tracking_file(path: str | Path) -> pd.DataFrame:
    """Load CSV or Parquet. Unsupported formats fail explicitly."""
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(source)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(source)
    raise ValueError("Supported formats are CSV and Parquet.")



def profile_dataset(frame: pd.DataFrame) -> DataQualityReport:
    """Profile any tabular research dataset without imposing tracking columns."""
    labels = sorted(frame["source"].dropna().astype(str).unique().tolist()) if "source" in frame else []
    return DataQualityReport(
        rows=int(len(frame)),
        columns=int(len(frame.columns)),
        missing_cells=int(frame.isna().sum().sum()),
        duplicate_rows=int(frame.duplicated().sum()),
        missing_required_columns=[],
        invalid_coordinate_rows=0,
        source_labels=labels,
    )
