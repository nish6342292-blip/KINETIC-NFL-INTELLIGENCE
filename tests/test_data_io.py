import pandas as pd

from src.data_io import validate_tracking, normalize_tracking_columns, profile_dataset


def test_nfl_tracking_aliases_are_normalized():
    raw = pd.DataFrame({"nflId": [1, 2], "x": [10, 11], "y": [4, 5], "frameId": [1, 2]})
    data = normalize_tracking_columns(raw)
    assert {"player_id", "frame", "x", "y"}.issubset(data.columns)


def test_quality_report_detects_missing_and_duplicate_values():
    raw = pd.DataFrame({
        "player_id": [1, 1], "x": [10, 10], "y": [4, 4],
        "source": ["uploaded", "uploaded"],
    })
    _, report = validate_tracking(raw)
    assert report.rows == 2
    assert report.duplicate_rows == 1
    assert report.missing_required_columns == []
    assert report.source_labels == ["uploaded"]


def test_quality_report_flags_bad_coordinates():
    raw = pd.DataFrame({"player_id": [1], "x": ["bad"], "y": [2]})
    _, report = validate_tracking(raw)
    assert report.invalid_coordinate_rows == 1



def test_generic_profile_does_not_require_tracking_coordinates():
    frame = pd.DataFrame({"week": [1, 2], "separation": [1.2, None]})
    report = profile_dataset(frame)
    assert report.missing_required_columns == []
    assert report.missing_cells == 1
    assert report.invalid_coordinate_rows == 0
