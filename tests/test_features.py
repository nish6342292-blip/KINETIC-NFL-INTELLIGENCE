import numpy as np
import pandas as pd
import pytest

from src.demo_data import generate_demo_tracking
from src.features import build_features, summarize_players


def test_demo_generator_is_repeatable_and_labeled():
    a = generate_demo_tracking(players=2, frames=10)
    b = generate_demo_tracking(players=2, frames=10)
    pd.testing.assert_frame_equal(a, b)
    assert set(a["source"]) == {"synthetic_demo"}


def test_features_have_expected_columns_and_finite_values():
    raw = generate_demo_tracking(players=2, frames=20)
    result = build_features(raw, fps=10)
    for column in ("speed", "acceleration", "braking", "turn_rate_deg_s"):
        assert column in result
        assert np.isfinite(result[column]).all()
    assert (result["braking"] >= 0).all()


def test_players_are_not_mixed():
    raw = pd.DataFrame({
        "player_id": ["A"] * 4 + ["B"] * 4,
        "frame": list(range(4)) * 2,
        "x": [0, 1, 2, 3, 100, 101, 102, 103],
        "y": [0] * 8,
    })
    result = build_features(raw, fps=1)
    assert result.loc[result.player_id == "A", "x"].max() == 3
    assert result.loc[result.player_id == "B", "x"].min() == 100


def test_invalid_fps_and_missing_columns_raise():
    with pytest.raises(ValueError):
        build_features(generate_demo_tracking(), fps=0)
    with pytest.raises(ValueError):
        build_features(pd.DataFrame({"player_id": ["A"], "x": [1]}))


def test_summary_returns_one_row_per_player():
    features = build_features(generate_demo_tracking(players=3, frames=12))
    summary = summarize_players(features)
    assert len(summary) == 3
    assert set(summary["player_id"]) == {"DEMO-01", "DEMO-02", "DEMO-03"}
