import numpy as np
import pandas as pd
import pytest

from src.modeling import temporal_holdout, evaluate_regression


def make_dataset(n=160):
    rng = np.random.default_rng(21)
    week = np.repeat(np.arange(1, 9), n // 8)
    speed = rng.normal(6, 1, n)
    braking = rng.normal(1.5, .3, n)
    target = 0.8 * speed - 1.1 * braking + 0.15 * week + rng.normal(0, .2, n)
    return pd.DataFrame({"week": week, "speed": speed, "braking": braking, "separation": target})


def test_temporal_holdout_never_trains_on_future_weeks():
    split = temporal_holdout(make_dataset(), "week", .25)
    assert split.train.week.max() < split.test.week.min()
    assert split.cutoff == split.test.week.min()


def test_evaluation_returns_models_importance_and_future_predictions():
    result = evaluate_regression(
        make_dataset(), target_col="separation", time_col="week",
        feature_cols=["speed", "braking"],
    )
    assert set(result["metrics"].model) == {
        "Baseline · median", "Random forest", "Gradient boosting"
    }
    assert set(result["importance"].feature) == {"speed", "braking"}
    assert result["holdout_rows"] > 0
    assert np.isfinite(result["metrics"]["MAE"]).all()
    assert "residual" in result["predictions"]


def test_model_rejects_target_as_predictor_and_missing_time():
    data = make_dataset()
    with pytest.raises(ValueError):
        evaluate_regression(data, "separation", "week", ["separation"])
    with pytest.raises(ValueError):
        temporal_holdout(data, "unknown_time")


def test_datetime_holdout_and_categorical_predictor():
    data = make_dataset()
    data["event_date"] = pd.to_datetime("2024-01-01") + pd.to_timedelta(data["week"] * 7, unit="D")
    data["position_group"] = np.where(data["speed"] > 6, "fast", "standard")
    split = temporal_holdout(data, "event_date", .25)
    assert split.train.event_date.max() < split.test.event_date.min()
    result = evaluate_regression(
        data, target_col="separation", time_col="event_date",
        feature_cols=["speed", "position_group"],
    )
    assert result["holdout_rows"] > 0
