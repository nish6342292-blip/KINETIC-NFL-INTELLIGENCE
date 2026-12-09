"""Leakage-aware temporal model evaluation for player-performance research.

This module expects an observed target supplied by the researcher. It does not
train on synthetic demo trajectories or manufacture NFL outcomes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class TemporalSplit:
    train: pd.DataFrame
    test: pd.DataFrame
    cutoff: Any


def temporal_holdout(
    frame: pd.DataFrame,
    time_col: str,
    test_fraction: float = 0.2,
) -> TemporalSplit:
    """Split by ordered time values, never randomly mixing future rows into train."""
    if time_col not in frame:
        raise ValueError(f"Time column not found: {time_col}")
    if not 0.05 <= test_fraction <= 0.5:
        raise ValueError("test_fraction must be between 0.05 and 0.5")
    data = frame.dropna(subset=[time_col]).copy()
    numeric_time = pd.to_numeric(data[time_col], errors="coerce")
    if numeric_time.notna().mean() >= 0.9:
        data[time_col] = numeric_time
    else:
        datetime_time = pd.to_datetime(data[time_col], errors="coerce", utc=True)
        if datetime_time.notna().mean() >= 0.9:
            data[time_col] = datetime_time
    unique_times = pd.Index(data[time_col].drop_duplicates()).sort_values()
    if len(unique_times) < 3:
        raise ValueError("At least three distinct time values are required.")
    split_at = int(np.floor(len(unique_times) * (1.0 - test_fraction)))
    split_at = min(max(split_at, 1), len(unique_times) - 1)
    cutoff = unique_times[split_at]
    train = data[data[time_col] < cutoff].copy()
    test = data[data[time_col] >= cutoff].copy()
    if train.empty or test.empty:
        raise ValueError("Temporal split produced an empty partition.")
    return TemporalSplit(train=train, test=test, cutoff=cutoff)


def _build_pipeline(x: pd.DataFrame, estimator: Any) -> Pipeline:
    numeric = x.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [column for column in x.columns if column not in numeric]
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical))
    if not transformers:
        raise ValueError("No usable feature columns remain.")
    prep = ColumnTransformer(transformers, remainder="drop")
    return Pipeline([("preprocess", prep), ("model", estimator)])


def _bootstrap_mae(y_true: np.ndarray, y_pred: np.ndarray, seed: int = 17, n_boot: int = 500) -> tuple[float, float]:
    """Percentile interval for holdout MAE; describes sampling uncertainty only."""
    if len(y_true) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    errors = np.abs(y_true - y_pred)
    samples = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        samples[i] = rng.choice(errors, size=len(errors), replace=True).mean()
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(low), float(high)


def evaluate_regression(
    frame: pd.DataFrame,
    target_col: str,
    time_col: str,
    feature_cols: list[str] | None = None,
    test_fraction: float = 0.2,
    random_state: int = 17,
) -> dict[str, Any]:
    """Compare a naive baseline with tree models on a future temporal holdout.

    The target and time columns are excluded from predictors. Rows with missing
    targets are removed. Metrics are calculated only on the future holdout.
    """
    if target_col not in frame:
        raise ValueError(f"Target column not found: {target_col}")
    if target_col == time_col:
        raise ValueError("Target and time columns must be different.")
    split = temporal_holdout(frame, time_col, test_fraction)
    chosen = feature_cols if feature_cols is not None else [c for c in frame.columns if c not in {target_col, time_col}]
    chosen = [c for c in chosen if c in frame.columns and c not in {target_col, time_col}]
    if not chosen:
        raise ValueError("Select at least one predictor column.")
    train = split.train.dropna(subset=[target_col])
    test = split.test.dropna(subset=[target_col])
    if len(train) < 10 or len(test) < 3:
        raise ValueError("Need at least 10 training and 3 future holdout rows with target values.")
    X_train, X_test = train[chosen], test[chosen]
    y_train = pd.to_numeric(train[target_col], errors="coerce")
    y_test = pd.to_numeric(test[target_col], errors="coerce")
    valid_train, valid_test = y_train.notna(), y_test.notna()
    X_train, y_train = X_train.loc[valid_train], y_train.loc[valid_train]
    X_test, y_test = X_test.loc[valid_test], y_test.loc[valid_test]
    if len(X_train) < 10 or len(X_test) < 3:
        raise ValueError("Target must be numeric with enough valid observations.")
    if y_train.nunique() < 2:
        raise ValueError("Training target must contain at least two distinct values.")

    models = {
        "Baseline · median": DummyRegressor(strategy="median"),
        "Random forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, max_features=0.8,
            random_state=random_state, n_jobs=-1,
        ),
        "Gradient boosting": HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.06, l2_regularization=1.0,
            random_state=random_state,
        ),
    }
    results: dict[str, Any] = {}
    fitted: dict[str, Pipeline] = {}
    metric_rows = []
    for name, estimator in models.items():
        pipeline = _build_pipeline(X_train, estimator)
        pipeline.fit(X_train, y_train)
        prediction = pipeline.predict(X_test)
        mae = float(mean_absolute_error(y_test, prediction))
        rmse = float(np.sqrt(mean_squared_error(y_test, prediction)))
        r2 = float(r2_score(y_test, prediction)) if len(y_test) >= 2 else float("nan")
        low, high = _bootstrap_mae(y_test.to_numpy(), prediction)
        metric_rows.append({
            "model": name, "MAE": mae, "RMSE": rmse, "R²": r2,
            "MAE 95% CI low": low, "MAE 95% CI high": high,
            "holdout_rows": int(len(y_test)),
        })
        results[name] = {"predictions": prediction, "pipeline": pipeline}
        fitted[name] = pipeline

    # Permutation importance is computed on future holdout data, not training rows.
    champion = fitted["Gradient boosting"]
    importance = permutation_importance(
        champion, X_test, y_test, n_repeats=8, random_state=random_state,
        scoring="neg_mean_absolute_error",
    )
    importance_frame = pd.DataFrame({
        "feature": chosen,
        "importance_mean": importance.importances_mean,
        "importance_std": importance.importances_std,
    }).sort_values("importance_mean", ascending=False, ignore_index=True)

    prediction_frame = pd.DataFrame({
        "actual": y_test.to_numpy(),
        "predicted_gradient_boosting": results["Gradient boosting"]["predictions"],
    }, index=y_test.index)
    prediction_frame["residual"] = (
        prediction_frame["actual"] - prediction_frame["predicted_gradient_boosting"]
    )
    return {
        "metrics": pd.DataFrame(metric_rows).sort_values("MAE", ignore_index=True),
        "importance": importance_frame,
        "predictions": prediction_frame,
        "cutoff": split.cutoff,
        "train_rows": int(len(y_train)),
        "holdout_rows": int(len(y_test)),
        "features": chosen,
        "target": target_col,
        "time_column": time_col,
    }
