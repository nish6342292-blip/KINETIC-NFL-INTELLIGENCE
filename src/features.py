"""Tracking feature engineering with per-player/per-play boundaries."""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"player_id", "x", "y"}
GROUP_CANDIDATES = ("game_id", "play_id", "player_id")


def build_features(tracking: pd.DataFrame, fps: float = 10.0) -> pd.DataFrame:
    """Calculate kinematic features from XY tracking coordinates.

    Coordinates are assumed to be yards and fps is samples per second.
    Braking is the positive magnitude of tangential deceleration.
    """
    if fps <= 0:
        raise ValueError("fps must be greater than zero")
    missing = REQUIRED_COLUMNS.difference(tracking.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if tracking.empty:
        return tracking.copy()

    out = tracking.copy()
    for col in ("x", "y"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if out[["x", "y"]].isna().any().any():
        raise ValueError("x and y must contain valid numeric coordinates")

    group_cols = [c for c in GROUP_CANDIDATES if c in out.columns]
    sort_cols = group_cols + (["frame"] if "frame" in out.columns else [])
    if "frame" in out.columns:
        out["frame"] = pd.to_numeric(out["frame"], errors="raise")
        if out["frame"].isna().any():
            raise ValueError("frame cannot contain missing values")
        out = out.sort_values(sort_cols, kind="stable")

    dt = 1.0 / float(fps)
    feature_cols = ["vx", "vy", "speed", "ax", "ay", "acceleration",
                    "tangential_acceleration", "braking", "heading_deg",
                    "turn_rate_deg_s"]
    for col in feature_cols:
        out[col] = 0.0

    grouped = out.groupby(group_cols, sort=False, dropna=False) if group_cols else [(None, out)]
    for _, group in grouped:
        idx = group.index
        x = group["x"].to_numpy(dtype=float)
        y = group["y"].to_numpy(dtype=float)
        if "frame" in group.columns and len(group) > 1:
            times = group["frame"].to_numpy(dtype=float) / fps
            dx = np.gradient(x, times)
            dy = np.gradient(y, times)
            ddx = np.gradient(dx, times)
            ddy = np.gradient(dy, times)
        else:
            dx = np.gradient(x, dt) if len(x) > 1 else np.zeros(1)
            dy = np.gradient(y, dt) if len(y) > 1 else np.zeros(1)
            ddx = np.gradient(dx, dt) if len(dx) > 1 else np.zeros(1)
            ddy = np.gradient(dy, dt) if len(dy) > 1 else np.zeros(1)

        speed = np.hypot(dx, dy)
        acceleration = np.hypot(ddx, ddy)
        tangential = np.zeros_like(speed)
        moving = speed > 1e-8
        tangential[moving] = (dx[moving] * ddx[moving] + dy[moving] * ddy[moving]) / speed[moving]
        heading = np.degrees(np.arctan2(dy, dx))
        heading_rad = np.unwrap(np.radians(heading))
        turn_rate = np.degrees(np.gradient(heading_rad, dt)) if len(heading_rad) > 1 else np.zeros(1)

        values = {
            "vx": dx, "vy": dy, "speed": speed,
            "ax": ddx, "ay": ddy, "acceleration": acceleration,
            "tangential_acceleration": tangential,
            "braking": np.maximum(-tangential, 0.0),
            "heading_deg": heading,
            "turn_rate_deg_s": turn_rate,
        }
        for col, value in values.items():
            out.loc[idx, col] = value

    return out.sort_index()


def summarize_players(features: pd.DataFrame) -> pd.DataFrame:
    """Aggregate tracking features into one row per player."""
    if "player_id" not in features.columns:
        raise ValueError("player_id column is required")
    if features.empty:
        return pd.DataFrame(columns=["player_id", "samples"])
    metrics = [c for c in ("speed", "acceleration", "braking", "turn_rate_deg_s")
               if c in features.columns]
    agg = {metric: ["mean", "max"] for metric in metrics}
    result = features.groupby("player_id", dropna=False).agg(agg)
    result.columns = [f"{metric}_{stat}" for metric, stat in result.columns]
    result.insert(0, "samples", features.groupby("player_id", dropna=False).size())
    return result.reset_index()
