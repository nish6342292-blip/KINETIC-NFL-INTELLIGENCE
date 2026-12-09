"""Synthetic tracking data for UI demonstrations only.

These rows are not NFL data and must never be described as observed player data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def generate_demo_tracking(
    players: int = 6,
    frames: int = 80,
    fps: float = 10.0,
    seed: int = 17,
) -> pd.DataFrame:
    """Create repeatable, clearly synthetic XY tracking trajectories."""
    if players < 1 or frames < 3 or fps <= 0:
        raise ValueError("players >= 1, frames >= 3 and fps > 0 are required")

    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    names = [f"DEMO-{i + 1:02d}" for i in range(players)]

    for player_index, player_id in enumerate(names):
        phase = player_index * 0.72
        base_x = 8.0 + player_index * 1.7
        for frame in range(frames):
            t = frame / fps
            x = base_x + 2.8 * t + 3.5 * np.sin(0.72 * t + phase)
            y = 8.0 + player_index * 2.0 + 4.2 * np.sin(0.48 * t + phase)
            x += rng.normal(0, 0.035)
            y += rng.normal(0, 0.035)
            rows.append(
                {
                    "game_id": "SYNTHETIC-GAME",
                    "play_id": 1,
                    "player_id": player_id,
                    "frame": frame,
                    "time_seconds": t,
                    "x": float(np.clip(x, 0, 120)),
                    "y": float(np.clip(y, 0, 53.3)),
                    "source": "synthetic_demo",
                }
            )
    return pd.DataFrame(rows)
