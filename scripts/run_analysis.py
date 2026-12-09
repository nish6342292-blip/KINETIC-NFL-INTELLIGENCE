"""Run KINET!C temporal model evaluation from a CSV file.

Example:
python scripts/run_analysis.py --input research.csv --target separation \
  --time week --features median_peak_speed,median_p90_braking
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.modeling import evaluate_regression


def main() -> None:
    parser = argparse.ArgumentParser(description="KINET!C temporal NFL analytics")
    parser.add_argument("--input", required=True, help="Input CSV path")
    parser.add_argument("--target", required=True, help="Numeric outcome column")
    parser.add_argument("--time", required=True, help="Chronological split column")
    parser.add_argument("--features", default="", help="Comma-separated predictor columns")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--output-dir", default="artifacts/analysis")
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    features = [item.strip() for item in args.features.split(",") if item.strip()] or None
    result = evaluate_regression(
        frame, target_col=args.target, time_col=args.time,
        feature_cols=features, test_fraction=args.test_fraction,
    )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    result["metrics"].to_csv(output / "metrics.csv", index=False)
    result["importance"].to_csv(output / "permutation_importance.csv", index=False)
    result["predictions"].to_csv(output / "holdout_predictions.csv", index=True)
    metadata = {
        "target": result["target"],
        "time_column": result["time_column"],
        "cutoff": str(result["cutoff"]),
        "train_rows": result["train_rows"],
        "holdout_rows": result["holdout_rows"],
        "features": result["features"],
        "evaluation": "future-only temporal holdout",
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(result["metrics"].to_string(index=False))
    print(f"\nArtifacts written to: {output.resolve()}")


if __name__ == "__main__":
    main()
