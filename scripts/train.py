#!/usr/bin/env python
from pathlib import Path
import sys

import argparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.utils.paths import ROOT
from src.train.train_cnn import load_config, train_model_from_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train 1D-CNN with YAML configuration")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to YAML configuration (e.g. experiments/cnn_best_config.yaml)",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional run name for artifacts (defaults to timestamp hash).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    result = train_model_from_config(cfg, run_name=args.run_name, save_artifacts=True)
    print("Training complete. Best validation F1:", result["best_val_f1"])
    print("Test metrics:", result["test_metrics"])
    if result["model_path"]:
        print("Saved model:", result["model_path"])
        print("Saved metrics:", result["metrics_path"])


if __name__ == "__main__":
    main()
