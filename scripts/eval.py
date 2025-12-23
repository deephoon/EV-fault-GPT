#!/usr/bin/env python
from pathlib import Path
import sys
import argparse
import json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.utils.paths import ROOT
from src.eval.analysis import evaluate_checkpoint
from src.calibration.temperature import evaluate_with_temperature, temperature_scale_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to .pt file")
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Dataset split for evaluation",
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Optional temperature value; if omitted, will be estimated on validation split.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save JSON metrics.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    ckpt = args.checkpoint
    res = evaluate_checkpoint(ckpt, split=args.split, device=args.device)
    cm = res["confusion_matrix"]
    accuracy = float(cm.trace() / cm.sum())
    metrics = {
        "accuracy": accuracy,
        "report": res["report"],
    }

    if args.temperature is not None:
        test_temp = evaluate_with_temperature(
            ckpt, temperature=args.temperature, split=args.split, device=args.device
        )
        metrics["temperature_eval"] = test_temp.__dict__
    else:
        temp_fit = temperature_scale_checkpoint(
            ckpt, split="val", device=args.device
        )
        test_temp = evaluate_with_temperature(
            ckpt, temperature=temp_fit.temperature, split=args.split, device=args.device
        )
        metrics["temperature_fit"] = temp_fit.__dict__
        metrics["temperature_eval"] = test_temp.__dict__

    print(json.dumps(metrics, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
