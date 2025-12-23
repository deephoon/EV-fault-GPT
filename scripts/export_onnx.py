#!/usr/bin/env python
from pathlib import Path
import sys
import argparse

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.utils.paths import ROOT
from src.eval.analysis import _load_checkpoint, _build_model_from_checkpoint  # type: ignore
from src.data.pmsm_dataset import PMSMWindowDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Export checkpoint to ONNX")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to .pt file")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="ONNX output path (default: same directory as checkpoint)",
    )
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    ckpt_path = args.checkpoint
    torch_device = torch.device(args.device)
    checkpoint = _load_checkpoint(ckpt_path, torch_device)
    model = _build_model_from_checkpoint(checkpoint, torch_device)

    config = checkpoint["config"]
    npz_path = Path(config["data"]["npz_path"])
    if not npz_path.is_absolute():
        npz_path = ROOT / npz_path
    dataset = PMSMWindowDataset(npz_path, split=args.split, as_channel_first=True)
    sample, _ = dataset[0]
    sample = sample.unsqueeze(0).to(torch_device)

    out_path = (
        args.output
        if args.output is not None
        else ckpt_path.with_suffix(".onnx")
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        sample,
        out_path.as_posix(),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=13,
    )
    print(f"Exported ONNX model to {out_path}")


if __name__ == "__main__":
    main()
