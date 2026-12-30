#!/usr/bin/env python
"""학습한 모델과 시험 구간 녹화를 웹 화면(web/)이 읽는 파일로 내보냄.

- web/data/model.bin : 가중치(float16)를 순서대로 이어 붙인 파일
- web/data/meta.json : 층 이름 · 모양, 표준화 값, 보정 온도, 센서 숫자 범위, 고장 이름
- web/data/replay.json : 고장별 시험 구간 녹화. 전처리로 자르기 전의 센서 숫자
- web/test/expected.json : 파이썬이 계산한 정답 확률. 웹 계산이 같은지 비교하는 데 씀
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.models.model_1dcnn import build_model
from src.ui.sim.config import FAULT_LABEL_INFO

WEB = PROJECT_ROOT / "web"
# 정상 녹화를 고장 앞에 붙이는 길이. 모델이 한 번에 보는 10초 + 재생하며 보여 줄 6초
LEAD = 160
CHANNELS = ["Ia", "Ib", "VDC", "IDC", "T1", "T2", "T3", "VD"]


def to_tensor(array: np.ndarray) -> torch.Tensor:
    # numpy 2와 옛 torch를 섞어 써도 되도록 바이트로 넘김
    array = np.ascontiguousarray(array, dtype=np.float32)
    return torch.frombuffer(bytearray(array.tobytes()), dtype=torch.float32).reshape(array.shape)


def lead_for(normal: np.ndarray, part: np.ndarray) -> np.ndarray:
    """고장 앞에 붙일 정상 녹화 조각. 전류가 가장 매끄럽게 이어지는 자리를 고름.

    이어 붙인 자리의 튐이 고장 신호처럼 보이지 않게 하려는 것
    """
    def gap(end: int) -> float:
        jump = np.abs(normal[end - 1, :2] - part[0, :2]).sum()
        slope = np.abs((normal[end - 1, :2] - normal[end - 6, :2]) - (part[5, :2] - part[0, :2])).sum()
        return jump + slope

    end = min(range(LEAD, len(normal) + 1), key=gap)
    return normal[end - LEAD : end]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "experiments/results/cnn_baseline.pt")
    parser.add_argument("--npz", type=Path, default=PROJECT_ROOT / "data/processed/pmsm_win100_step1.npz")
    parser.add_argument("--scaler", type=Path, default=PROJECT_ROOT / "data/processed/scaler_train.joblib")
    parser.add_argument(
        "--raw",
        type=Path,
        default=PROJECT_ROOT / "data/raw/pmsm/PMSM-inverter-fault-diagnosis-1.0.0/raw_data/dataset CSV.csv",
    )
    # 검증 구간으로 구한 보정 온도(reports/thesis_draft.md 7.2)
    parser.add_argument("--temperature", type=float, default=0.6096)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_model({**checkpoint["config"]["model"], "in_channels": 8, "num_classes": 9})
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    tensors, blob = [], bytearray()
    for name, value in model.state_dict().items():
        if name.endswith("num_batches_tracked"):
            continue
        flat = np.array(value.flatten().tolist(), dtype=np.float16)
        tensors.append({"name": name, "shape": list(value.shape)})
        blob += flat.astype("<f2").tobytes()
    (WEB / "data/model.bin").write_bytes(blob)

    data = np.load(args.npz, allow_pickle=True)
    scaler = joblib.load(args.scaler)
    raw = pd.read_csv(args.raw)
    seen = np.concatenate([np.asarray(data[f"X_{s}"]).reshape(-1, 8) for s in ("tr", "va", "te")])
    seen = seen * scaler.scale_ + scaler.mean_
    meta = {
        "window": 100,
        "hz": 10,
        "temperature": args.temperature,
        "channels": CHANNELS,
        "mean": scaler.mean_.round(6).tolist(),
        "scale": scaler.scale_.round(6).tolist(),
        # 전처리(clip_iqr)를 거친 값의 범위. 웹에서도 이 범위로 잘라 학습 때와 맞춤
        "min": seen.min(0).round(1).tolist(),
        "max": seen.max(0).round(1).tolist(),
        # 자르기 전 원본의 범위. 이보다 크게 벗어난 파일은 판단하지 않음
        "range": [raw[CHANNELS].min().tolist(), raw[CHANNELS].max().tolist()],
        "faults": [{"id": k, "kind": v["kind"], "name": v["name"]} for k, v in FAULT_LABEL_INFO.items()],
        "tensors": tensors,
    }
    (WEB / "data/meta.json").write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # 시험 구간 = 고장마다 뒤쪽 20%(src/ingest/split.py). 창을 풀어 만든 값과 같은지 확인함
    windows = np.asarray(data["X_te"])
    labels = np.asarray(data["y_te_idx"])
    parts = []
    for k in range(9):
        rows = raw.loc[raw["FDD"].str.strip() == f"F{k}", CHANNELS].to_numpy(dtype=float)
        parts.append(rows[int(len(rows) * (0.6 + 0.2)) :])
    series = np.concatenate([windows[0], windows[1:, -1]]) * scaler.scale_ + scaler.mean_
    cut = np.clip(np.concatenate(parts), seen.min(0), seen.max(0))
    if cut.shape != series.shape or np.abs(cut - series).max() > 0.01:
        raise SystemExit("원본 CSV와 학습 자료의 시험 구간이 맞지 않음")
    normal = parts[0]
    replay = {}
    for k in range(9):
        part = parts[k]
        # 고장은 정상 녹화 뒤에 이어 붙임
        rows = normal if k == 0 else np.concatenate([lead_for(normal, part), part])
        replay[f"F{k}"] = {"onset": None if k == 0 else LEAD, "rows": np.rint(rows).astype(int).tolist()}
    (WEB / "data/replay.json").write_text(json.dumps(replay, separators=(",", ":")), encoding="utf-8")

    picks = np.linspace(0, len(windows) - 1, 40).astype(int)
    with torch.no_grad():
        logits = model(to_tensor(windows[picks]).permute(0, 2, 1))
        probs = torch.softmax(logits / args.temperature, dim=1)
    expected = {
        "windows": [np.round(windows[i], 5).tolist() for i in picks],
        "labels": labels[picks].tolist(),
        "probs": [[round(p, 6) for p in row] for row in probs.tolist()],
    }
    (WEB / "test/expected.json").write_text(json.dumps(expected, separators=(",", ":")), encoding="utf-8")
    print(f"model.bin {len(blob) / 1e6:.2f} MB, windows {len(windows)}")


if __name__ == "__main__":
    main()
