from __future__ import annotations

import io
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.calibration.temperature import (
    evaluate_with_temperature,
    temperature_scale_checkpoint,
)
from src.eval.analysis import compute_channel_saliency, evaluate_checkpoint, _build_model_from_checkpoint, _load_checkpoint
from src.data.pmsm_dataset import PMSMWindowDataset
from src.xai.cam1d import GradCAM1D

from .config import (
    CHANNEL_LABELS,
    FAULT_LABEL_INFO,
    INVERTED_CHANNELS,
    NORMAL_LABEL_TOKENS,
    SAMPLE_RATE_HZ,
    SEVERITY_ORDER,
    WINDOW_DURATION_SEC,
)


def load_analysis_artifacts(checkpoint_path_str: str):
    analysis = evaluate_checkpoint(checkpoint_path_str, split="test", device="cpu")
    temp_result = temperature_scale_checkpoint(checkpoint_path_str, split="val", device="cpu")
    test_temp = evaluate_with_temperature(
        checkpoint_path_str,
        temperature=temp_result.temperature,
        split="test",
        device="cpu",
    )
    saliency = compute_channel_saliency(checkpoint_path_str, split="test", max_batches=5, device="cpu")
    return analysis, temp_result, test_temp, saliency


def prepare_dataset_context(checkpoint_path_str: str):
    device = torch.device("cpu")
    checkpoint = _load_checkpoint(checkpoint_path_str, device)
    config = checkpoint["config"]
    npz_path = config["data"]["npz_path"]
    dataset = PMSMWindowDataset(npz_path, split="test", as_channel_first=True)
    loader = DataLoader(dataset, batch_size=256, shuffle=False)
    model = _build_model_from_checkpoint(checkpoint, device)
    target_layer = _default_target_layer(model)
    gradcam_runner = GradCAM1D(model, target_layer=target_layer, use_cuda=False)
    logits_list = []
    with torch.no_grad():
        for inputs, _ in loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            logits_list.append(outputs.cpu())
    logits = torch.cat(logits_list, dim=0).numpy()
    raw_probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    return {
        "dataset": dataset,
        "logits": logits,
        "raw_probs": raw_probs,
        "label_names": dataset.label_names,
        "y_true": np.array(dataset.y, dtype=int),
        "model": model,
        "gradcam": gradcam_runner,
        "device": device,
        "target_layer": target_layer,
    }


def compute_calibrated_probs(logits: np.ndarray, temperature: float) -> np.ndarray:
    # 연산을 torch에서 수행해 numpy 내부 alias 문제를 회피하고, 1D/2D 모두 처리
    logits_tensor = torch.from_numpy(logits)
    if logits_tensor.ndim == 1:
        calibrated = torch.softmax(logits_tensor / temperature, dim=0)
        return calibrated.cpu().numpy()
    calibrated = torch.softmax(logits_tensor / temperature, dim=1)
    return calibrated.cpu().numpy()


def compute_gradcam_from_context(
    dataset_context: Dict,
    sample_index: int,
    target_class: Optional[int] = None,
):
    dataset: PMSMWindowDataset = dataset_context["dataset"]
    gradcam_runner: GradCAM1D = dataset_context["gradcam"]
    device: torch.device = dataset_context.get("device", torch.device("cpu"))

    x_tensor, y_tensor = dataset[sample_index]
    x_tensor = x_tensor.unsqueeze(0).to(device)
    cam_result = gradcam_runner(x_tensor, target_class=target_class)

    logits = dataset_context["logits"][sample_index]
    probs = dataset_context["raw_probs"][sample_index]
    prediction = int(np.argmax(logits))

    channels = dataset.channels.tolist() if hasattr(dataset.channels, "tolist") else list(range(dataset.X.shape[1]))
    label_names = dataset.label_names

    return {
        "cam": cam_result.cam.numpy(),
        "input": dataset.X[sample_index],
        "label": int(y_tensor.item()),
        "prediction": prediction,
        "logits": logits,
        "probs": probs,
        "channels": channels,
        "label_names": label_names,
        "sample_index": sample_index,
        "target_layer": dataset_context.get("target_layer"),
    }


def compute_level_assignments(label_names: Iterable[str], calibrated_probs: np.ndarray):
    pred_indices = calibrated_probs.argmax(axis=1)
    levels: List[str] = []
    pred_labels: List[str] = []
    for idx, pred_idx in enumerate(pred_indices):
        label = str(label_names[pred_idx])
        prob = float(calibrated_probs[idx, pred_idx])
        levels.append(classify_level(label, prob))
        pred_labels.append(label)
    return levels, pred_indices, pred_labels


def classify_level(label_name: str, probability: float) -> str:
    """위험 단계. 모델이 얼마나 확신하는지가 아니라 어떤 고장인지로 정함.

    확신이 낮으면(0.75 미만) 한 단계 낮춤.
    """
    if str(label_name).strip().lower() in NORMAL_LABEL_TOKENS:
        return "NORMAL"
    sure = probability >= 0.75
    if FAULT_LABEL_INFO.get(str(label_name).upper(), {}).get("kind") == "short":
        return "CRITICAL" if sure else "WARNING"
    return "WARNING" if sure else "ATTENTION"


def friendly_channel_name(channel: str) -> str:
    if channel in CHANNEL_LABELS:
        return CHANNEL_LABELS[channel]
    lowered = channel.lower()
    if lowered in CHANNEL_LABELS:
        return CHANNEL_LABELS[lowered]
    clean = channel.replace("_", " ").strip()
    return f"{clean} 센서"


def friendly_trend_text(trend: Optional[str]) -> str:
    mapping = {
        "rising_fast": "급상승",
        "rising": "상승",
        "falling_fast": "급하강",
        "falling": "하강",
        "stable": "안정",
        None: "안정",
        "": "안정",
    }
    return mapping.get(trend, "변동")


def summarize_sensor_highlights(sensors_summary: Dict[str, Dict[str, float]], limit: int = 3) -> str:
    if not sensors_summary:
        return "주요 센서"
    parts: List[str] = []
    for idx, (name, info) in enumerate(sensors_summary.items()):
        friendly = friendly_channel_name(name)
        trend_text = info.get("trend") or "안정"
        parts.append(f"{friendly}({trend_text})")
        if idx + 1 >= limit:
            break
    return ", ".join(parts)


def build_friendly_sensor_summary(sensors_summary: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    friendly: Dict[str, Dict[str, float]] = {}
    for name, info in sensors_summary.items():
        f_name = friendly_channel_name(name)
        entry = dict(info)
        entry["trend"] = info.get("trend") or "안정"
        friendly[f_name] = entry
    return friendly


def friendly_fault_info(label: str) -> Dict[str, str]:
    return FAULT_LABEL_INFO.get(
        str(label).upper(),
        {
            "name": f"{label}",
            "risk": "추가 진단이 필요합니다.",
            "service": "전문 센터에서 세부 점검을 진행하세요.",
        },
    )


def find_peak_index(cam_values: np.ndarray) -> int:
    if cam_values.ndim == 0 or cam_values.size == 0:
        return 0
    peak_idx = int(np.argmax(cam_values))
    if peak_idx == 0 and cam_values.size > 5:
        tail_peak = int(np.argmax(cam_values[5:]) + 5)
        if cam_values[tail_peak] >= 0.6 * cam_values[peak_idx]:
            peak_idx = tail_peak
    return peak_idx


def clamp_level(gpt_level: str, estimate: str) -> str:
    est_level = estimate.upper()
    gpt_level = (gpt_level or est_level).upper()
    if SEVERITY_ORDER.get(gpt_level, 0) > SEVERITY_ORDER.get(est_level, 0):
        return est_level
    return gpt_level


def apply_hysteresis(prev_level: Optional[str], candidate_level: str, prob: float) -> str:
    candidate_level = candidate_level.upper()
    prev_level = (prev_level or candidate_level).upper()
    prev_idx = SEVERITY_ORDER.get(prev_level, 0)
    cand_idx = SEVERITY_ORDER.get(candidate_level, 0)

    if cand_idx < prev_idx:
        if prob < 0.85:
            return prev_level
    elif cand_idx > prev_idx + 1 and prob < 0.9:
        cand_idx = prev_idx + 1
        candidate_level = [lvl for lvl, idx in SEVERITY_ORDER.items() if idx == cand_idx][0]
    return candidate_level


def summarize_channels(
    channels: Iterable[str],
    window: np.ndarray,
    top_channel_names: Iterable[str],
    top_k: int = 3,
) -> Dict[str, Dict[str, float]]:
    channel_to_index = {name: idx for idx, name in enumerate(channels)}
    summary: Dict[str, Dict[str, float]] = {}
    for name in top_channel_names:
        idx = channel_to_index.get(name)
        if idx is None:
            continue
        series = window[idx]
        value = float(series[-1])
        delta = float(series[-1] - series[0])
        summary[name] = {
            "value": round(value, 3),
            "delta": round(delta, 3),
            "trend": friendly_trend_text(None),
            "mean": round(float(series.mean()), 3),
            "max": round(float(series.max()), 3),
            "min": round(float(series.min()), 3),
        }
        # 온도는 숫자가 내려갈수록 뜨거워진 것이라 방향을 뒤집음
        diff = -delta if name in INVERTED_CHANNELS else delta
        summary[name]["trend"] = friendly_trend_text(
            "rising_fast"
            if diff >= 1.0
            else "rising"
            if diff >= 0.3
            else "falling_fast"
            if diff <= -1.0
            else "falling"
            if diff <= -0.3
            else "stable"
        )
        if len(summary) >= top_k:
            break
    return summary


def smooth_probability(prev_prob: Optional[float], current_prob: float, alpha: float = 0.6) -> float:
    if prev_prob is None:
        return current_prob
    return alpha * current_prob + (1.0 - alpha) * prev_prob


def _default_target_layer(model: torch.nn.Module) -> str:
    conv_names = [name for name, module in model.named_modules() if isinstance(module, nn.Conv1d)]
    if not conv_names:
        raise ValueError("Grad-CAM을 적용할 Conv1d 레이어를 찾지 못했습니다.")
    return conv_names[-1]
def _default_target_layer(model: torch.nn.Module) -> str:
    conv_names = [name for name, module in model.named_modules() if isinstance(module, nn.Conv1d)]
    if not conv_names:
        raise ValueError("Grad-CAM을 적용할 Conv1d 레이어를 찾지 못했습니다.")
    return conv_names[-1]
