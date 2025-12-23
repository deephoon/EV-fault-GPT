from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.pmsm_dataset import PMSMWindowDataset
from src.models.model_1dcnn import build_model
from src.utils.paths import ROOT


def _resolve_path(path_like: Path | str) -> Path:
    path = Path(path_like)
    return path if path.is_absolute() else ROOT / path


def _load_checkpoint(checkpoint_path: Path, device: torch.device) -> Dict:
    checkpoint_path = _resolve_path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    return checkpoint


def _build_model_from_checkpoint(checkpoint: Dict, device: torch.device) -> torch.nn.Module:
    config = checkpoint["config"]
    model_cfg = config["model"]
    data_cfg = config["data"]
    npz_path = _resolve_path(data_cfg["npz_path"])
    dataset = PMSMWindowDataset(npz_path, split="train", as_channel_first=True)
    in_channels = dataset.X.shape[1]
    num_classes = len(dataset.label_names)
    model = build_model(
        {
            "in_channels": in_channels,
            "num_classes": num_classes,
            "hidden_channels": model_cfg.get("hidden_channels", (64, 128)),
            "kernel_sizes": model_cfg.get("kernel_sizes", (7, 5)),
            "dropout": model_cfg.get("dropout", 0.4),
            "dilations": model_cfg.get(
                "dilations",
                [1] * len(model_cfg.get("hidden_channels", (64, 128))),
            ),
            "aggregation": model_cfg.get("aggregation", "avg"),
            "head_hidden": model_cfg.get("head_hidden", 64),
        }
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model


def _collect_logits_labels(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    logits_list = []
    labels_list = []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model(inputs)
            logits_list.append(outputs.detach().cpu())
            labels_list.append(targets.detach().cpu())
    logits = torch.cat(logits_list, dim=0)
    labels = torch.cat(labels_list, dim=0)
    return logits, labels


def _expected_calibration_error(
    logits: torch.Tensor,
    labels: torch.Tensor,
    n_bins: int = 15,
) -> float:
    probs = torch.softmax(logits, dim=1)
    confidences, predictions = probs.max(dim=1)
    labels = labels.to(predictions.device)

    bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=logits.device)
    ece = torch.tensor(0.0, device=logits.device)
    total = logits.size(0)
    for bin_lower, bin_upper in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        bin_count = in_bin.float().sum()
        if bin_count.item() == 0:
            continue
        bin_confidence = confidences[in_bin].mean()
        bin_accuracy = (predictions[in_bin] == labels[in_bin]).float().mean()
        ece += (bin_count / total) * torch.abs(bin_confidence - bin_accuracy)
    return ece.item()


class TemperatureScaler(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.log_temp = torch.nn.Parameter(torch.zeros(1))

    @property
    def temperature(self) -> torch.Tensor:
        return torch.exp(self.log_temp)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature

    def fit(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        max_iter: int = 50,
    ) -> float:
        logits = logits.to(labels.device)
        optimizer = torch.optim.LBFGS(
            [self.log_temp],
            lr=0.1,
            max_iter=max_iter,
            line_search_fn="strong_wolfe",
        )

        def closure():
            optimizer.zero_grad()
            loss = F.cross_entropy(self.forward(logits), labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        return self.temperature.item()


@dataclass
class TemperatureScalingResult:
    temperature: float
    nll_before: float
    nll_after: float
    acc_before: float
    acc_after: float
    ece_before: float
    ece_after: float


def apply_temperature(
    logits: torch.Tensor,
    scaler: TemperatureScaler,
) -> torch.Tensor:
    with torch.no_grad():
        return scaler(logits)


def temperature_scale_checkpoint(
    checkpoint_path: Path,
    split: str = "val",
    batch_size: int = 256,
    device: Optional[str] = None,
    save_path: Optional[Path] = None,
) -> TemperatureScalingResult:
    torch_device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = _load_checkpoint(checkpoint_path, torch_device)
    config = checkpoint["config"]
    npz_path = _resolve_path(config["data"]["npz_path"])
    dataset = PMSMWindowDataset(npz_path, split=split, as_channel_first=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model = _build_model_from_checkpoint(checkpoint, torch_device)

    logits, labels = _collect_logits_labels(model, loader, torch_device)
    labels = labels.to(torch.long)
    nll_before = F.cross_entropy(logits, labels).item()
    preds_before = torch.argmax(logits, dim=1)
    acc_before = (preds_before == labels).float().mean().item()
    ece_before = _expected_calibration_error(logits, labels)

    scaler = TemperatureScaler()
    temp_value = scaler.fit(logits, labels)
    logits_scaled = scaler(logits)
    nll_after = F.cross_entropy(logits_scaled, labels).item()
    preds_after = torch.argmax(logits_scaled, dim=1)
    acc_after = (preds_after == labels).float().mean().item()
    ece_after = _expected_calibration_error(logits_scaled, labels)

    if save_path:
        save_path = _resolve_path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "temperature": temp_value,
                "checkpoint": str(_resolve_path(checkpoint_path)),
                "split": split,
                "nll_before": nll_before,
                "nll_after": nll_after,
                "acc_before": acc_before,
                "acc_after": acc_after,
                "ece_before": ece_before,
                "ece_after": ece_after,
            },
            save_path,
        )

    return TemperatureScalingResult(
        temperature=temp_value,
        nll_before=nll_before,
        nll_after=nll_after,
        acc_before=acc_before,
        acc_after=acc_after,
        ece_before=ece_before,
        ece_after=ece_after,
    )


def evaluate_with_temperature(
    checkpoint_path: Path,
    temperature: float,
    split: str = "test",
    batch_size: int = 256,
    device: Optional[str] = None,
) -> TemperatureScalingResult:
    torch_device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = _load_checkpoint(checkpoint_path, torch_device)
    config = checkpoint["config"]
    npz_path = _resolve_path(config["data"]["npz_path"])
    dataset = PMSMWindowDataset(npz_path, split=split, as_channel_first=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model = _build_model_from_checkpoint(checkpoint, torch_device)

    logits, labels = _collect_logits_labels(model, loader, torch_device)
    labels = labels.to(torch.long)
    nll_before = F.cross_entropy(logits, labels).item()
    preds_before = torch.argmax(logits, dim=1)
    acc_before = (preds_before == labels).float().mean().item()
    ece_before = _expected_calibration_error(logits, labels)

    scaler = TemperatureScaler()
    scaler.log_temp.data = torch.log(torch.tensor(temperature))
    logits_scaled = scaler(logits)
    nll_after = F.cross_entropy(logits_scaled, labels).item()
    preds_after = torch.argmax(logits_scaled, dim=1)
    acc_after = (preds_after == labels).float().mean().item()
    ece_after = _expected_calibration_error(logits_scaled, labels)

    return TemperatureScalingResult(
        temperature=temperature,
        nll_before=nll_before,
        nll_after=nll_after,
        acc_before=acc_before,
        acc_after=acc_after,
        ece_before=ece_before,
        ece_after=ece_after,
    )
