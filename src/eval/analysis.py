from pathlib import Path
from typing import Dict, Optional, Tuple, Sequence

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from src.data.pmsm_dataset import PMSMWindowDataset
from src.models.model_1dcnn import build_model
from src.xai.cam1d import GradCAM1D
from src.utils.paths import ROOT


def _resolve_path(path_like: Path) -> Path:
    path = Path(path_like)
    return path if path.is_absolute() else ROOT / path


def _load_checkpoint(checkpoint_path: Path, device: torch.device) -> Dict:
    checkpoint_path = _resolve_path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    return checkpoint


def _resolve_data_path(path_str: str) -> Path:
    return _resolve_path(path_str)


def _to_list(seq) -> list:
    if isinstance(seq, list):
        return seq
    if hasattr(seq, "tolist"):
        result = seq.tolist()
        return result if isinstance(result, list) else list(result)
    return list(seq)


def _build_model_from_checkpoint(checkpoint: Dict, device: torch.device) -> torch.nn.Module:
    config = checkpoint["config"]
    model_cfg = config["model"]
    data_cfg = config["data"]
    npz_path = _resolve_data_path(data_cfg["npz_path"])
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


def _get_available_layer_names(model: torch.nn.Module) -> Dict[str, torch.nn.Module]:
    return {name: module for name, module in model.named_modules()}


def _get_default_target_layer(model: torch.nn.Module) -> str:
    conv_names = [name for name, module in model.named_modules() if isinstance(module, torch.nn.Conv1d)]
    if not conv_names:
        raise ValueError("Model does not contain any Conv1d layers for Grad-CAM.")
    return conv_names[-1]


def evaluate_checkpoint(
    checkpoint_path: Path,
    split: str = "test",
    batch_size: int = 256,
    device: Optional[str] = None,
) -> Dict:
    torch_device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = _load_checkpoint(checkpoint_path, torch_device)
    config = checkpoint["config"]
    npz_path = _resolve_data_path(config["data"]["npz_path"])
    if not npz_path.exists():
        raise FileNotFoundError(f"NPZ file not found: {npz_path}")
    dataset = PMSMWindowDataset(npz_path, split=split, as_channel_first=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model = _build_model_from_checkpoint(checkpoint, torch_device)

    all_preds = []
    all_targets = []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(torch_device)
            logits = model(inputs)
            preds = torch.argmax(logits, dim=1)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    label_names = _to_list(dataset.label_names)
    labels = list(range(len(label_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )
    return {
        "confusion_matrix": cm,
        "report": report,
        "label_names": label_names,
        "y_pred": y_pred,
        "y_true": y_true,
    }


def compute_gradcam(
    checkpoint_path: Path,
    sample_index: int = 0,
    target_layer: Optional[str] = None,
    split: str = "test",
    device: Optional[str] = None,
    target_class: Optional[int] = None,
) -> Dict:
    torch_device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = _load_checkpoint(checkpoint_path, torch_device)
    config = checkpoint["config"]
    npz_path = _resolve_data_path(config["data"]["npz_path"])
    dataset = PMSMWindowDataset(npz_path, split=split, as_channel_first=True)
    num_samples = len(dataset)
    if sample_index < 0:
        sample_index = num_samples + sample_index
    if not (0 <= sample_index < num_samples):
        raise IndexError(f"sample_index {sample_index} out of range (0,{num_samples-1})")

    model = _build_model_from_checkpoint(checkpoint, torch_device)
    available_layers = _get_available_layer_names(model)
    if target_layer is None:
        target_layer = _get_default_target_layer(model)
    if target_layer not in available_layers:
        raise ValueError(
            f"Target layer '{target_layer}' not found. Available layers include: "
            f"{', '.join(list(available_layers.keys())[-10:])}"
        )
    gradcam = GradCAM1D(model, target_layer=target_layer, use_cuda=torch_device.type == "cuda")

    x_tensor, y_tensor = dataset[sample_index]
    x_tensor = x_tensor.unsqueeze(0)  # (1,C,L)
    cam_result = gradcam(x_tensor, target_class=target_class)

    with torch.no_grad():
        logits = model(x_tensor.to(torch_device)).cpu().squeeze(0)
        probs = torch.softmax(logits, dim=0).numpy()
        pred = int(torch.argmax(logits).item())

    input_array = (
        dataset.X[sample_index] if isinstance(dataset.X, np.ndarray) else x_tensor.squeeze(0).cpu().numpy()
    )
    channels = _to_list(dataset.channels) if hasattr(dataset, "channels") else [f"ch_{i}" for i in range(input_array.shape[0])]

    return {
        "cam": cam_result.cam.numpy(),
        "input": input_array,
        "label": int(y_tensor.item()),
        "prediction": pred,
        "logits": logits.numpy(),
        "probs": probs,
        "channels": channels,
        "label_names": _to_list(dataset.label_names),
        "sample_index": sample_index,
        "target_layer": target_layer,
    }


def compute_channel_saliency(
    checkpoint_path: Path,
    split: str = "test",
    batch_size: int = 128,
    max_batches: int = 10,
    device: Optional[str] = None,
) -> Dict:
    torch_device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = _load_checkpoint(checkpoint_path, torch_device)
    config = checkpoint["config"]
    npz_path = _resolve_data_path(config["data"]["npz_path"])
    dataset = PMSMWindowDataset(npz_path, split=split, as_channel_first=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model = _build_model_from_checkpoint(checkpoint, torch_device)

    channel_importance = None
    total_samples = 0
    for batch_idx, (inputs, targets) in enumerate(loader):
        inputs = inputs.to(torch_device)
        inputs.requires_grad_(True)
        targets = targets.to(torch_device)
        logits = model(inputs)
        selected = logits.gather(1, targets.unsqueeze(1)).squeeze()
        selected.sum().backward()

        # stay in torch to avoid numpy import issues during reduction
        grads = inputs.grad.detach().abs()  # (B,C,L) on device
        saliency = grads.mean(dim=2)  # average over time -> (B,C)

        if channel_importance is None:
            channel_importance = saliency.sum(dim=0)  # (C,)
        else:
            channel_importance += saliency.sum(dim=0)
        total_samples += inputs.size(0)

        model.zero_grad(set_to_none=True)
        inputs.requires_grad_(False)

        if max_batches is not None and batch_idx + 1 >= max_batches:
            break

    if channel_importance is None:
        raise ValueError("No data processed for saliency computation.")

    channel_importance = (channel_importance / total_samples).cpu()
    channel_importance = channel_importance / channel_importance.sum()
    return {
        "channel_importance": channel_importance.numpy(),
        "channels": _to_list(dataset.channels),
        "label_names": _to_list(dataset.label_names),
    }
