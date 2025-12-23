from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader

from src.data.pmsm_dataset import PMSMWindowDataset
from src.eval.analysis import _build_model_from_checkpoint, _load_checkpoint


def ensemble_evaluate(
    checkpoints: Iterable[Path],
    split: str = "test",
    batch_size: int = 256,
    device: Optional[str] = None,
) -> dict:
    checkpoint_paths = [Path(p) for p in checkpoints]
    if not checkpoint_paths:
        raise ValueError("No checkpoints provided for ensemble evaluation.")

    torch_device = torch.device(device) if device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    first_ckpt = _load_checkpoint(checkpoint_paths[0], torch_device)
    config = first_ckpt["config"]
    npz_path = Path(config["data"]["npz_path"])
    dataset = PMSMWindowDataset(npz_path, split=split, as_channel_first=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    accum_logits = None
    for ckpt_path in checkpoint_paths:
        checkpoint = _load_checkpoint(ckpt_path, torch_device)
        model = _build_model_from_checkpoint(checkpoint, torch_device)
        model.eval()
        logits_list = []
        with torch.no_grad():
            for inputs, _ in loader:
                inputs = inputs.to(torch_device)
                logits = model(inputs)
                logits_list.append(logits.cpu())
        logits_all = torch.cat(logits_list, dim=0)
        if accum_logits is None:
            accum_logits = logits_all
        else:
            accum_logits += logits_all

    avg_logits = accum_logits / len(checkpoint_paths)
    probs = torch.softmax(avg_logits, dim=1).numpy()
    y_pred = probs.argmax(axis=1)
    y_true = dataset.y

    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    report = classification_report(
        y_true,
        y_pred,
        target_names=dataset.label_names.tolist(),
        zero_division=0,
    )

    return {
        "accuracy": acc,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "report": report,
        "y_pred": y_pred,
        "y_true": y_true,
        "label_names": dataset.label_names.tolist(),
    }
