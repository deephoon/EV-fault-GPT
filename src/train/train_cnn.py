import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from src.data.pmsm_dataset import (
    PMSMWindowDataset,
    compute_class_weights_from_dataset,
    create_dataloaders,
)
from src.models.model_1dcnn import build_model
from src.utils.seed import fix_seed
from src.utils.paths import ROOT


def load_config(path: Path) -> Dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def resolve_device(request: str) -> torch.device:
    if request == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(request)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    grad_clip: float = None,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    for batch in loader:
        inputs, targets = batch
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        if grad_clip is not None and grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        preds = torch.argmax(logits, dim=1)
        all_preds.append(preds.detach().cpu())
        all_targets.append(targets.detach().cpu())

    total = len(loader.dataset)
    avg_loss = total_loss / total
    preds = torch.cat(all_preds).numpy()
    targets = torch.cat(all_targets).numpy()
    acc = accuracy_score(targets, preds)
    f1_macro = f1_score(targets, preds, average="macro", zero_division=0)
    f1_weighted = f1_score(targets, preds, average="weighted", zero_division=0)

    return {
        "loss": avg_loss,
        "accuracy": acc,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        logits = model(inputs)
        loss = criterion(logits, targets)

        total_loss += loss.item() * inputs.size(0)
        preds = torch.argmax(logits, dim=1)
        all_preds.append(preds.cpu())
        all_targets.append(targets.cpu())

    total = len(loader.dataset)
    avg_loss = total_loss / total
    preds = torch.cat(all_preds).numpy()
    targets = torch.cat(all_targets).numpy()
    acc = accuracy_score(targets, preds)
    f1_macro = f1_score(targets, preds, average="macro", zero_division=0)
    f1_weighted = f1_score(targets, preds, average="weighted", zero_division=0)

    return {
        "loss": avg_loss,
        "accuracy": acc,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
    }


def train_model_from_config(
    config: Dict,
    run_name: Optional[str] = None,
    save_artifacts: bool = True,
) -> Dict:
    config = deepcopy(config)
    data_cfg = config["data"]
    train_cfg = config["training"]
    model_cfg = config["model"]

    fix_seed(train_cfg.get("seed", 42))

    def resolve_path(p: Path) -> Path:
        p = Path(p)
        return p if p.is_absolute() else ROOT / p

    npz_path = resolve_path(data_cfg["npz_path"])
    encoder_path = resolve_path(data_cfg["encoder_path"]) if data_cfg.get("encoder_path") else None
    if encoder_path is None:
        default_encoder = npz_path.parent / "label_encoder.joblib"
        if default_encoder.exists():
            encoder_path = default_encoder
    if encoder_path is not None:
        config["data"]["encoder_path"] = str(Path(encoder_path).relative_to(ROOT))
    batch_size = train_cfg["batch_size"]
    num_workers = train_cfg.get("num_workers", 0)
    device = resolve_device(train_cfg.get("device", "auto"))
    pin_memory = device.type == "cuda"

    train_loader, val_loader, test_loader = create_dataloaders(
        npz_path,
        batch_size=batch_size,
        num_workers=num_workers,
        as_channel_first=True,
        pin_memory=pin_memory,
        encoder_path=encoder_path,
    )
    train_dataset: PMSMWindowDataset = train_loader.dataset  # type: ignore

    in_channels = train_dataset.X.shape[1]
    num_classes = len(train_dataset.label_names)

    hidden_channels = model_cfg.get("hidden_channels", (64, 128))
    kernel_sizes = model_cfg.get("kernel_sizes", (7, 5))
    model_params = {
        "in_channels": in_channels,
        "num_classes": num_classes,
        "hidden_channels": hidden_channels,
        "kernel_sizes": kernel_sizes,
        "dropout": model_cfg.get("dropout", 0.4),
        "dilations": model_cfg.get(
            "dilations", [1] * len(hidden_channels)
        ),
        "aggregation": model_cfg.get("aggregation", "avg"),
        "head_hidden": model_cfg.get("head_hidden", 128),
    }
    model = build_model(model_params).to(device)

    class_weights = compute_class_weights_from_dataset(train_dataset).to(device)
    weight_power = train_cfg.get("class_weight_power", 1.0)
    if weight_power != 1.0:
        class_weights = class_weights.pow(weight_power)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=train_cfg.get("label_smoothing", 0.0),
    )
    optimizer = optim.AdamW(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg.get("weight_decay", 0.0),
    )
    scheduler_cfg = train_cfg.get("scheduler")
    scheduler = None
    scheduler_type = None
    if scheduler_cfg:
        scheduler_type = scheduler_cfg.get("type")
        if scheduler_type == "reduce_on_plateau":
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="max",
                factor=scheduler_cfg.get("factor", 0.5),
                patience=scheduler_cfg.get("patience", 2),
                min_lr=scheduler_cfg.get("min_lr", 1e-6),
            )
        elif scheduler_type == "cosine":
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=scheduler_cfg.get("T_max", train_cfg["epochs"]),
                eta_min=scheduler_cfg.get("min_lr", 1e-6),
            )
        else:
            raise ValueError(f"Unsupported scheduler type: {scheduler_type}")

    grad_clip = train_cfg.get("grad_clip")
    epochs = train_cfg["epochs"]
    patience = train_cfg.get("patience", 5)

    history = []
    best_val_f1 = -float("inf")
    best_state = None
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, grad_clip=grad_clip
        )
        val_metrics = evaluate(model, val_loader, criterion, device)
        history.append(
            {
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
            }
        )

        val_f1 = val_metrics["f1_macro"]
        if scheduler is not None:
            if scheduler_type == "reduce_on_plateau":
                scheduler.step(val_f1)
            else:
                scheduler.step()
        improved = val_f1 > best_val_f1
        if improved:
            best_val_f1 = val_f1
            best_state = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
            }
            patience_counter = 0
        else:
            patience_counter += 1

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch}/{epochs} | "
            f"train_f1={train_metrics['f1_macro']:.3f} "
            f"val_f1={val_metrics['f1_macro']:.3f} "
            f"val_acc={val_metrics['accuracy']:.3f} "
            f"lr={current_lr:.2e}"
        )

        if patience_counter >= patience:
            print("Early stopping triggered.")
            break

    if best_state is None:
        best_state = {
            "epoch": epochs,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
        }

    model.load_state_dict(best_state["model_state"])
    test_metrics = evaluate(model, test_loader, criterion, device)

    results_dir = ROOT / "experiments" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    suffix = run_name or "cnn_baseline"
    model_out = results_dir / f"{suffix}.pt"
    metrics_out = results_dir / f"{suffix}_metrics.json"

    if save_artifacts:
        torch.save(
            {
                "config": config,
                "model_state": best_state["model_state"],
                "label_names": train_dataset.label_names,
                "best_epoch": best_state["epoch"],
                "test_metrics": test_metrics,
            },
            model_out,
        )

        with open(metrics_out, "w") as f:
            json.dump(
                {
                    "history": history,
                    "best_epoch": best_state["epoch"],
                    "best_val_f1": best_val_f1,
                    "test_metrics": test_metrics,
                },
                f,
                indent=2,
            )

        print("Saved model to", model_out)
        print("Test metrics:", test_metrics)

    return {
        "history": history,
        "best_epoch": best_state["epoch"],
        "best_val_f1": best_val_f1,
        "test_metrics": test_metrics,
        "model_path": str(model_out.relative_to(ROOT)) if save_artifacts else None,
        "metrics_path": str(metrics_out.relative_to(ROOT)) if save_artifacts else None,
        "config": config,
    }


def main():
    parser = argparse.ArgumentParser(description="Train a 1D-CNN on PMSM dataset.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/cnn_config.yaml"),
        help="Path to YAML config.",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    train_model_from_config(config)


if __name__ == "__main__":
    main()
