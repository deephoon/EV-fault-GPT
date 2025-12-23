from pathlib import Path
from typing import Callable, Optional, Tuple

import joblib
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight


_SPLIT_SUFFIX = {
    "train": "tr",
    "val": "va",
    "test": "te",
}


class PMSMWindowDataset(Dataset):
    def __init__(
        self,
        npz_path: Path,
        split: str = "train",
        as_channel_first: bool = True,
        transform: Optional[Callable] = None,
        encoder_path: Optional[Path] = None,
    ):
        if split not in _SPLIT_SUFFIX:
            raise ValueError(f"Unknown split: {split}")
        npz_path = Path(npz_path)
        data = np.load(npz_path, allow_pickle=True)
        suffix = _SPLIT_SUFFIX[split]
        self.X = data[f"X_{suffix}"].copy()
        self.channels = data["channels"].copy()
        label_names = data["label_names"].copy()
        idx_key = f"y_{suffix}_idx"
        raw_key = f"y_{suffix}"
        encoder_path = encoder_path or (npz_path.parent / "label_encoder.joblib")
        if Path(encoder_path).exists():
            self.label_encoder: LabelEncoder = joblib.load(encoder_path)
        else:
            encoder = LabelEncoder()
            encoder.classes_ = np.array(label_names, dtype=object)
            self.label_encoder = encoder
        self.label_names = self.label_encoder.classes_.tolist()
        if idx_key in data:
            self.y = data[idx_key].copy()
        elif raw_key in data:
            self.y = self.label_encoder.transform(data[raw_key])
        else:
            raise KeyError(f"Neither {idx_key} nor {raw_key} found in npz.")
        data.close()

        self.as_channel_first = as_channel_first
        if as_channel_first:
            self.X = np.transpose(self.X, (0, 2, 1))  # (N,C,L)
        self.transform = transform

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # torch.from_numpy는 np.ndarray 이외 타입에 엄격하므로 as_tensor로 안전 변환
        x = torch.as_tensor(self.X[idx]).float()
        y = torch.as_tensor(self.y[idx], dtype=torch.long)
        if self.transform is not None:
            x = self.transform(x)
        return x, y


def create_dataloaders(
    npz_path: Path,
    batch_size: int,
    num_workers: int = 0,
    as_channel_first: bool = True,
    pin_memory: bool = False,
    encoder_path: Optional[Path] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_ds = PMSMWindowDataset(
        npz_path, split="train", as_channel_first=as_channel_first, encoder_path=encoder_path
    )
    val_ds = PMSMWindowDataset(
        npz_path, split="val", as_channel_first=as_channel_first, encoder_path=encoder_path
    )
    test_ds = PMSMWindowDataset(
        npz_path, split="test", as_channel_first=as_channel_first, encoder_path=encoder_path
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader


def compute_class_weights_from_dataset(dataset: PMSMWindowDataset) -> torch.Tensor:
    classes = np.unique(dataset.y)
    weights = compute_class_weight("balanced", classes=classes, y=dataset.y)
    tensor = torch.as_tensor(weights, dtype=torch.float32)
    return tensor
