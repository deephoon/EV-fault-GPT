from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dropout: float = 0.0,
        dilation: int = 1,
    ):
        super().__init__()
        padding = ((kernel_size - 1) * dilation) // 2
        self.conv1 = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.bn1 = nn.BatchNorm1d(channels)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.act(x + residual)
        return x


class OneDCNNFaultDetector(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        hidden_channels=(64, 128),
        kernel_sizes=(7, 5),
        dropout: float = 0.4,
        dilations: Optional[Sequence[int]] = None,
        aggregation: str = "avg",
        head_hidden: int = 64,
    ):
        super().__init__()
        assert len(hidden_channels) == len(kernel_sizes)
        if dilations is None:
            dilations = [1] * len(hidden_channels)
        assert len(dilations) == len(hidden_channels)

        layers = []
        prev_c = in_channels
        for out_c, k, d in zip(hidden_channels, kernel_sizes, dilations):
            padding = ((k - 1) * d) // 2
            layers.extend(
                [
                    nn.Conv1d(
                        prev_c,
                        out_c,
                        kernel_size=k,
                        padding=padding,
                        dilation=d,
                    ),
                    nn.BatchNorm1d(out_c),
                    nn.ReLU(),
                ]
            )
            layers.append(ResidualBlock(out_c, k, dropout=dropout, dilation=d))
            prev_c = out_c
        self.features = nn.Sequential(*layers)

        aggregation = aggregation.lower()
        if aggregation not in {"avg", "avgmax"}:
            raise ValueError(f"Unsupported aggregation: {aggregation}")
        self.aggregation = aggregation
        if aggregation == "avgmax":
            self.avg_pool = nn.AdaptiveAvgPool1d(1)
            self.max_pool = nn.AdaptiveMaxPool1d(1)
            pooled_channels = prev_c * 2
        else:
            self.avg_pool = nn.AdaptiveAvgPool1d(1)
            self.max_pool = None
            pooled_channels = prev_c

        if head_hidden <= 0:
            raise ValueError("head_hidden must be positive.")

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(pooled_channels, head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        if self.aggregation == "avgmax":
            x_avg = self.avg_pool(x)
            x_max = self.max_pool(x)
            x = torch.cat([x_avg, x_max], dim=1)
        else:
            x = self.avg_pool(x)
        x = self.head(x)
        return x


def build_model(config: Dict) -> nn.Module:
    model = OneDCNNFaultDetector(
        in_channels=config["in_channels"],
        num_classes=config["num_classes"],
        hidden_channels=tuple(config.get("hidden_channels", (64, 128))),
        kernel_sizes=tuple(config.get("kernel_sizes", (7, 5))),
        dropout=config.get("dropout", 0.4),
        dilations=tuple(config.get("dilations", [1] * len(config.get("hidden_channels", (64, 128))))),
        aggregation=config.get("aggregation", "avg"),
        head_hidden=config.get("head_hidden", 64),
    )
    return model
