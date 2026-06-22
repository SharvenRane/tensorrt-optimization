"""Small torch models used as optimization targets.

These stand in for the large pretrained networks you would optimize in
production. The architecture is real (conv, batchnorm, residual add, linear
heads) so the export and optimization passes exercise meaningful graphs, but
the parameter counts stay tiny so everything runs offline on CPU.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TinyConvNet(nn.Module):
    """A small convolutional classifier with a residual block.

    The residual add and the batchnorm folding give the graph optimizers
    something real to simplify when the model is exported to ONNX.
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 10) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.block = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
        )
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(16, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        identity = x
        x = self.block(x)
        x = self.relu(x + identity)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.head(x)


class TinyMLP(nn.Module):
    """A small fully connected network for the non image code paths."""

    def __init__(self, in_features: int = 32, hidden: int = 64, num_classes: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
