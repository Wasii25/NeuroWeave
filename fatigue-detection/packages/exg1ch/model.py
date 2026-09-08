"""1-channel EXG / consumer EEG drowsiness models (isolated from SADT CNN)."""
from __future__ import annotations

import torch
import torch.nn as nn


class CNN1D(nn.Module):
    """Small 1D CNN over a single EEG channel: (B, 1, T) -> logits (B, 2)."""

    def __init__(
        self,
        n_classes: int = 2,
        channels: list[int] | None = None,
        kernel_sizes: list[int] | None = None,
        dropout: float = 0.3,
    ):
        super().__init__()
        channels = channels or [16, 32]
        kernel_sizes = kernel_sizes or [7, 5]
        layers: list[nn.Module] = []
        in_ch = 1
        for out_ch, k in zip(channels, kernel_sizes):
            layers += [
                nn.Conv1d(in_ch, out_ch, kernel_size=k, padding=k // 2),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(2),
                nn.Dropout(dropout),
            ]
            in_ch = out_ch
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(in_ch, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        return self.head(self.backbone(x))


class CNNBiLSTM(nn.Module):
    """
    1D CNN feature extractor + BiLSTM temporal model.
    Input: (B, 1, T) raw / filtered single-channel EEG.
    Output: logits (B, n_classes).
    """

    def __init__(
        self,
        n_classes: int = 2,
        cnn_channels: list[int] | None = None,
        kernel_sizes: list[int] | None = None,
        lstm_hidden: int = 64,
        lstm_layers: int = 1,
        dropout: float = 0.3,
    ):
        super().__init__()
        cnn_channels = cnn_channels or [16, 32]
        kernel_sizes = kernel_sizes or [7, 5]
        layers: list[nn.Module] = []
        in_ch = 1
        for out_ch, k in zip(cnn_channels, kernel_sizes):
            layers += [
                nn.Conv1d(in_ch, out_ch, kernel_size=k, padding=k // 2),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(2),
                nn.Dropout(dropout),
            ]
            in_ch = out_ch
        self.cnn = nn.Sequential(*layers)
        self.lstm = nn.LSTM(
            input_size=in_ch,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.0 if lstm_layers == 1 else dropout,
        )
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden * 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (B, 1, T)
        h = self.cnn(x)  # (B, C, T')
        h = h.transpose(1, 2)  # (B, T', C)
        out, _ = self.lstm(h)
        return self.fc(out[:, -1, :])


def build_model(cfg: dict) -> nn.Module:
    mcfg = cfg.get("model", {})
    typ = str(mcfg.get("type", "cnn_bilstm")).lower()
    n_classes = int(cfg.get("n_classes", 2))
    dropout = float(mcfg.get("dropout", 0.3))
    channels = list(mcfg.get("cnn_channels", [16, 32]))
    kernels = list(mcfg.get("kernel_sizes", [7, 5]))
    if typ in ("cnn1d", "cnn"):
        return CNN1D(
            n_classes=n_classes,
            channels=channels,
            kernel_sizes=kernels,
            dropout=dropout,
        )
    return CNNBiLSTM(
        n_classes=n_classes,
        cnn_channels=channels,
        kernel_sizes=kernels,
        lstm_hidden=int(mcfg.get("lstm_hidden", 64)),
        lstm_layers=int(mcfg.get("lstm_layers", 1)),
        dropout=dropout,
    )
