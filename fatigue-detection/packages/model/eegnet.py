"""
EEGNet-style CNN for raw EEG alert/drowsy classification.
Input:  (batch, 1, n_channels, n_times)  — e.g. (B, 1, 30, 384)
Output: (batch, n_classes) logits
"""
from __future__ import annotations

import torch
import torch.nn as nn


class EEGNet(nn.Module):
    """Compact EEGNet (Lawhern et al.) adapted for SADT 30×384 @ 128 Hz."""

    def __init__(
        self,
        n_channels: int = 30,
        n_times: int = 384,
        n_classes: int = 2,
        dropout: float = 0.5,
        F1: int = 8,
        D: int = 2,
        F2: int | None = None,
        kern_length: int = 64,
    ):
        super().__init__()
        if F2 is None:
            F2 = F1 * D

        self.n_channels = n_channels
        self.n_times = n_times
        self.n_classes = n_classes

        # Temporal conv (same padding via explicit pad)
        pad = kern_length // 2
        self.temporal = nn.Sequential(
            nn.Conv2d(1, F1, (1, kern_length), padding=(0, pad), bias=False),
            nn.BatchNorm2d(F1),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.separable = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_times)
            feat = self._encode(dummy)
            self._feat_dim = feat.shape[1]

        self.classifier = nn.Linear(self._feat_dim, n_classes)

    def _crop_time(self, x: torch.Tensor, target: int) -> torch.Tensor:
        t = x.shape[-1]
        if t == target:
            return x
        if t > target:
            return x[..., :target]
        return nn.functional.pad(x, (0, target - t))

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self.temporal(x)
        x = self._crop_time(x, self.n_times)
        x = self.spatial(x)
        x = self.separable(x)
        return x.reshape(x.size(0), -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, 1, n_channels, n_times) or (batch, n_channels, n_times)
        Returns:
            logits: (batch, n_classes)
        """
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = self._crop_time(x, self.n_times)
        feat = self._encode(x)
        if feat.shape[1] != self._feat_dim:
            if feat.shape[1] > self._feat_dim:
                feat = feat[:, : self._feat_dim]
            else:
                feat = nn.functional.pad(feat, (0, self._feat_dim - feat.shape[1]))
        return self.classifier(feat)
