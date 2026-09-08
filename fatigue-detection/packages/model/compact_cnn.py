"""
Cui et al. Methods 2021 CompactCNN (single-channel Oz) + multi-channel variant.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _normalize_batch(data: torch.Tensor) -> torch.Tensor:
    eps = 1e-5
    mean = data.mean(dim=(0, 2, 3), keepdim=True)
    var = ((data - mean) ** 2).mean(dim=(0, 2, 3), keepdim=True)
    return (data - mean) / torch.sqrt(var + eps)


class CuiBatchNorm(nn.Module):
    """Custom BN from Cui CompactCNN (no momentum; gamma/beta ~ U(-0.1,0.1))."""

    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.empty(1, dim, 1, 1).uniform_(-0.1, 0.1))
        self.beta = nn.Parameter(torch.empty(1, dim, 1, 1).uniform_(-0.1, 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _normalize_batch(x) * self.gamma + self.beta


class CuiCompactCNN(nn.Module):
    """
    Exact architecture from Cui et al. for 1×384 (or C×384 with C spatial height).
    Input: (B, 1, n_in_channels, 384) — use n_in_channels=1 for Oz.
    Output: logits (B, n_classes)  [LogSoftmax applied only when return_logprob=True]
    """

    def __init__(
        self,
        n_classes: int = 2,
        channels: int = 32,
        kernel_length: int = 64,
        sample_length: int = 384,
        n_in_channels: int = 1,
        return_logprob: bool = False,
    ):
        super().__init__()
        self.sample_length = sample_length
        self.n_in_channels = n_in_channels
        self.return_logprob = return_logprob
        self.conv = nn.Conv2d(1, channels, (n_in_channels, kernel_length))
        self.batch = CuiBatchNorm(channels)
        gap_w = sample_length - kernel_length + 1
        self.gap = nn.AvgPool2d((1, gap_w))
        self.fc = nn.Linear(channels, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        # (B,1,C,T) — for Oz, C=1
        t = x.shape[-1]
        if t > self.sample_length:
            x = x[..., : self.sample_length]
        elif t < self.sample_length:
            x = F.pad(x, (0, self.sample_length - t))
        if x.shape[2] != self.n_in_channels:
            # take first n_in_channels or pad
            if x.shape[2] > self.n_in_channels:
                x = x[:, :, : self.n_in_channels]
            else:
                x = F.pad(x, (0, 0, 0, self.n_in_channels - x.shape[2]))
        h = self.conv(x)
        h = F.elu(self.batch(h))
        h = self.gap(h).reshape(h.size(0), -1)
        logits = self.fc(h)
        if self.return_logprob:
            return F.log_softmax(logits, dim=1)
        return logits

    def features(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        t = x.shape[-1]
        if t > self.sample_length:
            x = x[..., : self.sample_length]
        elif t < self.sample_length:
            x = F.pad(x, (0, self.sample_length - t))
        if x.shape[2] != self.n_in_channels:
            if x.shape[2] > self.n_in_channels:
                x = x[:, :, : self.n_in_channels]
            else:
                x = F.pad(x, (0, 0, 0, self.n_in_channels - x.shape[2]))
        h = self.conv(x)
        h = F.elu(self.batch(h))
        return self.gap(h).reshape(h.size(0), -1)


# Backward-compatible alias used by train script --arch compact
class CompactCNN(CuiCompactCNN):
    def __init__(
        self,
        n_channels: int = 30,
        n_times: int = 384,
        n_classes: int = 2,
        dropout: float = 0.5,
    ):
        # Multi-channel: treat all channels as spatial height of first conv
        super().__init__(
            n_classes=n_classes,
            channels=32,
            kernel_length=64,
            sample_length=n_times,
            n_in_channels=n_channels,
            return_logprob=False,
        )
        self._dropout = dropout  # unused; kept for API compat
