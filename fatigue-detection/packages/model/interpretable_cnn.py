"""
Cui et al. TNNLS 2022 InterpretableCNN for multi-channel SADT EEG.
Input: (B, 1, n_channels, n_times)  e.g. (B, 1, 30, 384)
Output: logits or log-probs

Paper BN uses track_running_stats=False (batch stats only). That matches
batch=50 eval, but at batch=1 + GAP it collapses features → ~constant 56%
softmax. For online/API inference, call install_running_batchnorm() once
on train windows, then model.eval() with B=1 is valid.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class InterpretableCNN(nn.Module):
    def __init__(
        self,
        n_classes: int = 2,
        n_channels: int = 30,
        n_times: int = 384,
        N1: int = 16,
        d: int = 2,
        kernel_length: int = 64,
        return_logprob: bool = False,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.n_times = n_times
        self.return_logprob = return_logprob
        self.pointwise = nn.Conv2d(1, N1, (n_channels, 1))
        self.depthwise = nn.Conv2d(N1, d * N1, (1, kernel_length), groups=N1)
        self.activ = nn.ReLU()
        # paper: track_running_stats=False
        self.batchnorm = nn.BatchNorm2d(d * N1, track_running_stats=False)
        self.gap = nn.AvgPool2d((1, n_times - kernel_length + 1))
        self.fc = nn.Linear(d * N1, n_classes)
        self._feat_dim = d * N1

    def features(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        t = x.shape[-1]
        if t > self.n_times:
            x = x[..., : self.n_times]
        elif t < self.n_times:
            x = F.pad(x, (0, self.n_times - t))
        if x.shape[2] != self.n_channels:
            if x.shape[2] > self.n_channels:
                x = x[:, :, : self.n_channels]
            else:
                x = F.pad(x, (0, 0, 0, self.n_channels - x.shape[2]))
        h = self.pointwise(x)
        h = self.depthwise(h)
        h = self.activ(h)
        h = self.batchnorm(h)
        h = self.gap(h).reshape(h.size(0), -1)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        logits = self.fc(feat)
        if self.return_logprob:
            return F.log_softmax(logits, dim=1)
        return logits


def install_running_batchnorm(
    model: InterpretableCNN,
    eeg: np.ndarray,
    *,
    batch_size: int = 50,
    momentum: float = 0.1,
) -> InterpretableCNN:
    """
    Replace paper BN (no running stats) with BN that has frozen running
    mean/var estimated on ``eeg`` (N, C, T). Enables trustworthy B=1 eval.
    """
    old = model.batchnorm
    new = nn.BatchNorm2d(
        old.num_features,
        eps=old.eps,
        momentum=momentum,
        affine=True,
        track_running_stats=True,
    )
    with torch.no_grad():
        new.weight.copy_(old.weight)
        new.bias.copy_(old.bias)
        new.running_mean.zero_()
        new.running_var.fill_(1.0)
        new.num_batches_tracked.zero_()
    model.batchnorm = new
    model.train()
    eeg = np.asarray(eeg, dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(eeg), batch_size):
            xb = torch.tensor(eeg[i : i + batch_size, None])
            model(xb)
    model.eval()
    return model


def save_bn_running_state(model: InterpretableCNN, path: str | Path) -> None:
    bn = model.batchnorm
    if not bn.track_running_stats:
        raise ValueError("BN has no running stats to save")
    torch.save(
        {
            "weight": bn.weight.detach().cpu(),
            "bias": bn.bias.detach().cpu(),
            "running_mean": bn.running_mean.detach().cpu(),
            "running_var": bn.running_var.detach().cpu(),
            "num_batches_tracked": bn.num_batches_tracked.detach().cpu(),
            "eps": bn.eps,
            "momentum": bn.momentum,
            "num_features": bn.num_features,
        },
        path,
    )


def load_bn_running_state(model: InterpretableCNN, path: str | Path) -> InterpretableCNN:
    blob = torch.load(path, map_location="cpu")
    new = nn.BatchNorm2d(
        int(blob["num_features"]),
        eps=float(blob.get("eps", 1e-5)),
        momentum=float(blob.get("momentum", 0.1)),
        affine=True,
        track_running_stats=True,
    )
    with torch.no_grad():
        new.weight.copy_(blob["weight"])
        new.bias.copy_(blob["bias"])
        new.running_mean.copy_(blob["running_mean"])
        new.running_var.copy_(blob["running_var"])
        new.num_batches_tracked.copy_(blob["num_batches_tracked"])
    model.batchnorm = new
    model.eval()
    return model
