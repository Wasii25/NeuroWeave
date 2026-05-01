"""
Stack per-epoch feature vectors into sliding sequences for the LSTM.
"""
import numpy as np


def build_sequences(features: np.ndarray, seq_len: int = 10) -> np.ndarray:
    """
    Args:
        features: shape (n_epochs, n_features)
        seq_len: number of epochs per LSTM sequence

    Returns:
        shape (n_sequences, seq_len, n_features)
    """
    n = len(features)
    if n < seq_len:
        raise ValueError(f"Need >= {seq_len} epochs, got {n}")
    seqs = np.stack([features[i:i + seq_len] for i in range(n - seq_len + 1)])
    return seqs.astype(np.float32)
