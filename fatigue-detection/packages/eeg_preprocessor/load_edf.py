"""Load raw EEG from .edf or .csv into an MNE Raw object."""
import mne
from pathlib import Path


def load_raw(path: str | Path, sfreq: float = 256) -> mne.io.BaseRaw:
    path = Path(path)
    if path.suffix == ".edf":
        raw = mne.io.read_raw_edf(str(path), preload=True, verbose=False)
    elif path.suffix == ".csv":
        import numpy as np, pandas as pd
        df = pd.read_csv(path, index_col=0)
        ch_names = df.columns.tolist()
        info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
        raw = mne.io.RawArray(df.values.T * 1e-6, info, verbose=False)  # μV → V
    else:
        raise ValueError(f"Unsupported format: {path.suffix}")
    return raw
