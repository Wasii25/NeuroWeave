"""Slice continuous raw into fixed-length epochs."""
import mne
import numpy as np


def split_epochs(raw: mne.io.BaseRaw, length_s: float = 2.0,
                 overlap_s: float = 0.5) -> mne.Epochs:
    events = mne.make_fixed_length_events(raw, duration=length_s,
                                          overlap=overlap_s, verbose=False)
    epochs = mne.Epochs(raw, events, tmin=0, tmax=length_s,
                        baseline=None, preload=True, verbose=False)
    return epochs
