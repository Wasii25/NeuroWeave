"""Drop epochs with extreme amplitudes (simple peak-to-peak threshold)."""
import mne
import numpy as np


def reject_artifacts(epochs: mne.Epochs, ptp_thresh_uv: float = 150.0) -> mne.Epochs:
    """Drop any epoch where peak-to-peak on any channel exceeds threshold."""
    thresh = ptp_thresh_uv * 1e-6  # μV → V
    reject_criteria = {ch_type: thresh for ch_type in ["eeg"]}
    epochs.drop_bad(reject=reject_criteria, verbose=False)
    return epochs
