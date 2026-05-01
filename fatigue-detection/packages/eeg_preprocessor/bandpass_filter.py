"""Bandpass filter + notch for power-line noise."""
import mne


def bandpass(raw: mne.io.BaseRaw, l_freq: float = 0.5, h_freq: float = 45.0,
             notch: float = 50.0) -> mne.io.BaseRaw:
    raw.filter(l_freq=l_freq, h_freq=h_freq, verbose=False)
    raw.notch_filter(freqs=notch, verbose=False)
    return raw
