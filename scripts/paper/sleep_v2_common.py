"""Shared loading / preprocessing for the v2 sleep analysis (temporal PID, ds005555).

Preprocessing (identical for every script of the sleep track):
  0.5-60 Hz 4th-order Butterworth band-pass applied forward and backward (zero phase, second-order sections),
  IIR notch at 50 and 60 Hz (Q = 30, zero phase), scored 30-s epochs (stage_hum 0..4), 256 Hz.
"""
import os, sys, numpy as np, pandas as pd, mne
from scipy import signal as sps

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
import tpid

DATA = os.path.join(REPO, "data", "ds005555")
OUT = os.path.join(REPO, "results", "paper_v2", "sleep")
STAGES = {0: "Wake", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}
STAGE_ORDER = ["Wake", "N1", "N2", "N3", "REM"]
CHANNELS = ["PSG_F3", "PSG_F4", "PSG_C3", "PSG_C4", "PSG_O1", "PSG_O2"]
SUBJECTS = [f"sub-{i}" for i in range(1, 11)]
FS = 256.0
EPOCH_SEC = 30
W = int(EPOCH_SEC * FS)
LAGS_PRIMARY = [1, 2, 4, 8, 16, 32, 64, 128]
LAGS_CONTROL = [256, 512]
LAGS_ALL = LAGS_PRIMARY + LAGS_CONTROL
MAXLAG = 512


def preprocess(x, fs=FS, band=(0.5, 60.0), notch=(50.0, 60.0)):
    """Zero-phase 4th-order Butterworth band-pass + notches along the last axis."""
    sos = sps.butter(4, list(band), btype="band", fs=fs, output="sos")
    x = sps.sosfiltfilt(sos, x, axis=-1)
    for f0 in notch:
        b, a = sps.iirnotch(f0, 30, fs)
        x = sps.filtfilt(b, a, x, axis=-1)
    return x


def edf_path(sub):
    return os.path.join(DATA, sub, "eeg", f"{sub}_task-Sleep_acq-psg_eeg.edf")


def load_events(sub):
    ev = pd.read_csv(edf_path(sub).replace("_eeg.edf", "_events.tsv"), sep="\t")
    ev["stage_hum"] = pd.to_numeric(ev["stage_hum"], errors="coerce")
    return ev


def load_recording(sub, channels=CHANNELS, filt=True):
    """Return x (n_ch, n_times) in volts (filtered if filt) and the events table."""
    raw = mne.io.read_raw_edf(edf_path(sub), preload=False, verbose=False)
    assert float(raw.info["sfreq"]) == FS
    raw.pick(list(channels)); raw.load_data(verbose=False)
    x = raw.get_data()
    if filt:
        x = preprocess(x)
    return x, load_events(sub)


def epoch_index(ev, n_times):
    """Scored epochs that fit in the recording: arrays (start sample, stage code, row index in events)."""
    i0, st, row = [], [], []
    for k, (on, sv) in enumerate(zip(ev["onset"].values, ev["stage_hum"].values)):
        if not np.isfinite(sv) or int(sv) not in STAGES:
            continue
        s = int(round(on * FS))
        if s + W > n_times:
            continue
        i0.append(s); st.append(int(sv)); row.append(k)
    return np.array(i0), np.array(st), np.array(row)


def epochs_array(x1d, i0):
    """(n_epochs, W) view-copy of a single channel."""
    return np.stack([x1d[s:s + W] for s in i0])
