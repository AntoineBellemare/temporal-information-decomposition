#!/usr/bin/env python3
"""
TII EEG Sleep Compute — Temporal Integration Index for PSG EEG
===============================================================

Computes PhiID-based Temporal Integration Index (TII) on sleep PSG EEG data
using Takens delay embedding at multiple temporal scales (τ).

Key features:
- Takens embedding: t, t+τ, t+2τ, t+3τ  (single lag parameter, no two-lag problem)
- τ values from ~30 ms to 10 minutes (multi-scale)
- 30-second non-overlapping windows (matching sleep epoch duration)
- Sleep stage annotations per window
- Phase-shuffled surrogate baseline
- Band-filtered analysis support

Data: OpenNeuro ds005555 (PSG EEG)

Usage:
    python TII_eeg_sleep_compute.py                      # all 6 electrodes
    python TII_eeg_sleep_compute.py --channels PSG_C3    # single channel
    python TII_eeg_sleep_compute.py --channels PSG_F3 PSG_O1  # subset

Output (per channel, per band):
    tii_per_window_{hash}.csv     — TII / divergence / z-score per window per metric
    metrics_by_tau_{hash}.npz     — Raw metric values per τ per window
    surrogate_stats_{hash}.npz    — Surrogate divergence mean/std
    stage_labels_{hash}.csv       — Sleep stage per window
    params_{hash}.json            — Analysis parameters
"""

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import subprocess
import sys
import time
import warnings
import argparse
import hashlib
import json
from tqdm import tqdm

warnings.filterwarnings('ignore')

from scipy.signal import butter, filtfilt, iirnotch
from scipy.stats import zscore as scipy_zscore

try:
    import mne
    mne.set_log_level('ERROR')
except ImportError:
    print("MNE-Python is required. Install with: pip install mne")
    sys.exit(1)

# Add PhiID path
SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(PROJECT_DIR / "integrated-info-decomp"))

from phyid.calculate import (
    _get_entropy_four_vec,
    _get_coinfo_four_vec,
    _get_redundancy_four_vec,
    _get_double_redundancy_four_vec,
    _get_atoms_four_vec,
)

# =============================================================================
# CONFIGURATION
# =============================================================================

DATA_DIR = PROJECT_DIR / "data" / "ds005555"
RESULTS_DIR = PROJECT_DIR / "results" / "phiid" / "tii_eeg_sleep"

SUBJECTS = [f"sub-{i}" for i in range(1, 11)]
ALL_EEG_CHANNELS = ["PSG_F3", "PSG_F4", "PSG_C3", "PSG_C4", "PSG_O1", "PSG_O2"]
# ALL_EEG_CHANNELS = ["PSG_C3", "PSG_O1", "PSG_F3"]
DURATION_HOURS = 7
WINDOW_SEC = 15          # non-overlapping 30-s sleep epochs
N_SURROGATES = 3

# τ values in seconds — log-spaced from ~30 ms to 10 min
TAU_SEC = [0.031, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0, 300.0, 450.0, 600.0]
TAU_SEC = [30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0, 300.0, 330.0, 360.0, 390.0, 420.0, 450.0]
TAU_SEC = list(range(15, 301, 15))
# Band-filtered analysis (set to None for broadband only)
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13),
         "sigma": (11, 16), "beta": (16, 30)}

BANDS = None

STAGE_ORDER = ['Wake', 'N1', 'N2', 'N3', 'REM']

# Same-stage filter: discard windows whose Takens embedding spans a stage transition
SAME_STAGE_FILTER = True

# Autocorrelation regime boundary — delays below this are "within autocorrelation"
# and delays >= this are "above autocorrelation"
AUTOCORR_BOUNDARY_SEC = WINDOW_SEC  # 30 s

# Per-window z-scoring: normalize each segment to zero mean, unit variance
# before Takens embedding.  This removes amplitude/power differences between
# sleep stages so that TII reflects temporal *structure*, not signal power.
ZSCORE_WINDOWS = True

# PhiID atom names
ATOM_NAMES = ['rtr', 'rtx', 'rty', 'rts', 'xtr', 'xtx', 'xty', 'xts',
              'ytr', 'ytx', 'yty', 'yts', 'str', 'stx', 'sty', 'sts']

# Information Dynamics metric definitions (6 metrics)
DYNAMICS_GROUPS = {
    'Storage':            ['rtr', 'xtx', 'yty', 'sts'],
    'Copy':               ['xtx', 'yty'],
    'Transfer':           ['xty', 'ytx'],
    'Erasure':            ['rtx', 'rty'],
    'Upward_causation':   ['xts', 'yts', 'rts'],
    'Downward_causation': ['stx', 'sty', 'str'],
}

# IIT-inspired metrics (4 metrics)
IIT_METRICS = {
    'Information_storage':    ['xtx', 'yty', 'rtr', 'sts'],
    'Transfer_entropy':       ['xty', 'xtr', 'str', 'sty'],
    'Causal_density':         ['xtr', 'ytr', 'sty', 'str', 'str', 'xty', 'ytx', 'stx'],
    'Integrated_information': ['rts', 'xts', 'sts', 'sty', 'str', 'yts', 'ytx', 'stx', 'xty'],
}

ALL_METRIC_NAMES = list(DYNAMICS_GROUPS.keys()) + list(IIT_METRICS.keys())


def config_hash():
    """Short hash of analysis parameters for cache invalidation."""
    bands_str = ("_".join(f"{k}{lo}-{hi}" for k, (lo, hi) in sorted(BANDS.items()))
                 if BANDS else "broadband")
    tau_str = "_".join(f"{t}" for t in TAU_SEC)
    params = (f"{WINDOW_SEC}_{N_SURROGATES}_{DURATION_HOURS}_{bands_str}_{tau_str}"
               f"_stage{SAME_STAGE_FILTER}_dense_zscore{ZSCORE_WINDOWS}")
    return hashlib.md5(params.encode()).hexdigest()[:8]


def save_params(chash, fs):
    """Write analysis parameters to JSON."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    params_file = RESULTS_DIR / f"params_{chash}.json"
    if params_file.exists():
        return
    params = {
        "WINDOW_SEC": WINDOW_SEC,
        "TAU_SEC": TAU_SEC,
        "N_SURROGATES": N_SURROGATES,
        "DURATION_HOURS": DURATION_HOURS,
        "BANDS": BANDS,
        "SAME_STAGE_FILTER": SAME_STAGE_FILTER,
        "AUTOCORR_BOUNDARY_SEC": AUTOCORR_BOUNDARY_SEC,
        "ZSCORE_WINDOWS": ZSCORE_WINDOWS,
        "FS": fs,
        "ATOM_NAMES": ATOM_NAMES,
        "DYNAMICS_GROUPS": DYNAMICS_GROUPS,
        "IIT_METRICS": {k: v for k, v in IIT_METRICS.items()},
    }
    with open(params_file, 'w') as f:
        json.dump(params, f, indent=2)
    print(f"  Saved params → {params_file}")


# =============================================================================
# DATA LOADING  (adapted from eeg_sleep_compute.py)
# =============================================================================

def download_subject(subject="sub-1"):
    """Download one subject from OpenNeuro ds005555 via AWS CLI."""
    subject_dir = DATA_DIR / subject
    if subject_dir.exists() and any(subject_dir.rglob("*.edf")):
        print(f"  Data already present: {subject_dir}")
        return subject_dir
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"  Downloading {subject} from OpenNeuro ds005555 ...")
    cmd = (f'aws s3 sync --no-sign-request '
           f's3://openneuro.org/ds005555/{subject} "{subject_dir}"')
    subprocess.run(cmd, check=True, shell=True)
    print(f"  Downloaded to {subject_dir}")
    return subject_dir


def preprocess_eeg(signal, fs, l_freq=0.5, h_freq=60.0):
    """Bandpass filter (0.5-60 Hz) and remove 50/60 Hz line noise."""
    nyq = fs / 2.0
    if h_freq >= nyq:
        h_freq = nyq - 1.0
    b, a = butter(4, [l_freq / nyq, h_freq / nyq], btype='band')
    signal = filtfilt(b, a, signal.astype(np.float64))
    for f0 in [50.0, 60.0]:
        if f0 < nyq:
            b_n, a_n = iirnotch(f0, Q=30, fs=fs)
            signal = filtfilt(b_n, a_n, signal)
    return signal


def bandpass_filter(signal, fs, lo, hi):
    """Zero-phase bandpass filter for a single frequency band."""
    nyq = fs / 2.0
    hi = min(hi, nyq - 1.0)
    b, a = butter(4, [lo / nyq, hi / nyq], btype='band')
    return filtfilt(b, a, signal.astype(np.float64))


def find_channel(raw, preferred="PSG_C3"):
    """Find best matching channel name in the EDF."""
    ch_names = raw.ch_names
    if preferred in ch_names:
        return preferred
    short = preferred.replace("PSG_", "")
    for ch in ch_names:
        if preferred in ch or short in ch:
            return ch
    for pattern in ["C3", "C4", "F3", "F4", "O1"]:
        for ch in ch_names:
            if pattern in ch:
                return ch
    return ch_names[0]


def load_eeg_and_stages(subject_dir, channel="PSG_C3", duration_hours=2):
    """Load PSG EEG channel and sleep-stage annotations."""
    edf_files = list(subject_dir.rglob("*psg_eeg.edf"))
    if not edf_files:
        raise FileNotFoundError(f"No PSG EDF in {subject_dir}")

    edf_file = edf_files[0]
    print(f"  EDF file : {edf_file.name}")

    raw = mne.io.read_raw_edf(edf_file, preload=False, verbose=False)
    fs = raw.info['sfreq']
    print(f"  Fs       : {fs} Hz")
    print(f"  Channels : {raw.ch_names}")

    ch_name = find_channel(raw, channel)
    print(f"  Using    : {ch_name}")

    tmax = min(duration_hours * 3600, raw.times[-1])
    raw.crop(tmax=tmax)
    raw.pick([ch_name])
    raw.load_data(verbose=False)
    signal = raw.get_data()[0]
    print(f"  Samples  : {len(signal)}  ({len(signal)/fs/3600:.2f} h)")

    # Sleep stages
    events_files = list(subject_dir.rglob("*psg_events.tsv"))
    stages = []
    if events_files:
        events_file = events_files[0]
        print(f"  Events   : {events_file.name}")
        ev = pd.read_csv(events_file, sep='\t')
        stage_col = None
        for col in ['stage_hum', 'stage_ai', 'value', 'trial_type']:
            if col in ev.columns:
                stage_col = col
                break
        if stage_col and 'onset' in ev.columns:
            for _, row in ev.iterrows():
                try:
                    stage_val = int(float(row[stage_col]))
                except (ValueError, TypeError):
                    continue
                if stage_val not in (0, 1, 2, 3, 4):
                    continue
                dur = row.get('duration', 30)
                stages.append({
                    'onset': float(row['onset']),
                    'duration': float(dur) if pd.notna(dur) else 30.0,
                    'stage': stage_val,
                })
    if stages:
        print(f"  Stages   : {len(stages)} annotations loaded")
    else:
        print("  Stages   : none found")

    return signal, fs, stages, ch_name


def get_stage_per_window(stages, n_windows, window_sec):
    """Return the dominant sleep stage label for each window."""
    stage_names = {0: 'Wake', 1: 'N1', 2: 'N2', 3: 'N3', 4: 'REM'}
    labels = []
    for w in range(n_windows):
        t_mid = (w + 0.5) * window_sec
        label = '?'
        for s in stages:
            if s['onset'] <= t_mid < s['onset'] + s['duration']:
                label = stage_names.get(s['stage'], '?')
                break
        labels.append(label)
    return labels


def detect_bad_windows(signal, fs, window_sec, flat_threshold=1e-10):
    """Detect flat-line or NaN windows. Returns boolean mask (True = good)."""
    W = int(window_sec * fs)
    n_windows = len(signal) // W
    good = np.ones(n_windows, dtype=bool)
    for i in range(n_windows):
        seg = signal[i * W : (i + 1) * W]
        if np.std(seg) < flat_threshold or np.any(np.isnan(seg)):
            good[i] = False
    n_bad = np.sum(~good)
    if n_bad > 0:
        print(f"  Detected {n_bad} bad windows")
    return good


# =============================================================================
# TAKENS PHIID  (from temporal_integration_index_eeg.py)
# =============================================================================

def takens_phiid_direct(signal, tau_embed, kind="gaussian", redundancy="MMI"):
    """
    Compute PhiID on Takens embedding with a single lag parameter.

    Creates perfectly regular temporal sampling: t, t+τ, t+2τ, t+3τ.
    Bypasses calc_PhiID to avoid the two-lag problem.

    Parameters
    ----------
    signal : 1D array
        Signal segment (must have length >= 3*tau_embed + 10).
    tau_embed : int
        Embedding delay in samples.

    Returns
    -------
    dict or None
        16 PhiID atoms as scalar mean values, or None on failure.
    """
    N = len(signal) - 3 * tau_embed
    if N < 10:
        return None

    X = np.zeros((4, N))
    X[0] = signal[0:N]
    X[1] = signal[tau_embed:N + tau_embed]
    X[2] = signal[2 * tau_embed:N + 2 * tau_embed]
    X[3] = signal[3 * tau_embed:N + 3 * tau_embed]

    if kind == "gaussian":
        stds = np.std(X, axis=1, ddof=1, keepdims=True)
        stds = np.maximum(stds, 1e-10)
        X = X / stds

    try:
        h_res = _get_entropy_four_vec(X, kind=kind)
        I_res = _get_coinfo_four_vec(h_res)
        R_res = _get_redundancy_four_vec(redundancy, I_res)
        calc_res = {"h_res": h_res, "I_res": I_res, "R_res": R_res}
        rtr = _get_double_redundancy_four_vec(redundancy, calc_res)
        calc_res["rtr"] = rtr
        atoms_res = _get_atoms_four_vec(calc_res)
        atoms_scalar = {}
        for name in ATOM_NAMES:
            val = np.nanmean(atoms_res.get(name, 0.0))
            atoms_scalar[name] = val if np.isfinite(val) else 0.0
        return atoms_scalar
    except Exception:
        return None


# =============================================================================
# WINDOWED COMPUTATION
# =============================================================================

def _check_same_stage(w, tau_sec, window_sec, stage_labels):
    """
    Check whether the Takens embedding (t, t+τ, t+2τ, t+3τ) starting at
    window `w` stays within the same sleep stage.

    The embedding spans from the start of window w to offset 3*τ into the data.
    Every 30-s epoch (window) covered by that span must share the same stage.
    """
    n_labels = len(stage_labels)
    if w >= n_labels:
        return False
    stage_w = stage_labels[w]
    if stage_w == '?':
        return False

    # Last sample offset (in seconds) relative to window w start
    last_offset_sec = 3 * tau_sec
    # How many additional windows does this span beyond window w?
    # Use floor (int) not ceil: if the embedding fits within window w
    # (last_offset < window_sec), extra_windows = 0.
    extra_windows = int(last_offset_sec / window_sec)

    for dw in range(1, extra_windows + 1):
        idx = w + dw
        if idx >= n_labels:
            return False
        if stage_labels[idx] != stage_w:
            return False
    return True


def compute_atoms_for_tau(signal, fs, tau_sec, window_sec, good_windows,
                          stage_labels=None):
    """
    Compute PhiID atoms at one τ value across all valid non-overlapping windows.

    If stage_labels is provided and SAME_STAGE_FILTER is True, only windows
    whose full Takens span stays within the same sleep stage are kept.

    Returns dict of atom time series, plus the list of valid window indices.
    """
    tau_samples = max(1, int(tau_sec * fs))
    W = int(window_sec * fs)
    n_total_windows = len(signal) // W
    min_segment = W + 3 * tau_samples

    atom_series = {name: [] for name in ATOM_NAMES}
    valid_windows = []
    n_stage_skipped = 0

    for w in range(n_total_windows):
        if not good_windows[w]:
            continue
        start = w * W
        end = start + min_segment
        if end > len(signal):
            break

        # Same-stage filter
        if SAME_STAGE_FILTER and stage_labels is not None:
            if not _check_same_stage(w, tau_sec, window_sec, stage_labels):
                n_stage_skipped += 1
                continue

        segment = signal[start:end]

        # Z-score segment to remove amplitude/power confound
        if ZSCORE_WINDOWS:
            seg_std = np.std(segment)
            if seg_std > 0:
                segment = (segment - np.mean(segment)) / seg_std
            else:
                continue  # flat segment, skip

        atoms = takens_phiid_direct(segment, tau_samples)
        if atoms is None:
            continue

        valid_windows.append(w)
        for name in ATOM_NAMES:
            atom_series[name].append(atoms[name])

    for name in ATOM_NAMES:
        atom_series[name] = np.array(atom_series[name])

    if n_stage_skipped > 0 and SAME_STAGE_FILTER:
        pass  # logged at caller level

    return atom_series, valid_windows


def aggregate_metrics(atom_series, metric_groups):
    """Sum atoms into higher-level metrics."""
    if len(atom_series['rtr']) == 0:
        return {m: np.array([]) for m in metric_groups}
    n = len(atom_series['rtr'])
    metrics = {}
    for metric_name, atom_list in metric_groups.items():
        vals = np.zeros(n)
        for a in atom_list:
            vals += atom_series[a]
        if metric_name == 'Integrated_information':
            vals -= atom_series['rtr']
        metrics[metric_name] = vals
    return metrics


# =============================================================================
# TII COMPUTATION
# =============================================================================

def compute_tii(metrics_by_tau, tau_sec_list, common_windows):
    """
    Compute Temporal Integration Index across τ values.

    Parameters
    ----------
    metrics_by_tau : dict
        {tau_sec: {metric_name: array(n_windows)}}
    tau_sec_list : list
        Sorted list of τ values in seconds.
    common_windows : list
        Window indices common to all τ values.

    Returns
    -------
    results : dict
        Per metric: tii, divergence, raw_by_tau, corr_matrix, mean_cross_tau_corr
    """
    first_tau = tau_sec_list[0]
    metric_names = list(metrics_by_tau[first_tau].keys())
    n_taus = len(tau_sec_list)
    n_w = len(common_windows)

    results = {}
    for metric_name in metric_names:
        raw_matrix = np.zeros((n_taus, n_w))
        for i, tau in enumerate(tau_sec_list):
            raw_matrix[i] = metrics_by_tau[tau][metric_name]

        # Z-normalize within each τ
        z_matrix = np.zeros_like(raw_matrix)
        for i in range(n_taus):
            s = np.std(raw_matrix[i])
            if s > 0:
                z_matrix[i] = (raw_matrix[i] - np.mean(raw_matrix[i])) / s

        divergence = np.std(z_matrix, axis=0)
        tii = 1.0 / (1.0 + divergence)

        corr_matrix = np.corrcoef(raw_matrix)
        off_diag = corr_matrix[np.triu_indices(n_taus, k=1)]
        mean_cross_corr = np.nanmean(off_diag)

        results[metric_name] = {
            'tii': tii,
            'normalized_divergence': divergence,
            'corr_matrix': corr_matrix,
            'mean_cross_tau_corr': mean_cross_corr,
            'raw_by_tau': {tau: raw_matrix[i] for i, tau in enumerate(tau_sec_list)},
        }
    return results


def compute_tii_dense(raw_atoms_by_tau, tau_sec_list, dense_windows,
                      valid_windows_by_tau, min_tau=2):
    """
    Compute TII per-window using whatever τ values are available for each window.

    Unlike compute_tii(), this does NOT require common windows across all τ.
    Windows missing data at certain τ get NaN in those rows, and TII is computed
    from the available subset.

    Returns per-metric: tii, divergence, n_tau_used, raw_matrix (with NaN),
    corr_matrix (pairwise complete).
    """
    n_tau = len(tau_sec_list)
    n_w = len(dense_windows)

    # Index maps: for each tau, map window_id → position in its valid array
    idx_maps = {}
    for tau in tau_sec_list:
        idx_maps[tau] = {w: i for i, w in enumerate(valid_windows_by_tau[tau])}

    # Aggregate metrics per-τ from all its valid windows (not common!)
    # Also include individual atoms alongside the grouped metrics
    metrics_by_tau = {}
    for tau in tau_sec_list:
        aligned_atoms = raw_atoms_by_tau[tau]
        dyn_m = aggregate_metrics(aligned_atoms, DYNAMICS_GROUPS)
        iit_m = aggregate_metrics(aligned_atoms, IIT_METRICS)
        atom_m = {f"atom_{k}": v for k, v in aligned_atoms.items()
                  if k in ATOM_NAMES}
        metrics_by_tau[tau] = {**dyn_m, **iit_m, **atom_m}

    metric_names = list(metrics_by_tau[tau_sec_list[0]].keys())

    results = {}
    for m in metric_names:
        # Build raw matrix (n_tau × n_dense_windows), NaN where missing
        raw_matrix = np.full((n_tau, n_w), np.nan)
        for i, tau in enumerate(tau_sec_list):
            im = idx_maps[tau]
            vals = metrics_by_tau[tau][m]
            for wi, w in enumerate(dense_windows):
                if w in im:
                    raw_matrix[i, wi] = vals[im[w]]

        # Z-normalize each τ row using its valid (non-NaN) values
        z_matrix = np.full_like(raw_matrix, np.nan)
        for i in range(n_tau):
            valid_mask = ~np.isnan(raw_matrix[i])
            if valid_mask.sum() > 1:
                mu = np.mean(raw_matrix[i, valid_mask])
                sigma = np.std(raw_matrix[i, valid_mask])
                if sigma > 0:
                    z_matrix[i, valid_mask] = (raw_matrix[i, valid_mask] - mu) / sigma

        # Per-window divergence (std of z across available τ)
        tii = np.full(n_w, np.nan)
        divergence = np.full(n_w, np.nan)
        n_tau_used = np.zeros(n_w, dtype=int)

        for wi in range(n_w):
            valid_mask = ~np.isnan(z_matrix[:, wi])
            n_valid = valid_mask.sum()
            n_tau_used[wi] = n_valid
            if n_valid >= min_tau:
                divergence[wi] = np.std(z_matrix[valid_mask, wi])
                tii[wi] = 1.0 / (1.0 + divergence[wi])

        # Pairwise-complete correlation matrix
        corr_matrix = np.full((n_tau, n_tau), np.nan)
        for i in range(n_tau):
            corr_matrix[i, i] = 1.0
            for j in range(i + 1, n_tau):
                both = ~np.isnan(raw_matrix[i]) & ~np.isnan(raw_matrix[j])
                if both.sum() > 2:
                    r = np.corrcoef(raw_matrix[i, both], raw_matrix[j, both])[0, 1]
                    corr_matrix[i, j] = r
                    corr_matrix[j, i] = r

        off_diag = corr_matrix[np.triu_indices(n_tau, k=1)]
        mean_cross_corr = np.nanmean(off_diag)

        results[m] = {
            'tii': tii,
            'normalized_divergence': divergence,
            'n_tau_used': n_tau_used,
            'corr_matrix': corr_matrix,
            'mean_cross_tau_corr': mean_cross_corr,
            'raw_matrix': raw_matrix,
        }
    return results, metrics_by_tau


# =============================================================================
# SURROGATE
# =============================================================================

def create_surrogate(signal):
    """Phase-shuffled surrogate preserving power spectrum."""
    fft = np.fft.fft(signal)
    n = len(signal)
    magnitudes = np.abs(fft)
    # Randomize phases for positive frequencies, mirror for negative
    half = (n - 1) // 2  # number of independent phase components
    random_phases = np.random.uniform(-np.pi, np.pi, half)
    new_phases = np.zeros(n)
    new_phases[1:half + 1] = random_phases
    new_phases[n - half:] = -random_phases[::-1]
    # DC (index 0) and Nyquist (index n//2 for even n) keep phase 0
    new_fft = magnitudes * np.exp(1j * new_phases)
    return np.real(np.fft.ifft(new_fft))


def compute_surrogate_stats(signal, fs, tau_sec_list, window_sec, good_windows,
                            common_windows, n_surrogates,
                            autocorr_boundary=None):
    """Compute surrogate divergence distribution for significance testing.

    If autocorr_boundary is set, also computes regime-split stats
    (within-autocorrelation and above-autocorrelation).
    """
    all_surr_divs = {m: [] for m in ALL_METRIC_NAMES}

    # Regime-specific collections
    tau_within = [t for t in tau_sec_list if t < autocorr_boundary] if autocorr_boundary else []
    tau_above = [t for t in tau_sec_list if t >= autocorr_boundary] if autocorr_boundary else []
    within_surr_divs = {m: [] for m in ALL_METRIC_NAMES}
    above_surr_divs = {m: [] for m in ALL_METRIC_NAMES}

    surr_bar = tqdm(range(n_surrogates), desc="      Surrogates",
                    unit="surr", leave=True, ncols=90)
    for s_idx in surr_bar:
        surr_signal = create_surrogate(signal)

        # Compute metrics at each τ for surrogate
        surr_by_tau = {}
        for tau in tau_sec_list:
            atoms, valid_w = compute_atoms_for_tau(surr_signal, fs, tau,
                                                   window_sec, good_windows)
            # Align to common windows
            w_set = set(common_windows)
            keep = [i for i, w in enumerate(valid_w) if w in w_set]
            aligned_atoms = {name: atoms[name][keep] if len(keep) else np.array([])
                             for name in ATOM_NAMES}
            dyn_m = aggregate_metrics(aligned_atoms, DYNAMICS_GROUPS)
            iit_m = aggregate_metrics(aligned_atoms, IIT_METRICS)
            surr_by_tau[tau] = {**dyn_m, **iit_m}

        if len(common_windows) > 0:
            surr_results = compute_tii(surr_by_tau, tau_sec_list, common_windows)
            for m in ALL_METRIC_NAMES:
                if m in surr_results:
                    all_surr_divs[m].append(surr_results[m]['normalized_divergence'])

            # Regime-specific surrogate divergence (cheap — reuses surr_by_tau)
            if len(tau_within) >= 2:
                within_metrics = {t: surr_by_tau[t] for t in tau_within}
                within_results = compute_tii(within_metrics, tau_within, common_windows)
                for m in ALL_METRIC_NAMES:
                    if m in within_results:
                        within_surr_divs[m].append(within_results[m]['normalized_divergence'])

            if len(tau_above) >= 2:
                above_metrics = {t: surr_by_tau[t] for t in tau_above}
                above_results = compute_tii(above_metrics, tau_above, common_windows)
                for m in ALL_METRIC_NAMES:
                    if m in above_results:
                        above_surr_divs[m].append(above_results[m]['normalized_divergence'])

        surr_bar.set_postfix_str(f"{s_idx+1}/{n_surrogates} done")

    def _summarize(div_dict, n_windows):
        mean, std = {}, {}
        for m in ALL_METRIC_NAMES:
            if div_dict[m]:
                arr = np.array(div_dict[m])
                mean[m] = np.mean(arr, axis=0)
                std[m] = np.std(arr, axis=0)
                std[m] = np.maximum(std[m], 0.001)
            else:
                mean[m] = np.zeros(n_windows)
                std[m] = np.ones(n_windows)
        return mean, std

    n_w = len(common_windows)
    surr_mean, surr_std = _summarize(all_surr_divs, n_w)
    within_mean, within_std = _summarize(within_surr_divs, n_w)
    above_mean, above_std = _summarize(above_surr_divs, n_w)

    return {
        'full': (surr_mean, surr_std),
        'within': (within_mean, within_std),
        'above': (above_mean, above_std),
    }


# =============================================================================
# CHANNEL PIPELINE
# =============================================================================

def run_pipeline(signal, fs, good_windows, stage_labels, out_dir, chash, label):
    """Core compute pipeline — broadband or single-band."""

    tau_sec_list = sorted(TAU_SEC)
    W = int(WINDOW_SEC * fs)
    n_total = len(signal) // W

    # --- 1.  PhiID atoms at each τ ---
    print(f"\n    [{label}] Computing PhiID atoms at {len(tau_sec_list)} τ values ...")
    raw_atoms_by_tau = {}
    valid_windows_by_tau = {}
    t0 = time.time()

    tau_bar = tqdm(tau_sec_list, desc=f"    [{label}] τ values",
                   unit="τ", leave=True, ncols=90)
    for tau in tau_bar:
        tau_samples = max(1, int(tau * fs))
        tau_bar.set_postfix_str(f"τ={tau:.3f}s ({tau_samples} samp)")
        atoms, valid_w = compute_atoms_for_tau(signal, fs, tau, WINDOW_SEC,
                                                good_windows,
                                                stage_labels=stage_labels)
        raw_atoms_by_tau[tau] = atoms
        valid_windows_by_tau[tau] = valid_w
        n_tot = good_windows.sum()
        n_kept = len(valid_w)
        stage_info = f" (stage-filtered: {n_tot - n_kept} dropped)" if SAME_STAGE_FILTER else ""
        tqdm.write(f"      τ={tau:8.3f}s ({tau_samples:>7} samp) — "
                   f"{n_kept} windows{stage_info}  [{time.time()-t0:.1f}s]")

    # --- 2.  Dense window set (union of all per-τ valid windows) ---
    #   Instead of requiring common windows across ALL τ, we use every
    #   window that has at least MIN_TAU_PER_WINDOW τ values available.
    #   This yields a dense timeseries — short τ work for nearly all windows,
    #   long τ only for windows deep in same-stage runs.
    MIN_TAU_PER_WINDOW = 2

    # Build per-window τ availability
    valid_sets = {tau: set(vw) for tau, vw in valid_windows_by_tau.items()}
    all_valid = sorted(set().union(*valid_sets.values()))
    win_n_tau = {w: sum(1 for tau in tau_sec_list if w in valid_sets[tau])
                 for w in all_valid}
    dense_windows = [w for w in all_valid if win_n_tau[w] >= MIN_TAU_PER_WINDOW]

    if len(dense_windows) < 5:
        print(f"    WARNING: Fewer than 5 valid windows — skipping")
        return

    # Adaptive τ trimming: drop τ values that have < 20 valid dense windows
    MIN_WINDOWS_PER_TAU = 20
    tau_sec_list = [tau for tau in tau_sec_list
                    if sum(1 for w in dense_windows if w in valid_sets[tau])
                    >= MIN_WINDOWS_PER_TAU]
    if len(tau_sec_list) < 2:
        print(f"    WARNING: Fewer than 2 usable τ values — skipping")
        return

    # Also keep a "strict common" set for surrogates (need same windows for all τ)
    def _find_usable_tau(tau_list, vw_by_tau, min_win):
        usable = []
        cset = None
        for tau in tau_list:
            ws = set(vw_by_tau[tau])
            new_cset = ws if cset is None else cset & ws
            if len(new_cset) >= min_win:
                usable.append(tau)
                cset = new_cset
            else:
                break
        common = sorted(cset) if cset else []
        return usable, common

    strict_tau, strict_common = _find_usable_tau(
        tau_sec_list, valid_windows_by_tau, 20)

    print(f"    Usable τ range: {tau_sec_list[0]:.3f}s – {tau_sec_list[-1]:.0f}s "
          f"({len(tau_sec_list)} values)")
    print(f"    Dense windows: {len(dense_windows)}  "
          f"(strict common: {len(strict_common)})")

    # Per-window τ count distribution
    counts = [win_n_tau[w] for w in dense_windows]
    print(f"    τ/window: min={min(counts)}, median={int(np.median(counts))}, "
          f"max={max(counts)}")

    # --- 3.  Compute dense TII ---
    elapsed = time.time() - t0
    print(f"    [{label}] Atoms done in {elapsed:.1f}s. Computing dense TII ...")
    tii_results, metrics_by_tau = compute_tii_dense(
        raw_atoms_by_tau, tau_sec_list, dense_windows, valid_windows_by_tau)

    # --- 3a. Regime-split TII (also dense) ---
    tau_within = [t for t in tau_sec_list if t < AUTOCORR_BOUNDARY_SEC]
    tau_above = [t for t in tau_sec_list if t >= AUTOCORR_BOUNDARY_SEC]

    # Within-autocorrelation: nearly all dense_windows have short τ
    tii_within = None
    tii_above = None
    above_dense_windows = dense_windows  # fallback

    if len(tau_within) >= 2:
        within_results, _ = compute_tii_dense(
            raw_atoms_by_tau, tau_within, dense_windows, valid_windows_by_tau)
        tii_within = within_results

    if len(tau_above) >= 2:
        # Above regime: only windows with at least 2 above-autocorr τ
        above_valid = {tau: valid_sets[tau] for tau in tau_above}
        above_dense_windows = sorted(
            w for w in dense_windows
            if sum(1 for tau in tau_above if w in above_valid.get(tau, set())) >= 2
        )
        if len(above_dense_windows) >= MIN_WINDOWS_PER_TAU:
            above_results, above_metrics = compute_tii_dense(
                raw_atoms_by_tau, tau_above, above_dense_windows,
                valid_windows_by_tau)
            tii_above = above_results
        else:
            above_dense_windows = []

    print(f"    [{label}] Regime split:")
    print(f"      Within autocorr (< {AUTOCORR_BOUNDARY_SEC}s): "
          f"{len(tau_within)} τ, {len(dense_windows)} windows")
    if tii_above is not None:
        print(f"      Above autocorr (≥ {AUTOCORR_BOUNDARY_SEC}s):  "
              f"{len(tau_above)} τ, {len(above_dense_windows)} windows")
    else:
        print(f"      Above autocorr (≥ {AUTOCORR_BOUNDARY_SEC}s):  "
              f"not enough data")

    # --- 4.  Surrogates (use strict common windows for clean comparison) ---
    surr_mean, surr_std = {}, {}
    within_surr_mean, within_surr_std = {}, {}
    above_surr_mean, above_surr_std = {}, {}

    if len(strict_common) >= 20 and len(strict_tau) >= 2:
        surr_csv = out_dir / f"surrogate_stats_{chash}.npz"
        if surr_csv.exists():
            print(f"    [{label}] Surrogates — cached")
            surr_data = np.load(surr_csv, allow_pickle=True)
            surr_mean = {m: surr_data[f'{m}_mean'] for m in ALL_METRIC_NAMES
                         if f'{m}_mean' in surr_data}
            surr_std = {m: surr_data[f'{m}_std'] for m in ALL_METRIC_NAMES
                        if f'{m}_std' in surr_data}
            within_surr_mean = {m: surr_data[f'{m}_within_mean'] for m in ALL_METRIC_NAMES
                                if f'{m}_within_mean' in surr_data}
            within_surr_std = {m: surr_data[f'{m}_within_std'] for m in ALL_METRIC_NAMES
                               if f'{m}_within_std' in surr_data}
        else:
            print(f"    [{label}] Computing {N_SURROGATES} surrogates "
                  f"(strict common: {len(strict_common)} windows, "
                  f"{len(strict_tau)} τ) ...")
            surr_all = compute_surrogate_stats(
                signal, fs, strict_tau, WINDOW_SEC, good_windows,
                strict_common, N_SURROGATES,
                autocorr_boundary=AUTOCORR_BOUNDARY_SEC)
            surr_mean, surr_std = surr_all['full']
            within_surr_mean, within_surr_std = surr_all['within']
            save_dict = {}
            for m in ALL_METRIC_NAMES:
                save_dict[f'{m}_mean'] = surr_mean.get(m, np.zeros(len(strict_common)))
                save_dict[f'{m}_std'] = surr_std.get(m, np.ones(len(strict_common)))
                save_dict[f'{m}_within_mean'] = within_surr_mean.get(m, np.zeros(len(strict_common)))
                save_dict[f'{m}_within_std'] = within_surr_std.get(m, np.ones(len(strict_common)))
            np.savez(surr_csv, **save_dict)
    else:
        print(f"    [{label}] Surrogates — skipped (< 20 strict common windows)")

    # --- 5.  Z-scores (map strict-common surrogate stats to dense windows) ---
    def _apply_zscores_dense(tii_res, s_mean, s_std, window_list, strict_wins):
        """Apply z-scores; only windows in strict_wins get scored."""
        strict_set = set(strict_wins)
        strict_idx = {w: i for i, w in enumerate(strict_wins)}
        for m in ALL_METRIC_NAMES:
            if tii_res and m in tii_res and m in s_mean:
                n = len(window_list)
                z = np.full(n, np.nan)
                sig_i = np.full(n, False)
                sig_f = np.full(n, False)
                for wi, w in enumerate(window_list):
                    if w in strict_set:
                        si = strict_idx[w]
                        real_div = tii_res[m]['normalized_divergence'][wi]
                        if not np.isnan(real_div) and si < len(s_mean[m]):
                            z[wi] = (real_div - s_mean[m][si]) / s_std[m][si]
                            sig_i[wi] = z[wi] < -2
                            sig_f[wi] = z[wi] > 2
                tii_res[m]['div_zscore'] = z
                tii_res[m]['significant_integration'] = sig_i
                tii_res[m]['significant_fragmentation'] = sig_f

    _apply_zscores_dense(tii_results, surr_mean, surr_std,
                         dense_windows, strict_common)
    _apply_zscores_dense(tii_within, within_surr_mean, within_surr_std,
                         dense_windows, strict_common)

    # --- 6.  Save tii_per_window CSV (full + within regime) ---
    stages_dense = [stage_labels[w] if w < len(stage_labels) else '?'
                    for w in dense_windows]
    time_min = np.array(dense_windows) * WINDOW_SEC / 60.0

    rows = {'window': dense_windows, 'time_min': time_min, 'stage': stages_dense}
    all_result_keys = list(ALL_METRIC_NAMES) + [k for k in tii_results if k.startswith('atom_')]
    for m in all_result_keys:
        if m not in tii_results:
            continue
        rows[f'{m}_tii'] = tii_results[m]['tii']
        rows[f'{m}_divergence'] = tii_results[m]['normalized_divergence']
        rows[f'{m}_n_tau'] = tii_results[m]['n_tau_used']
        rows[f'{m}_div_zscore'] = tii_results[m].get('div_zscore',
                                                      np.full(len(dense_windows), np.nan))
        if tii_within and m in tii_within:
            rows[f'{m}_tii_within'] = tii_within[m]['tii']
            rows[f'{m}_div_within'] = tii_within[m]['normalized_divergence']
            rows[f'{m}_div_zscore_within'] = tii_within[m].get('div_zscore',
                                                                np.full(len(dense_windows), np.nan))

    tii_csv = out_dir / f"tii_per_window_{chash}.csv"
    pd.DataFrame(rows).to_csv(tii_csv, index=False)
    print(f"    Saved {tii_csv.name}  ({len(dense_windows)} windows)")

    # --- 6b. Save above-regime CSV (different window set) ---
    if tii_above is not None and len(above_dense_windows) > 0:
        above_stages = [stage_labels[w] if w < len(stage_labels) else '?'
                        for w in above_dense_windows]
        above_time = np.array(above_dense_windows) * WINDOW_SEC / 60.0
        above_rows = {
            'window': above_dense_windows,
            'time_min': above_time,
            'stage': above_stages,
        }
        for m in ALL_METRIC_NAMES:
            if m not in tii_above:
                continue
            above_rows[f'{m}_tii_above'] = tii_above[m]['tii']
            above_rows[f'{m}_div_above'] = tii_above[m]['normalized_divergence']
            above_rows[f'{m}_n_tau_above'] = tii_above[m]['n_tau_used']
        above_csv = out_dir / f"tii_per_window_above_{chash}.csv"
        pd.DataFrame(above_rows).to_csv(above_csv, index=False)
        print(f"    Saved {above_csv.name} ({len(above_dense_windows)} windows)")

    # --- 7.  Save metrics_by_tau NPZ ---
    npz_dict = {
        'tau_sec': np.array(tau_sec_list),
        'tau_within': np.array(tau_within),
        'tau_above': np.array(tau_above) if tau_above else np.array([]),
        'autocorr_boundary_sec': np.float64(AUTOCORR_BOUNDARY_SEC),
        'windows': np.array(dense_windows),
        'above_windows': np.array(above_dense_windows) if above_dense_windows else np.array([]),
        'time_min': time_min,
        'stages': np.array(stages_dense, dtype=object),
    }
    # Raw metric matrices (n_tau × n_dense_windows), NaN where missing
    all_result_keys = list(ALL_METRIC_NAMES) + sorted(k for k in tii_results if k.startswith('atom_'))
    for m in all_result_keys:
        if m in tii_results:
            npz_dict[m] = tii_results[m]['raw_matrix']
    # Correlation matrices
    for m in all_result_keys:
        if m in tii_results:
            npz_dict[f'{m}_corr'] = tii_results[m]['corr_matrix']
        if tii_within and m in tii_within:
            npz_dict[f'{m}_corr_within'] = tii_within[m]['corr_matrix']
        if tii_above and m in tii_above:
            npz_dict[f'{m}_corr_above'] = tii_above[m]['corr_matrix']

    npz_file = out_dir / f"metrics_by_tau_{chash}.npz"
    np.savez(npz_file, **npz_dict)
    print(f"    Saved {npz_file.name}")

    # --- 8.  Print summary ---
    print(f"\n    {'Metric':<28s} {'TII(all)':>10s} {'TII(w/in)':>10s} "
          f"{'TII(abov)':>10s} {'%Integ':>8s} {'%Frag':>8s}")
    print(f"    {'─' * 80}")
    for m in ALL_METRIC_NAMES:
        if m not in tii_results:
            continue
        r = tii_results[m]
        valid = ~np.isnan(r['tii'])
        pct_i = 100 * np.nanmean(r.get('significant_integration', np.zeros(len(dense_windows))))
        pct_f = 100 * np.nanmean(r.get('significant_fragmentation', np.zeros(len(dense_windows))))
        tii_w = np.nanmean(tii_within[m]['tii']) if tii_within and m in tii_within else float('nan')
        tii_a = np.nanmean(tii_above[m]['tii']) if tii_above and m in tii_above else float('nan')
        print(f"    {m:<28s} {np.nanmean(r['tii']):10.4f} {tii_w:10.4f} "
              f"{tii_a:10.4f} {pct_i:7.1f}% {pct_f:7.1f}%")

    total_elapsed = time.time() - t0
    print(f"\n    ⏱  [{label}] Pipeline completed in {total_elapsed:.1f}s")


def run_channel(subject_dir, channel, chash, subject_id="sub-1"):
    """Full pipeline for one electrode."""
    ch_short = channel.replace("PSG_", "")
    ch_dir = RESULTS_DIR / subject_id / ch_short
    ch_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 70}")
    print(f"  CHANNEL: {channel}")
    print(f"  Output : {ch_dir}")
    print(f"{'=' * 70}")

    # Load
    print(f"\n  Loading EEG ...")
    signal, fs, stages, ch_name = load_eeg_and_stages(
        subject_dir, channel=channel, duration_hours=DURATION_HOURS)

    # Preprocess
    print(f"  Preprocessing (bandpass 0.5-60 Hz, notch 50/60 Hz) ...")
    signal = preprocess_eeg(signal, fs)

    W = int(WINDOW_SEC * fs)
    n_windows = len(signal) // W
    good_windows = detect_bad_windows(signal, fs, WINDOW_SEC)
    stage_labels = get_stage_per_window(stages, n_windows, WINDOW_SEC)

    # Save stage labels
    stage_csv = ch_dir / f"stage_labels_{chash}.csv"
    if not stage_csv.exists():
        pd.DataFrame({
            'window': range(n_windows),
            'time_min': [w * WINDOW_SEC / 60.0 for w in range(n_windows)],
            'stage': stage_labels,
        }).to_csv(stage_csv, index=False)

    print(f"  {n_windows} windows, {good_windows.sum()} good")
    print(f"  τ range: {min(TAU_SEC):.3f}s – {max(TAU_SEC):.0f}s  "
          f"({len(TAU_SEC)} values)")
    print(f"  Max segment needed: {WINDOW_SEC + 3*max(TAU_SEC):.0f}s "
          f"= {(WINDOW_SEC + 3*max(TAU_SEC))/60:.1f} min")

    save_params(chash, fs)

    if BANDS is None:
        out_dir = ch_dir / "broadband"
        out_dir.mkdir(parents=True, exist_ok=True)
        tii_csv = out_dir / f"tii_per_window_{chash}.csv"
        if tii_csv.exists():
            print(f"    [broadband] Already cached — skipping")
        else:
            run_pipeline(signal, fs, good_windows, stage_labels, out_dir,
                         chash, label="broadband")
    else:
        print(f"  Running {len(BANDS)} bands: {list(BANDS.keys())}")
        for band_name, (lo, hi) in BANDS.items():
            band_dir = ch_dir / band_name
            band_dir.mkdir(parents=True, exist_ok=True)
            tii_csv = band_dir / f"tii_per_window_{chash}.csv"
            if tii_csv.exists():
                print(f"\n    [{band_name}] Already cached — skipping")
                continue
            print(f"\n  --- Band: {band_name} ({lo}–{hi} Hz) ---")
            sig_band = bandpass_filter(signal, fs, lo, hi)
            run_pipeline(sig_band, fs, good_windows, stage_labels, band_dir,
                         chash, label=band_name)

    print(f"\n  ✓ {channel} complete\n")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Compute TII (PhiID-based) across EEG electrodes for sleep data")
    parser.add_argument('--channels', nargs='+', default=ALL_EEG_CHANNELS,
                        help=f"Channels to process (default: all 6)")
    parser.add_argument('--subjects', nargs='+', default=SUBJECTS,
                        help=f"Subjects to process (default: {SUBJECTS})")
    args = parser.parse_args()

    channels = args.channels
    subjects = args.subjects
    chash = config_hash()

    print("=" * 70)
    print("TII EEG SLEEP — TEMPORAL INTEGRATION INDEX (Takens PhiID)")
    print(f"Started  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Subjects : {subjects}")
    print(f"Channels : {channels}")
    print(f"Config   : W={WINDOW_SEC}s, τ={min(TAU_SEC):.3f}–{max(TAU_SEC):.0f}s, "
          f"surrogates={N_SURROGATES}, hash={chash}")
    if BANDS:
        print(f"Bands    : {', '.join(f'{k} ({lo}-{hi} Hz)' for k,(lo,hi) in BANDS.items())}")
    else:
        print(f"Bands    : broadband")
    print(f"Stage flt: {SAME_STAGE_FILTER}  "
          f"(autocorr boundary: {AUTOCORR_BOUNDARY_SEC}s)")
    print(f"Z-score  : {ZSCORE_WINDOWS}  (per-window amplitude normalization)")
    print("=" * 70)

    pipeline_t0 = time.time()
    total_jobs = len(subjects) * len(channels)
    job_idx = 0

    for si, subject in enumerate(subjects):
        print(f"\n{'*' * 70}")
        print(f"  SUBJECT {si + 1}/{len(subjects)}: {subject}")
        print(f"{'*' * 70}")

        # Download data
        print(f"\n  Downloading / checking data ...")
        try:
            subject_dir = download_subject(subject)
        except Exception as e:
            print(f"  ERROR downloading {subject}: {e} — skipping")
            job_idx += len(channels)
            continue

        # Process each channel
        for i, ch in enumerate(channels):
            job_idx += 1
            print(f"\n{'#' * 70}")
            print(f"  [{subject}] ELECTRODE {i + 1}/{len(channels)}: {ch}  "
                  f"(job {job_idx}/{total_jobs})")
            print(f"{'#' * 70}")
            ch_t0 = time.time()
            try:
                run_channel(subject_dir, ch, chash, subject_id=subject)
            except Exception as e:
                print(f"  ERROR on {subject}/{ch}: {e} — skipping")
                continue
            ch_elapsed = time.time() - ch_t0
            total_elapsed = time.time() - pipeline_t0
            remaining = (total_elapsed / job_idx) * (total_jobs - job_idx)
            print(f"  ⏱  Channel took {ch_elapsed:.0f}s | "
                  f"Total {total_elapsed:.0f}s | "
                  f"Est. remaining: {remaining:.0f}s")

    print(f"\n{'=' * 70}")
    total_min = (time.time() - pipeline_t0) / 60
    print(f"ALL DONE — {len(subjects)} subjects × {len(channels)} electrodes "
          f"in {total_min:.1f} min")
    print(f"Results in {RESULTS_DIR}/")
    for subject in subjects:
        for ch in channels:
            ch_short = ch.replace("PSG_", "")
            ch_dir = RESULTS_DIR / subject / ch_short
            if ch_dir.exists():
                n_files = sum(1 for _ in ch_dir.rglob("*") if _.is_file())
                print(f"  {subject}/{ch_short}/  ({n_files} files)")
    print(f"Finished : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
