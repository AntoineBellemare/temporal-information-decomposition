#!/usr/bin/env python3
"""
TII EEG Sleep Plot — Visualise Temporal Integration Index for PSG EEG
======================================================================

Loads pre-computed TII results from TII_eeg_sleep_compute.py and generates
comprehensive visualisations including:

1.  12-panel per-metric detail (TII, divergence, Granger, phase, etc.)
2.  Hypnogram + TII overlay
3.  TII by sleep stage (box / violin plots)
4.  TII temporal spectrum by stage
5.  Stage transition dynamics
6.  Per-stage metric fingerprint (radar chart)
7.  IIT metrics dashboard
8.  Cross-channel comparison
9.  Band comparison (if band-filtered data available)
10. Mean value vs divergence scatter

Usage:
    python TII_eeg_sleep_plot.py                         # all channels, latest config
    python TII_eeg_sleep_plot.py --channels F3 C3        # specific channels
    python TII_eeg_sleep_plot.py --force                 # regenerate existing plots
"""

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import argparse
import json
import sys
import warnings

warnings.filterwarnings('ignore')

from scipy.signal import hilbert
from scipy.linalg import lstsq
from scipy.stats import kruskal, mannwhitneyu
from sklearn.cluster import KMeans

# =============================================================================
# CONFIGURATION
# =============================================================================

PROJECT_DIR = Path(__file__).parent.parent.parent
RESULTS_DIR = PROJECT_DIR / "results" / "phiid" / "tii_eeg_sleep"

STAGE_ORDER = ['Wake', 'N1', 'N2', 'N3', 'REM']
STAGE_COLORS = {
    'Wake': '#FFD700', 'N1': '#87CEEB', 'N2': '#4169E1',
    'N3': '#191970', 'REM': '#DC143C', '?': '#D3D3D3',
}

DYNAMICS_GROUPS = {
    'Storage':            ['rtr', 'xtx', 'yty', 'sts'],
    'Copy':               ['xtx', 'yty'],
    'Transfer':           ['xty', 'ytx'],
    'Erasure':            ['rtx', 'rty'],
    'Upward_causation':   ['xts', 'yts', 'rts'],
    'Downward_causation': ['stx', 'sty', 'str'],
}

IIT_METRICS = {
    'Information_storage':    ['xtx', 'yty', 'rtr', 'sts'],
    'Transfer_entropy':       ['xty', 'xtr', 'str', 'sty'],
    'Causal_density':         ['xtr', 'ytr', 'sty', 'str', 'str', 'xty', 'ytx', 'stx'],
    'Integrated_information': ['rts', 'xts', 'sts', 'sty', 'str', 'yts', 'ytx', 'stx', 'xty'],
}

ALL_METRIC_NAMES = list(DYNAMICS_GROUPS.keys()) + list(IIT_METRICS.keys())

ATOM_NAMES = [
    'rtr', 'rtx', 'rty', 'rts',
    'xtr', 'xtx', 'xty', 'xts',
    'ytr', 'ytx', 'yty', 'yts',
    'str', 'stx', 'sty', 'sts',
]


def _get_grouped_metric_proportions(npz, metric_groups):
    """Compute MI-proportion for each grouped metric from atom data.

    Each atom is divided by the total MI (sum of all 16 atoms) at each
    (tau, window).  A grouped metric's proportion = sum of its atoms'
    proportions.

    Returns dict[metric_name → ndarray (n_tau, n_windows)]  or None.
    """
    atoms_present = [a for a in ATOM_NAMES if f'atom_{a}' in npz]
    if len(atoms_present) < 16:
        return None

    stack = np.stack([npz[f'atom_{a}'] for a in atoms_present], axis=0)
    total_mi = np.nansum(stack, axis=0)
    # Mask windows where total MI is near-zero (proportion is meaningless)
    mi_thresh = np.nanpercentile(np.abs(total_mi), 5)
    mi_thresh = max(mi_thresh, 1e-12)
    total_mi_safe = np.where(np.abs(total_mi) < mi_thresh, np.nan, total_mi)

    proportions = {a: stack[i] / total_mi_safe for i, a in enumerate(atoms_present)}

    grouped = {}
    for mname, atoms in metric_groups.items():
        acc = np.zeros_like(total_mi)
        for a in atoms:
            if a in proportions:
                acc = acc + proportions[a]
        grouped[mname] = acc
    return grouped


# =============================================================================
# DISCOVERY & LOADING
# =============================================================================

def discover_configs():
    """Find all params_*.json files and return list of (hash, params)."""
    configs = []
    for pf in sorted(RESULTS_DIR.glob("params_*.json")):
        chash = pf.stem.replace("params_", "")
        with open(pf) as f:
            params = json.load(f)
        configs.append((chash, params))
    return configs


def discover_channels(chash, params):
    """Find channel directories that contain data for this hash."""
    channels = []
    for d in sorted(RESULTS_DIR.iterdir()):
        if not d.is_dir() or d.name.startswith("__"):
            continue
        if (d / f"stage_labels_{chash}.csv").exists():
            channels.append(d.name)
    return channels


def discover_bands(ch_dir, chash):
    """Return list of band subdirectories containing results for this hash."""
    bands = []
    for d in sorted(ch_dir.iterdir()):
        if d.is_dir() and (d / f"tii_per_window_{chash}.csv").exists():
            bands.append(d.name)
    return bands


def load_results(ch_dir, band, chash):
    """Load all result files for one channel/band.

    Returns
    -------
    tii_df : DataFrame  — per-window TII / divergence / z-score
    npz    : dict-like   — metrics_by_tau arrays
    stages : list        — stage labels per window
    """
    band_dir = ch_dir / band
    tii_csv = band_dir / f"tii_per_window_{chash}.csv"
    npz_file = band_dir / f"metrics_by_tau_{chash}.npz"

    if not tii_csv.exists():
        return None, None, None

    tii_df = pd.read_csv(tii_csv)
    npz = np.load(npz_file, allow_pickle=True) if npz_file.exists() else None

    # Merge above-regime CSV (saved separately because window set may differ)
    above_csv = band_dir / f"tii_per_window_above_{chash}.csv"
    if above_csv.exists():
        above_df = pd.read_csv(above_csv)
        above_cols = [c for c in above_df.columns if c not in ('window', 'time_min', 'stage')]
        if above_cols:
            tii_df = tii_df.merge(above_df[['window'] + above_cols],
                                  on='window', how='left')

    stages = tii_df['stage'].tolist()

    return tii_df, npz, stages


# =============================================================================
# CROSS-SCALE ANALYSIS (computed on the fly from saved per-τ data)
# =============================================================================

def _best_short_long(raw, min_overlap=10):
    """Find the shortest and longest τ indices with enough co-valid windows.

    Returns (short_idx, long_idx) or (0, -1) as fallback.
    The search tries the most separated pair first and relaxes inward.
    """
    n_tau = raw.shape[0]
    for long_i in range(n_tau - 1, 0, -1):
        for short_i in range(0, long_i):
            both = np.isfinite(raw[short_i]) & np.isfinite(raw[long_i])
            if both.sum() >= min_overlap:
                return short_i, long_i
    return 0, n_tau - 1  # fallback


def compute_cross_scale_prediction(npz, metric_name, max_offset=10):
    """Lagged correlation between shortest and longest τ timeseries."""
    tau_sec = npz['tau_sec']
    raw = npz[metric_name]  # (n_taus, n_windows) — may contain NaN
    si, li = _best_short_long(raw)
    short = raw[si]
    long = raw[li]
    # Filter to windows where both short and long τ have valid data
    valid = np.isfinite(short) & np.isfinite(long)
    short, long = short[valid], long[valid]
    if len(short) < 10:
        return {'offsets': list(range(-max_offset, max_offset + 1)),
                'correlations': np.zeros(2 * max_offset + 1),
                'best_offset': 0, 'best_correlation': 0}
    s_norm = (short - np.mean(short)) / (np.std(short) + 1e-10)
    l_norm = (long - np.mean(long)) / (np.std(long) + 1e-10)

    offsets = list(range(-max_offset, max_offset + 1))
    correlations = []
    for off in offsets:
        if off < 0:
            s, l = s_norm[-off:], l_norm[:off]
        elif off > 0:
            s, l = s_norm[:-off], l_norm[off:]
        else:
            s, l = s_norm, l_norm
        if len(s) > 10:
            c = np.corrcoef(s, l)[0, 1]
            correlations.append(c if np.isfinite(c) else 0)
        else:
            correlations.append(0)
    correlations = np.array(correlations)
    best = np.argmax(np.abs(correlations))
    return {'offsets': offsets, 'correlations': correlations,
            'best_offset': offsets[best], 'best_correlation': correlations[best]}


def compute_granger(npz, metric_name, max_order=5):
    """Granger causality between shortest and longest τ."""
    raw = npz[metric_name]
    si, li = _best_short_long(raw, min_overlap=20)
    s_raw, l_raw = raw[si], raw[li]
    valid = np.isfinite(s_raw) & np.isfinite(l_raw)
    short, long = s_raw[valid], l_raw[valid]
    best_s2l, best_l2s = 0.0, 0.0
    for order in range(1, max_order + 1):
        n = len(short) - order
        if n < 20:
            continue
        Y_l = long[order:]
        Y_s = short[order:]
        try:
            X_l = np.column_stack([long[order-i-1:n+order-i-1] for i in range(order)])
            X_s = np.column_stack([short[order-i-1:n+order-i-1] for i in range(order)])
            # short → long
            beta_r, *_ = lstsq(X_l, Y_l)
            rss_r = np.sum((Y_l - X_l @ beta_r) ** 2)
            X_b = np.column_stack([X_l, X_s])
            beta_u, *_ = lstsq(X_b, Y_l)
            rss_u = np.sum((Y_l - X_b @ beta_u) ** 2)
            df2 = len(Y_l) - 2 * order
            if rss_u > 0 and df2 > 0:
                F = ((rss_r - rss_u) / order) / (rss_u / df2)
                best_s2l = max(best_s2l, F)
            # long → short
            X_s2 = np.column_stack([short[order-i-1:n+order-i-1] for i in range(order)])
            X_l2 = np.column_stack([long[order-i-1:n+order-i-1] for i in range(order)])
            beta_r2, *_ = lstsq(X_s2, Y_s)
            rss_r2 = np.sum((Y_s - X_s2 @ beta_r2) ** 2)
            X_b2 = np.column_stack([X_s2, X_l2])
            beta_u2, *_ = lstsq(X_b2, Y_s)
            rss_u2 = np.sum((Y_s - X_b2 @ beta_u2) ** 2)
            df22 = len(Y_s) - 2 * order
            if rss_u2 > 0 and df22 > 0:
                F2 = ((rss_r2 - rss_u2) / order) / (rss_u2 / df22)
                best_l2s = max(best_l2s, F2)
        except Exception:
            pass
    if best_s2l > best_l2s and best_s2l > 2:
        direction = 'short_leads'
    elif best_l2s > best_s2l and best_l2s > 2:
        direction = 'long_leads'
    else:
        direction = 'bidirectional'
    return {'short_to_long': best_s2l, 'long_to_short': best_l2s,
            'direction': direction}


def compute_phase_coupling(npz, metric_name):
    """PLV between shortest and longest τ timeseries."""
    raw = npz[metric_name]
    si, li = _best_short_long(raw)
    s_raw, l_raw = raw[si], raw[li]
    valid = np.isfinite(s_raw) & np.isfinite(l_raw)
    short, long = s_raw[valid], l_raw[valid]
    if len(short) < 10:
        return {'plv': 0, 'mean_phase_diff_deg': 0, 'phase_direction': 'unknown'}
    try:
        sa = hilbert(short - np.mean(short))
        la = hilbert(long - np.mean(long))
        pd_ = np.angle(sa) - np.angle(la)
        plv = np.abs(np.mean(np.exp(1j * pd_)))
        mpd = np.angle(np.mean(np.exp(1j * pd_)))
        if mpd > 0.1:
            pdir = 'short_leads'
        elif mpd < -0.1:
            pdir = 'long_leads'
        else:
            pdir = 'in_phase'
        return {'plv': plv, 'mean_phase_diff_deg': np.degrees(mpd),
                'phase_direction': pdir}
    except Exception:
        return {'plv': 0, 'mean_phase_diff_deg': 0, 'phase_direction': 'unknown'}


# =============================================================================
# HELPERS
# =============================================================================

def add_stage_background(ax, time_min, stages, alpha=0.15):
    """Shade background by sleep stage."""
    if len(time_min) == 0:
        return
    t = np.asarray(time_min)
    dt = np.median(np.diff(t)) if len(t) > 1 else 0.5
    for i, (ti, st) in enumerate(zip(t, stages)):
        col = STAGE_COLORS.get(st, '#D3D3D3')
        ax.axvspan(ti - dt / 2, ti + dt / 2, color=col, alpha=alpha, lw=0)


def hypnogram_numeric(stages):
    """Convert stage labels to numeric for plotting."""
    mapping = {'Wake': 0, 'N1': -1, 'N2': -2, 'N3': -3, 'REM': -0.5, '?': 0.5}
    return [mapping.get(s, 0.5) for s in stages]


def _present_stages(stages):
    """Return list of stages actually present in order."""
    present = [s for s in STAGE_ORDER if s in stages]
    return present if present else sorted(set(stages))


def _break_at_gaps(time_min, *arrays, gap_factor=3.0):
    """Insert NaN at non-contiguous time gaps so line plots don't span them.

    Returns new time_min and corresponding arrays with NaN inserted at gaps.
    gap_factor : a gap is detected when the step exceeds gap_factor × median step.
    """
    t = np.asarray(time_min, dtype=float)
    if len(t) < 2:
        return (t,) + tuple(np.asarray(a, dtype=float) for a in arrays)
    dt = np.diff(t)
    med_dt = np.median(dt)
    if med_dt <= 0:
        return (t,) + tuple(np.asarray(a, dtype=float) for a in arrays)
    gap_idx = np.where(dt > gap_factor * med_dt)[0]  # indices BEFORE the gap
    if len(gap_idx) == 0:
        return (t,) + tuple(np.asarray(a, dtype=float) for a in arrays)
    # Build new arrays with NaN rows inserted at each gap
    new_t = list(t)
    new_arrs = [list(np.asarray(a, dtype=float)) for a in arrays]
    for offset, gi in enumerate(gap_idx):
        ins = gi + 1 + offset  # insertion position (shifts as we insert)
        mid_t = (new_t[ins - 1] + new_t[ins]) / 2
        new_t.insert(ins, mid_t)
        for na in new_arrs:
            na.insert(ins, np.nan)
    return (np.array(new_t),) + tuple(np.array(a) for a in new_arrs)


# =============================================================================
# PLOTS  —  12-panel per-metric detail
# =============================================================================

def plot_12_panel(tii_df, npz, channel, metric_name, tau_sec, out_dir):
    """12-panel analysis figure for one metric (adapted from temporal_integration_index_eeg.py)."""
    time_min = tii_df['time_min'].values
    stages = tii_df['stage'].tolist()
    tii = tii_df[f'{metric_name}_tii'].values
    div_z = tii_df[f'{metric_name}_div_zscore'].values
    divergence = tii_df[f'{metric_name}_divergence'].values

    pred = compute_cross_scale_prediction(npz, metric_name)
    gc = compute_granger(npz, metric_name)
    pc = compute_phase_coupling(npz, metric_name)

    corr_key = f'{metric_name}_corr'
    corr_matrix = npz[corr_key] if corr_key in npz else np.eye(len(tau_sec))

    raw = npz[metric_name]  # (n_taus, n_windows)
    si, li = _best_short_long(raw)
    tau_short, tau_long = tau_sec[si], tau_sec[li]

    fig = plt.figure(figsize=(22, 15))
    fig.suptitle(f'TII Sleep Detail: {channel} — {metric_name}', fontsize=14,
                 fontweight='bold')

    # 1 — TII timeseries with stage background + 3-state clustering
    ax1 = fig.add_subplot(3, 4, 1)
    add_stage_background(ax1, time_min, stages)
    valid_tii = np.isfinite(tii)
    if valid_tii.sum() >= 3:
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        states = np.full(len(tii), -1, dtype=int)
        states[valid_tii] = kmeans.fit_predict(tii[valid_tii].reshape(-1, 1))
        order = np.argsort(kmeans.cluster_centers_.flatten())
        smap = {old: new for new, old in enumerate(order)}
        smap[-1] = -1
        states = np.array([smap[s] for s in states])
        cols_st = ['#ff6b6b', '#ffd93d', '#6bcf6b']
        for s in range(3):
            mask = states == s
            ax1.fill_between(time_min, 0, 1, where=mask, alpha=0.2,
                             color=cols_st[s], label=f'State {s}')
    t_gap, tii_gap = _break_at_gaps(time_min, tii)
    ax1.plot(t_gap, tii_gap, 'k-', lw=1)
    ax1.set_ylim(0, 1); ax1.set_xlabel('Time (min)'); ax1.set_ylabel('TII')
    ax1.set_title('TII with KMeans states'); ax1.grid(alpha=0.3)

    # 2 — TII distribution
    ax2 = fig.add_subplot(3, 4, 2)
    tii_valid = tii[np.isfinite(tii)]
    ax2.hist(tii_valid, bins=40, edgecolor='black', alpha=0.7)
    ax2.axvline(np.mean(tii_valid), color='red', ls='--',
                label=f'Mean: {np.mean(tii_valid):.3f}')
    ax2.set_xlabel('TII'); ax2.set_ylabel('Count')
    ax2.set_title('TII Distribution'); ax2.legend(fontsize=8); ax2.grid(alpha=0.3)

    # 3 — Divergence Z-score
    ax3 = fig.add_subplot(3, 4, 3)
    colors = np.where(div_z < -2, 'green', np.where(div_z > 2, 'red', 'gray'))
    ax3.scatter(time_min, div_z, c=colors, s=10, alpha=0.6)
    ax3.axhline(-2, color='green', ls='--', label='Integrated (z<-2)')
    ax3.axhline(2, color='red', ls='--', label='Fragmented (z>2)')
    ax3.axhline(0, color='black', ls='-', alpha=0.3)
    ax3.set_xlabel('Time (min)'); ax3.set_ylabel('Z-score')
    ax3.set_title('Divergence vs Surrogate'); ax3.legend(fontsize=7)
    ax3.grid(alpha=0.3)

    # 4 — Granger causality
    ax4 = fig.add_subplot(3, 4, 4)
    ax4.bar(['Short→Long', 'Long→Short'],
            [gc['short_to_long'], gc['long_to_short']],
            color=['#3498db', '#e74c3c'], alpha=0.7, edgecolor='black')
    ax4.axhline(3.84, color='black', ls='--', label='F crit ≈ 3.84')
    ax4.set_ylabel('F-statistic')
    ax4.set_title(f'Granger: {gc["direction"]}'); ax4.legend(fontsize=8)
    ax4.grid(alpha=0.3, axis='y')

    # 5 — Cross-τ correlation matrix
    ax5 = fig.add_subplot(3, 4, 5)
    labels = [f'{t:.3g}' if t < 1 else f'{t:.0f}' for t in tau_sec]
    im = ax5.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
    ax5.set_xticks(range(len(tau_sec))); ax5.set_yticks(range(len(tau_sec)))
    ax5.set_xticklabels(labels, fontsize=6, rotation=45)
    ax5.set_yticklabels(labels, fontsize=6)
    ax5.set_xlabel('τ (s)'); ax5.set_ylabel('τ (s)')
    mc = npz[corr_key].mean() if corr_key in npz else 0
    ax5.set_title(f'Cross-τ Coupling')
    plt.colorbar(im, ax=ax5)

    # 6 — Phase coupling bar
    ax6 = fig.add_subplot(3, 4, 6)
    ax6.bar(['PLV'], [pc['plv']], color='purple', alpha=0.7)
    ax6.axhline(0.5, color='red', ls='--', label='0.5')
    ax6.set_ylim(0, 1); ax6.set_ylabel('PLV')
    ax6.set_title(f'PLV={pc["plv"]:.3f}, {pc["phase_direction"]}')
    ax6.legend(fontsize=8); ax6.grid(alpha=0.3, axis='y')

    # 7 — Cross-scale prediction
    ax7 = fig.add_subplot(3, 4, 7)
    ax7.bar(pred['offsets'], pred['correlations'], alpha=0.7)
    ax7.axvline(pred['best_offset'], color='red', ls='--',
                label=f'Best: {pred["best_offset"]}')
    ax7.set_xlabel('Offset (windows)'); ax7.set_ylabel('Correlation')
    ax7.set_title('Cross-Scale Prediction'); ax7.legend(fontsize=8)
    ax7.grid(alpha=0.3)

    # 8 — Phase difference bar
    ax8 = fig.add_subplot(3, 4, 8)
    ax8.bar(['Phase Diff'], [abs(pc['mean_phase_diff_deg'])],
            color='purple', alpha=0.7)
    ax8.axhline(45, color='orange', ls='--', label='45°')
    ax8.axhline(90, color='red', ls='--', label='90°')
    ax8.set_ylim(0, 180); ax8.set_ylabel('Degrees')
    ax8.set_title(f'Phase Diff: {pc["mean_phase_diff_deg"]:.1f}°')
    ax8.legend(fontsize=8); ax8.grid(alpha=0.3, axis='y')

    # 9 — Raw metric by τ
    ax9 = fig.add_subplot(3, 4, 9)
    cmap = plt.cm.viridis(np.linspace(0, 1, len(tau_sec)))
    for i, tau in enumerate(tau_sec):
        t_gap, raw_gap = _break_at_gaps(time_min, raw[i])
        ax9.plot(t_gap, raw_gap, color=cmap[i], alpha=0.7, lw=0.8,
                 label=f'{tau:.3g}s')
    ax9.set_xlabel('Time (min)'); ax9.set_ylabel('bits')
    ax9.set_title(f'Raw {metric_name} by τ')
    ax9.legend(fontsize=5, ncol=2, title='τ'); ax9.grid(alpha=0.3)

    # 10 — τ gradient distribution
    ax10 = fig.add_subplot(3, 4, 10)
    grads = []
    for t in range(raw.shape[1]):
        col = raw[:, t]
        valid = np.isfinite(col)
        if valid.sum() >= 3 and np.std(col[valid]) > 0:
            idx = np.where(valid)[0]
            grads.append(np.polyfit(idx, col[valid], 1)[0])
        else:
            grads.append(0)
    grads = np.array(grads)
    ax10.hist(grads, bins=40, edgecolor='black', alpha=0.7)
    ax10.axvline(0, color='red', ls='--')
    ax10.set_xlabel('τ Gradient'); ax10.set_ylabel('Count')
    ax10.set_title('Gradient (+: ↑ with τ)'); ax10.grid(alpha=0.3)

    # 11 — Real vs surrogate divergence
    ax11 = fig.add_subplot(3, 4, 11)
    ax11.hist(divergence, bins=30, alpha=0.5, label='Real', density=True,
              color='blue')
    # Use z-score to infer surrogate mean
    ax11.set_xlabel('Divergence'); ax11.set_ylabel('Density')
    ax11.set_title('Divergence Distribution'); ax11.legend(); ax11.grid(alpha=0.3)

    # 12 — Summary text
    ax12 = fig.add_subplot(3, 4, 12)
    ax12.axis('off')
    pct_i = 100 * np.nanmean(div_z < -2) if len(div_z) else 0
    pct_f = 100 * np.nanmean(div_z > 2) if len(div_z) else 0
    txt = (f"SUMMARY\n"
           f"Channel: {channel}   Metric: {metric_name}\n"
           f"{'=' * 40}\n"
           f"Approach: Takens (t, t+τ, t+2τ, t+3τ)\n"
           f"τ range: {min(tau_sec):.3g}s – {max(tau_sec):.0f}s\n"
           f"τ pair : {tau_short:.3g}s vs {tau_long:.3g}s\n"
           f"Window : {30}s non-overlapping\n\n"
           f"Mean TII       : {np.nanmean(tii):.4f}\n"
           f"TII Std        : {np.nanstd(tii):.4f}\n\n"
           f"Granger  S→L   : {gc['short_to_long']:.3f}\n"
           f"Granger  L→S   : {gc['long_to_short']:.3f}\n"
           f"Direction      : {gc['direction']}\n\n"
           f"PLV            : {pc['plv']:.3f}\n"
           f"Phase Diff     : {pc['mean_phase_diff_deg']:.1f}°\n\n"
           f"% Integrated   : {pct_i:.1f}%\n"
           f"% Fragmented   : {pct_f:.1f}%")
    ax12.text(0.02, 0.98, txt, transform=ax12.transAxes, fontsize=8,
              va='top', fontfamily='monospace',
              bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.tight_layout()
    plt.savefig(out_dir / f"detail_{metric_name}_{channel}.png",
                dpi=150, bbox_inches='tight')
    plt.close()


def plot_12_panel_per_stage(tii_df, npz, channel, metric_name, tau_sec, out_dir,
                            min_windows=20):
    """Generate one 12-panel figure per sleep stage (filtering windows)."""
    stages = tii_df['stage'].values
    n_windows_total = len(tii_df)

    for stage in _present_stages(stages):
        mask = stages == stage
        if np.sum(mask) < min_windows:
            continue

        # Filter tii_df
        stage_df = tii_df[mask].reset_index(drop=True)

        # Filter npz arrays — create a dict that mirrors NpzFile access
        stage_npz = {}
        for key in (npz.files if hasattr(npz, 'files') else npz.keys()):
            arr = npz[key]
            if isinstance(arr, np.ndarray):
                if arr.ndim == 2 and arr.shape[1] == n_windows_total:
                    stage_npz[key] = arr[:, mask]
                elif arr.ndim == 1 and len(arr) == n_windows_total:
                    stage_npz[key] = arr[mask]
                else:
                    stage_npz[key] = arr
            else:
                stage_npz[key] = arr

        # Recompute correlation matrix for this stage subset (NaN-aware)
        if metric_name in stage_npz:
            raw = stage_npz[metric_name]
            if raw.shape[1] > 1:
                n_tau = raw.shape[0]
                corr = np.full((n_tau, n_tau), np.nan)
                for i in range(n_tau):
                    corr[i, i] = 1.0
                    for j in range(i + 1, n_tau):
                        both = np.isfinite(raw[i]) & np.isfinite(raw[j])
                        if both.sum() > 2:
                            r = np.corrcoef(raw[i, both], raw[j, both])[0, 1]
                            corr[i, j] = r
                            corr[j, i] = r
                stage_npz[f'{metric_name}_corr'] = corr

        # Use stage-labelled channel name so plot_12_panel saves with unique filename
        stage_channel = f"{channel}_stage_{stage}"
        plot_12_panel(stage_df, stage_npz, stage_channel, metric_name,
                      tau_sec, out_dir)


# =============================================================================
# REGIME COMPARISON PLOTS  (within vs above autocorrelation)
# =============================================================================

def _has_regime_columns(tii_df):
    """Check whether the CSV has the regime-split columns."""
    return any(c.endswith('_tii_within') for c in tii_df.columns)


def plot_regime_comparison_timeseries(tii_df, channel, out_dir,
                                     metrics=None):
    """Side-by-side TII timeseries: within-autocorr vs above-autocorr."""
    if not _has_regime_columns(tii_df):
        return
    if metrics is None:
        metrics = [m for m in ALL_METRIC_NAMES
                   if f'{m}_tii_within' in tii_df.columns
                   and f'{m}_tii_above' in tii_df.columns]
    else:
        metrics = [m for m in metrics
                   if f'{m}_tii_within' in tii_df.columns
                   and f'{m}_tii_above' in tii_df.columns]
    if not metrics:
        return

    time_min = tii_df['time_min'].values
    stages = tii_df['stage'].tolist()
    n = len(metrics)

    fig, axes = plt.subplots(n, 2, figsize=(20, 3.5 * n), squeeze=False)
    for row, m in enumerate(metrics):
        for col, (regime, label, color) in enumerate([
            ('within', f'Within autocorr (τ < boundary)', '#3498db'),
            ('above', f'Above autocorr (τ ≥ boundary)', '#e74c3c'),
        ]):
            ax = axes[row, col]
            tii = tii_df[f'{m}_tii_{regime}'].values
            add_stage_background(ax, time_min, stages, alpha=0.15)
            t_gap, tii_gap = _break_at_gaps(time_min, tii)
            ax.plot(t_gap, tii_gap, color=color, lw=0.8, alpha=0.8)
            # Rolling mean
            if len(tii) > 10:
                win = min(10, len(tii) // 3)
                rm = pd.Series(tii).rolling(win, center=True, min_periods=1).mean()
                t_gap2, rm_gap = _break_at_gaps(time_min, rm.values)
                ax.plot(t_gap2, rm_gap, color=color, lw=2.5, alpha=0.9)
            ax.set_ylim(0, 1)
            ax.set_ylabel(f'{m}\nTII')
            ax.grid(alpha=0.3)
            ax.text(0.01, 0.95, f'μ={np.nanmean(tii):.3f}', transform=ax.transAxes,
                    fontsize=9, va='top',
                    bbox=dict(facecolor='white', alpha=0.8, boxstyle='round'))
            if row == 0:
                ax.set_title(label, fontsize=11, fontweight='bold')
            if row == n - 1:
                ax.set_xlabel('Time (min)')

    fig.suptitle(f'Regime Comparison (Within vs Above Autocorrelation) — {channel}',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_dir / f"regime_comparison_timeseries_{channel}.png",
                dpi=150, bbox_inches='tight')
    plt.close()


def plot_regime_by_stage(tii_df, channel, out_dir, metrics=None):
    """Paired box+violin: within-autocorr vs above-autocorr, per stage."""
    if not _has_regime_columns(tii_df):
        return
    if metrics is None:
        metrics = [m for m in ALL_METRIC_NAMES
                   if f'{m}_tii_within' in tii_df.columns
                   and f'{m}_tii_above' in tii_df.columns]
    else:
        metrics = [m for m in metrics
                   if f'{m}_tii_within' in tii_df.columns
                   and f'{m}_tii_above' in tii_df.columns]
    if not metrics:
        return

    stages = tii_df['stage'].values
    present = _present_stages(stages)
    if len(present) < 2:
        return

    n = len(metrics)
    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5.5 * nrows))
    axes = np.atleast_2d(axes)

    for idx, m in enumerate(metrics):
        ax = axes.flat[idx]
        x = np.arange(len(present))
        width = 0.35
        means_w, sems_w = [], []
        means_a, sems_a = [], []
        for stage in present:
            mask_s = stages == stage
            vw = tii_df.loc[mask_s, f'{m}_tii_within'].dropna().values
            va = tii_df.loc[mask_s, f'{m}_tii_above'].dropna().values
            means_w.append(np.mean(vw) if len(vw) else 0)
            sems_w.append(np.std(vw) / np.sqrt(max(len(vw), 1)))
            means_a.append(np.mean(va) if len(va) else 0)
            sems_a.append(np.std(va) / np.sqrt(max(len(va), 1)))

        ax.bar(x - width / 2, means_w, width, yerr=sems_w,
               label='Within autocorr', color='#3498db', alpha=0.7,
               edgecolor='black', lw=0.5)
        ax.bar(x + width / 2, means_a, width, yerr=sems_a,
               label='Above autocorr', color='#e74c3c', alpha=0.7,
               edgecolor='black', lw=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(present)
        ax.set_ylabel('Mean TII')
        ax.set_ylim(0, 1)
        ax.set_title(m.replace('_', ' '), fontsize=10)
        ax.grid(alpha=0.3, axis='y')
        if idx == 0:
            ax.legend(fontsize=8)

    for idx in range(n, nrows * ncols):
        axes.flat[idx].axis('off')

    fig.suptitle(f'Regime × Stage — {channel}', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_dir / f"regime_by_stage_{channel}.png",
                dpi=150, bbox_inches='tight')
    plt.close()


def plot_regime_scatter(tii_df, channel, out_dir, metrics=None):
    """Scatter: TII_within vs TII_above, coloured by sleep stage."""
    if not _has_regime_columns(tii_df):
        return
    if metrics is None:
        metrics = [m for m in ALL_METRIC_NAMES
                   if f'{m}_tii_within' in tii_df.columns
                   and f'{m}_tii_above' in tii_df.columns]
    else:
        metrics = [m for m in metrics
                   if f'{m}_tii_within' in tii_df.columns
                   and f'{m}_tii_above' in tii_df.columns]
    if not metrics:
        return

    stages = tii_df['stage'].values
    present = _present_stages(stages)
    n = len(metrics)
    ncols = min(n, 4)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 5 * nrows))
    axes = np.atleast_2d(axes)

    for idx, m in enumerate(metrics):
        ax = axes.flat[idx]
        tw = tii_df[f'{m}_tii_within'].values
        ta = tii_df[f'{m}_tii_above'].values
        for stage in present:
            mask_s = stages == stage
            col = STAGE_COLORS.get(stage, '#ccc')
            ax.scatter(tw[mask_s], ta[mask_s], alpha=0.3, s=12,
                       c=col, label=stage)
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, lw=1)
        valid = np.isfinite(tw) & np.isfinite(ta)
        if np.sum(valid) > 10:
            r = np.corrcoef(tw[valid], ta[valid])[0, 1]
            ax.text(0.05, 0.95, f'r = {r:.3f}', transform=ax.transAxes,
                    fontsize=10, va='top', fontweight='bold')
        ax.set_xlabel('TII within autocorr')
        ax.set_ylabel('TII above autocorr')
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_title(m.replace('_', ' '), fontsize=10)
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=7, markerscale=2)

    for idx in range(n, nrows * ncols):
        axes.flat[idx].axis('off')

    fig.suptitle(f'TII Within vs Above Autocorrelation — {channel}',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_dir / f"regime_scatter_{channel}.png",
                dpi=150, bbox_inches='tight')
    plt.close()


def plot_regime_zscore_comparison(tii_df, channel, out_dir, metrics=None):
    """Compare % significantly integrated windows for each regime, by stage."""
    if not _has_regime_columns(tii_df):
        return
    if metrics is None:
        metrics = [m for m in ALL_METRIC_NAMES
                   if f'{m}_div_zscore_within' in tii_df.columns
                   and f'{m}_div_zscore_above' in tii_df.columns]
    else:
        metrics = [m for m in metrics
                   if f'{m}_div_zscore_within' in tii_df.columns
                   and f'{m}_div_zscore_above' in tii_df.columns]
    if not metrics:
        return

    stages = tii_df['stage'].values
    present = _present_stages(stages)
    if len(present) < 2:
        return

    n = len(metrics)
    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows))
    axes = np.atleast_2d(axes)

    for idx, m in enumerate(metrics):
        ax = axes.flat[idx]
        x = np.arange(len(present))
        width = 0.35
        pct_w, pct_a = [], []
        for stage in present:
            mask_s = stages == stage
            zw = tii_df.loc[mask_s, f'{m}_div_zscore_within'].dropna().values
            za = tii_df.loc[mask_s, f'{m}_div_zscore_above'].dropna().values
            pct_w.append(100 * np.mean(zw < -2) if len(zw) else 0)
            pct_a.append(100 * np.mean(za < -2) if len(za) else 0)

        ax.bar(x - width / 2, pct_w, width,
               label='Within autocorr', color='#3498db', alpha=0.7,
               edgecolor='black', lw=0.5)
        ax.bar(x + width / 2, pct_a, width,
               label='Above autocorr', color='#e74c3c', alpha=0.7,
               edgecolor='black', lw=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(present)
        ax.set_ylabel('% Significantly Integrated')
        ax.set_title(m.replace('_', ' '), fontsize=10)
        ax.grid(alpha=0.3, axis='y')
        if idx == 0:
            ax.legend(fontsize=8)

    for idx in range(n, nrows * ncols):
        axes.flat[idx].axis('off')

    fig.suptitle(f'Significance: Within vs Above Autocorrelation — {channel}',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_dir / f"regime_zscore_comparison_{channel}.png",
                dpi=150, bbox_inches='tight')
    plt.close()


# =============================================================================
# SLEEP-SPECIFIC PLOTS
# =============================================================================

def plot_hypnogram_tii(tii_df, channel, out_dir, metrics=None):
    """Hypnogram with TII overlay for selected metrics."""
    if metrics is None:
        metrics = ['Storage', 'Transfer', 'Integrated_information']
    metrics = [m for m in metrics if f'{m}_tii' in tii_df.columns]
    if not metrics:
        return

    n_metrics = len(metrics)
    fig, axes = plt.subplots(n_metrics + 1, 1, figsize=(18, 3 * (n_metrics + 1)),
                             sharex=True,
                             gridspec_kw={'height_ratios': [1] + [2] * n_metrics})

    time_min = tii_df['time_min'].values
    stages = tii_df['stage'].tolist()

    # Hypnogram
    ax_h = axes[0]
    hyp = hypnogram_numeric(stages)
    ax_h.step(time_min, hyp, where='mid', color='black', lw=1.2)
    add_stage_background(ax_h, time_min, stages, alpha=0.25)
    ax_h.set_yticks([0, -0.5, -1, -2, -3])
    ax_h.set_yticklabels(['W', 'R', 'N1', 'N2', 'N3'])
    ax_h.set_ylabel('Stage')
    ax_h.set_title(f'Hypnogram + TII — {channel}', fontweight='bold')
    ax_h.set_ylim(-3.5, 0.5)
    ax_h.grid(alpha=0.3)

    metric_colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6', '#f39c12',
                     '#1abc9c', '#e67e22', '#8e44ad', '#2c3e50', '#16a085']

    for i, m in enumerate(metrics):
        ax = axes[i + 1]
        tii = tii_df[f'{m}_tii'].values
        add_stage_background(ax, time_min, stages, alpha=0.15)
        t_gap, tii_gap = _break_at_gaps(time_min, tii)
        ax.plot(t_gap, tii_gap, color=metric_colors[i % len(metric_colors)],
                lw=1, alpha=0.8)
        # Rolling mean
        if len(tii) > 10:
            win = min(10, len(tii) // 3)
            rm = pd.Series(tii).rolling(win, center=True, min_periods=1).mean()
            t_gap2, rm_gap = _break_at_gaps(time_min, rm.values)
            ax.plot(t_gap2, rm_gap, color=metric_colors[i % len(metric_colors)],
                    lw=2.5, alpha=0.9)
        ax.set_ylabel(f'{m}\nTII')
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.text(0.01, 0.95, f'μ={np.mean(tii):.3f}', transform=ax.transAxes,
                fontsize=9, va='top',
                bbox=dict(facecolor='white', alpha=0.8, boxstyle='round'))

    axes[-1].set_xlabel('Time (min)')
    plt.tight_layout()
    plt.savefig(out_dir / f"hypnogram_tii_{channel}.png",
                dpi=150, bbox_inches='tight')
    plt.close()


def plot_tii_by_stage(tii_df, channel, out_dir, metric_groups=None, prefix='',
                      npz=None):
    """Box + violin plots of MI-proportion by sleep stage for each metric.

    MI-proportion = metric's share of total MI (sum of constituent atom
    proportions).  Falls back to raw TII if atom data is unavailable.
    """
    if metric_groups is None:
        metric_groups = DYNAMICS_GROUPS

    stages = tii_df['stage'].values
    present = _present_stages(stages)
    if len(present) < 2:
        return

    # Try MI-proportion from atom data
    all_groups = {**DYNAMICS_GROUPS, **IIT_METRICS}
    gprops = _get_grouped_metric_proportions(npz, all_groups) if npz is not None else None
    use_proportion = gprops is not None

    metrics = [m for m in metric_groups
               if (m in gprops if use_proportion else f'{m}_tii' in tii_df.columns)]
    n = len(metrics)
    if n == 0:
        return

    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 5 * nrows))
    axes = np.atleast_2d(axes)

    for idx, m in enumerate(metrics):
        ax = axes.flat[idx]

        if use_proportion:
            # Median across τ for each window → one value per window
            vals = np.nanmedian(gprops[m], axis=0)  # shape (n_windows,)
            data = [vals[stages == s] for s in present]
            data = [d[np.isfinite(d)] for d in data]
            ylabel = 'MI proportion (median across τ)'
        else:
            data = [tii_df.loc[stages == s, f'{m}_tii'].dropna().values
                    for s in present]
            ylabel = 'TII'

        colors = [STAGE_COLORS.get(s, '#ccc') for s in present]

        # Filter empty groups for violin
        nonempty = [i for i, d in enumerate(data) if len(d) >= 3]
        if len(nonempty) < 2:
            ax.set_title(m.replace('_', ' '), fontsize=10)
            continue

        vp = ax.violinplot([data[i] for i in nonempty],
                           positions=nonempty, showmedians=True)
        for pc_body, col_idx in zip(vp['bodies'], nonempty):
            pc_body.set_facecolor(colors[col_idx])
            pc_body.set_alpha(0.5)
        bp = ax.boxplot([data[i] for i in nonempty],
                        positions=nonempty, widths=0.3,
                        patch_artist=True, showfliers=False)
        for patch, col_idx in zip(bp['boxes'], nonempty):
            patch.set_facecolor(colors[col_idx])
            patch.set_alpha(0.7)

        ax.set_xticks(range(len(present)))
        ax.set_xticklabels([f'{s}\n(n={len(d)})' for s, d in zip(present, data)])
        ax.set_ylabel(ylabel)
        if not use_proportion:
            ax.set_ylim(0, 1)
        ax.grid(alpha=0.3, axis='y')

        # Kruskal-Wallis + epsilon-squared effect size
        valid = [data[i] for i in nonempty if len(data[i]) >= 3]
        if len(valid) >= 2:
            try:
                stat, p = kruskal(*valid)
                N = sum(len(d) for d in valid)
                k = len(valid)
                eps2 = (stat - k + 1) / (N - k)
                eps2 = max(0, eps2)
                eff = 'large' if eps2 > 0.14 else 'medium' if eps2 > 0.06 else 'small'
                sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
                ax.set_title(f'{m.replace("_", " ")}\nKW p={p:.2e} {sig}  ε²={eps2:.3f} ({eff})',
                             fontsize=9)
            except Exception:
                ax.set_title(m.replace('_', ' '), fontsize=10)
        else:
            ax.set_title(m.replace('_', ' '), fontsize=10)

    for idx in range(n, nrows * ncols):
        axes.flat[idx].axis('off')

    label = prefix.replace('_', ' ').title() if prefix else 'Dynamics'
    kind = 'MI-proportion' if use_proportion else 'TII'
    fig.suptitle(f'{label} {kind} by Sleep Stage — {channel}', fontsize=13,
                 fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_dir / f"{prefix}tii_by_stage_{channel}.png",
                dpi=150, bbox_inches='tight')
    plt.close()


def plot_tii_spectrum_by_stage(tii_df, npz, channel, out_dir):
    """MI-proportion spectrum: proportion of total MI for each grouped metric
    as a function of τ, one line per stage.  Removes the total-MI confound
    so stages are comparable on the same scale.

    Falls back to raw bits if atom data is not available.
    """
    stages = tii_df['stage'].values
    present = _present_stages(stages)
    tau_sec = npz['tau_sec']

    all_groups = {**DYNAMICS_GROUPS, **IIT_METRICS}
    metrics = [m for m in ALL_METRIC_NAMES if m in npz]
    n = len(metrics)
    if n == 0:
        return

    # Try MI-proportion; fall back to raw
    gprops = _get_grouped_metric_proportions(npz, all_groups)
    use_proportion = gprops is not None

    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.5 * nrows))
    axes = np.atleast_2d(axes)

    for idx, m in enumerate(metrics):
        ax = axes.flat[idx]
        data = gprops[m] if use_proportion and m in gprops else npz[m]

        for stage in present:
            mask = stages == stage
            if np.sum(mask) < 3:
                continue
            sub = data[:, mask]
            n_valid = np.sum(np.isfinite(sub), axis=1)
            min_n = 10
            med_by_tau = np.where(n_valid >= min_n,
                                  np.nanmedian(sub, axis=1), np.nan)
            q25 = np.where(n_valid >= min_n,
                           np.nanpercentile(sub, 25, axis=1), np.nan)
            q75 = np.where(n_valid >= min_n,
                           np.nanpercentile(sub, 75, axis=1), np.nan)
            col = STAGE_COLORS[stage]
            ax.plot(tau_sec, med_by_tau, 'o-', color=col, label=stage,
                    lw=1.5, markersize=4)
            ax.fill_between(tau_sec, q25, q75, color=col, alpha=0.15)

        ax.set_xscale('log')
        ax.set_xlabel('τ (s)')
        ax.set_ylabel('MI proportion' if use_proportion else 'Mean metric (bits)')
        ax.set_title(m.replace('_', ' '))
        ax.grid(alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=7)

    for idx in range(n, nrows * ncols):
        axes.flat[idx].axis('off')

    label = 'MI-proportion' if use_proportion else 'Metric'
    fig.suptitle(f'{label} Spectrum by Stage — {channel}', fontsize=13,
                 fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_dir / f"tii_spectrum_by_stage_{channel}.png",
                dpi=150, bbox_inches='tight')
    plt.close()


def plot_stage_transitions(tii_df, channel, out_dir, half_window=5):
    """TII trajectory around sleep stage transitions."""
    stages = tii_df['stage'].values
    time_min = tii_df['time_min'].values

    # Identify transitions
    transitions = {}
    for i in range(1, len(stages)):
        if stages[i] != stages[i - 1] and stages[i] != '?' and stages[i - 1] != '?':
            key = f'{stages[i-1]}→{stages[i]}'
            if key not in transitions:
                transitions[key] = []
            transitions[key].append(i)

    if not transitions:
        return

    # Select top transition types (by count)
    top_trans = sorted(transitions.keys(), key=lambda k: len(transitions[k]),
                       reverse=True)[:6]

    metrics_to_show = ['Storage', 'Transfer', 'Integrated_information']
    metrics_to_show = [m for m in metrics_to_show if f'{m}_tii' in tii_df.columns]
    if not metrics_to_show:
        metrics_to_show = [m for m in ALL_METRIC_NAMES
                           if f'{m}_tii' in tii_df.columns][:3]

    n_trans = len(top_trans)
    n_met = len(metrics_to_show)
    if n_trans == 0 or n_met == 0:
        return

    fig, axes = plt.subplots(n_met, n_trans, figsize=(4 * n_trans, 3.5 * n_met),
                             squeeze=False)

    offsets = np.arange(-half_window, half_window + 1)

    for col, tname in enumerate(top_trans):
        indices = transitions[tname]
        for row, m in enumerate(metrics_to_show):
            ax = axes[row, col]
            tii_col = tii_df[f'{m}_tii'].values
            aligned = []
            for idx in indices:
                start = idx - half_window
                end = idx + half_window + 1
                if start >= 0 and end <= len(tii_col):
                    aligned.append(tii_col[start:end])
            if not aligned:
                ax.set_visible(False)
                continue
            aligned = np.array(aligned)
            mean_traj = np.mean(aligned, axis=0)
            sem_traj = np.std(aligned, axis=0) / np.sqrt(len(aligned))
            ax.plot(offsets, mean_traj, 'k-o', lw=1.5, markersize=4)
            ax.fill_between(offsets, mean_traj - sem_traj,
                            mean_traj + sem_traj, alpha=0.25, color='steelblue')
            ax.axvline(0, color='red', ls='--', alpha=0.7)
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.3)
            if row == 0:
                ax.set_title(f'{tname}\n(n={len(aligned)})', fontsize=9)
            if col == 0:
                ax.set_ylabel(f'{m}\nTII')
            if row == n_met - 1:
                ax.set_xlabel('Epochs from transition')

    fig.suptitle(f'TII Around Stage Transitions — {channel}', fontsize=13,
                 fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_dir / f"stage_transitions_{channel}.png",
                dpi=150, bbox_inches='tight')
    plt.close()


def plot_metric_fingerprint_radar(tii_df, channel, out_dir):
    """Radar chart: mean TII per metric for each stage."""
    stages_present = _present_stages(tii_df['stage'].values)
    metrics = [m for m in ALL_METRIC_NAMES if f'{m}_tii' in tii_df.columns]

    if len(metrics) < 3 or len(stages_present) < 2:
        return

    n_metrics = len(metrics)
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    for stage in stages_present:
        mask = tii_df['stage'] == stage
        vals = [tii_df.loc[mask, f'{m}_tii'].mean() for m in metrics]
        vals += vals[:1]
        col = STAGE_COLORS.get(stage, '#ccc')
        ax.plot(angles, vals, 'o-', color=col, lw=2, label=stage, markersize=5)
        ax.fill(angles, vals, alpha=0.1, color=col)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([m.replace('_', '\n') for m in metrics], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_title(f'TII Fingerprint by Stage — {channel}', fontsize=12,
                 fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9)
    plt.tight_layout()
    plt.savefig(out_dir / f"metric_fingerprint_{channel}.png",
                dpi=150, bbox_inches='tight')
    plt.close()


def plot_iit_dashboard(tii_df, npz, channel, tau_sec, out_dir):
    """3-row × 4-col dashboard for IIT metrics."""
    iit_names = [m for m in IIT_METRICS if f'{m}_tii' in tii_df.columns]
    if not iit_names:
        return

    time_min = tii_df['time_min'].values
    stages = tii_df['stage'].tolist()
    n = len(iit_names)
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#9b59b6']

    fig, axes = plt.subplots(3, n, figsize=(5 * n, 12))
    if n == 1:
        axes = axes.reshape(-1, 1)

    for col, (m, c) in enumerate(zip(iit_names, colors)):
        tii = tii_df[f'{m}_tii'].values
        div_z = tii_df[f'{m}_div_zscore'].values

        # Row 1: TII timecourse
        ax = axes[0, col]
        add_stage_background(ax, time_min, stages, alpha=0.15)
        ax.plot(time_min, tii, color=c, lw=0.8)
        ax.fill_between(time_min, 0, 1, where=div_z < -2,
                        alpha=0.2, color='green')
        ax.fill_between(time_min, 0, 1, where=div_z > 2,
                        alpha=0.2, color='red')
        ax.set_ylim(0, 1); ax.set_ylabel('TII')
        ax.set_title(m.replace('_', ' '), fontsize=11, fontweight='bold')
        ax.grid(alpha=0.3)

        # Row 2: TII distribution
        ax = axes[1, col]
        ax.hist(tii[np.isfinite(tii)], bins=30, edgecolor='black', alpha=0.7, color=c)
        ax.axvline(np.nanmean(tii), color='black', ls='--', lw=2)
        ax.set_xlabel('TII'); ax.set_ylabel('Count')
        ax.text(0.95, 0.95, f'μ={np.nanmean(tii):.3f}', transform=ax.transAxes,
                fontsize=10, ha='right', va='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        ax.grid(alpha=0.3)

        # Row 3: Raw by τ
        ax = axes[2, col]
        if m in npz:
            raw = npz[m]
            for i, tau in enumerate(tau_sec):
                alpha_v = 0.4 + 0.6 * (i / len(tau_sec))
                ax.plot(time_min, raw[i], alpha=alpha_v, lw=0.6,
                        label=f'{tau:.3g}s' if i % 3 == 0 else None)
        ax.set_xlabel('Time (min)'); ax.set_ylabel('bits')
        ax.set_title('Raw by τ')
        ax.legend(fontsize=6, ncol=2); ax.grid(alpha=0.3)

    fig.suptitle(f'IIT Metrics Dashboard — {channel}', fontsize=14,
                 fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_dir / f"iit_dashboard_{channel}.png",
                dpi=150, bbox_inches='tight')
    plt.close()


def plot_mean_vs_divergence(tii_df, npz, channel, tau_sec, out_dir):
    """Scatter: mean metric value vs divergence for each dynamics metric."""
    metrics = [m for m in DYNAMICS_GROUPS if m in npz
               and f'{m}_divergence' in tii_df.columns]
    if not metrics:
        return

    n = len(metrics)
    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows))
    axes = np.atleast_2d(axes)

    for idx, m in enumerate(metrics):
        ax = axes.flat[idx]
        raw = npz[m]
        mean_vals = np.nanmean(raw, axis=0)
        div_vals = tii_df[f'{m}_divergence'].values
        stages = tii_df['stage'].values

        for stage in _present_stages(stages):
            mask = stages == stage
            col = STAGE_COLORS.get(stage, '#ccc')
            ax.scatter(mean_vals[mask], div_vals[mask], alpha=0.3, s=12,
                       c=col, label=stage)
        valid = np.isfinite(mean_vals) & np.isfinite(div_vals)
        if np.sum(valid) > 10:
            r = np.corrcoef(mean_vals[valid], div_vals[valid])[0, 1]
            ax.text(0.05, 0.95, f'r = {r:.3f}', transform=ax.transAxes,
                    fontsize=11, fontweight='bold', va='top')
        ax.set_xlabel(f'Mean {m} (bits)')
        ax.set_ylabel('Divergence')
        ax.set_title(m.replace('_', ' '))
        ax.grid(alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=7, markerscale=2)

    for idx in range(n, nrows * ncols):
        axes.flat[idx].axis('off')

    fig.suptitle(f'Mean Value vs Divergence — {channel}', fontsize=13,
                 fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_dir / f"mean_vs_divergence_{channel}.png",
                dpi=150, bbox_inches='tight')
    plt.close()


def plot_cross_channel(all_data, out_dir, chash):
    """Cross-channel comparison: TII by stage across electrodes."""
    channels = list(all_data.keys())
    if len(channels) < 2:
        return

    metrics = ['Storage', 'Transfer', 'Integrated_information']
    metrics = [m for m in metrics
               if all(f'{m}_tii' in all_data[ch]['tii_df'].columns
                      for ch in channels)]
    if not metrics:
        return

    # Get stages present across all channels
    all_stages = set()
    for ch in channels:
        all_stages.update(all_data[ch]['tii_df']['stage'].unique())
    present = [s for s in STAGE_ORDER if s in all_stages]

    n_met = len(metrics)
    fig, axes = plt.subplots(1, n_met, figsize=(6 * n_met, 5))
    if n_met == 1:
        axes = [axes]

    for ax, m in zip(axes, metrics):
        n_ch = len(channels)
        n_st = len(present)
        width = 0.8 / n_ch
        x = np.arange(n_st)

        for ci, ch in enumerate(channels):
            df = all_data[ch]['tii_df']
            means = []
            sems = []
            for stage in present:
                vals = df.loc[df['stage'] == stage, f'{m}_tii'].dropna().values
                means.append(np.mean(vals) if len(vals) else 0)
                sems.append(np.std(vals) / np.sqrt(max(len(vals), 1)))
            ax.bar(x + ci * width, means, width, yerr=sems,
                   label=ch, alpha=0.8, edgecolor='black', lw=0.5)

        ax.set_xticks(x + width * (n_ch - 1) / 2)
        ax.set_xticklabels(present)
        ax.set_ylabel('Mean TII')
        ax.set_title(m.replace('_', ' '))
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3, axis='y')
        ax.legend(fontsize=7)

    fig.suptitle('Cross-Channel TII Comparison', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_dir / f"cross_channel_comparison.png",
                dpi=150, bbox_inches='tight')
    plt.close()


def plot_band_comparison(all_band_data, channel, out_dir):
    """Compare TII across frequency bands for each metric, by stage."""
    bands = list(all_band_data.keys())
    if len(bands) < 2:
        return

    metrics = ['Storage', 'Transfer', 'Integrated_information']
    metrics = [m for m in metrics
               if all(f'{m}_tii' in all_band_data[b]['tii_df'].columns
                      for b in bands)]
    if not metrics:
        return

    all_stages = set()
    for b in bands:
        all_stages.update(all_band_data[b]['tii_df']['stage'].unique())
    present = [s for s in STAGE_ORDER if s in all_stages]
    if not present:
        return

    n_met = len(metrics)
    n_st = len(present)
    fig, axes = plt.subplots(n_st, n_met, figsize=(5 * n_met, 4 * n_st),
                             squeeze=False)

    for col, m in enumerate(metrics):
        for row, stage in enumerate(present):
            ax = axes[row, col]
            positions = np.arange(len(bands))
            data = []
            for b in bands:
                df = all_band_data[b]['tii_df']
                vals = df.loc[df['stage'] == stage, f'{m}_tii'].dropna().values
                data.append(vals if len(vals) else np.array([]))
            bp = ax.boxplot(data, positions=positions, widths=0.5,
                            patch_artist=True, showfliers=False)
            for patch, b in zip(bp['boxes'], bands):
                patch.set_facecolor(STAGE_COLORS.get(stage, '#ccc'))
                patch.set_alpha(0.6)
            ax.set_xticks(positions)
            ax.set_xticklabels(bands, fontsize=8)
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.3, axis='y')
            if col == 0:
                ax.set_ylabel(f'{stage}\nTII')
            if row == 0:
                ax.set_title(m.replace('_', ' '), fontsize=10)

    fig.suptitle(f'TII by Band × Stage — {channel}', fontsize=13,
                 fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_dir / f"band_comparison_{channel}.png",
                dpi=150, bbox_inches='tight')
    plt.close()


def plot_all_metrics_summary(tii_df, channel, out_dir):
    """Summary TII timeseries for all dynamics metrics in one figure."""
    metrics = [m for m in DYNAMICS_GROUPS if f'{m}_tii' in tii_df.columns]
    if not metrics:
        return

    time_min = tii_df['time_min'].values
    stages = tii_df['stage'].tolist()
    n = len(metrics)

    fig, axes = plt.subplots(2, n, figsize=(4 * n, 8))

    for col, m in enumerate(metrics):
        tii = tii_df[f'{m}_tii'].values

        # Row 1: TII timeseries
        ax = axes[0, col]
        add_stage_background(ax, time_min, stages)
        ax.plot(time_min, tii, lw=0.8)
        ax.set_ylim(0, 1); ax.set_ylabel('TII')
        ax.set_title(m.replace('_', ' '), fontsize=9)
        ax.grid(alpha=0.3)

        # Row 2: TII distribution
        ax = axes[1, col]
        ax.hist(tii, bins=30, edgecolor='black', alpha=0.7)
        ax.axvline(np.mean(tii), color='red', ls='--')
        ax.set_xlabel('TII'); ax.set_ylabel('Count')
        ax.grid(alpha=0.3)

    fig.suptitle(f'Dynamics Metrics Summary — {channel}', fontsize=13,
                 fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_dir / f"dynamics_summary_{channel}.png",
                dpi=150, bbox_inches='tight')
    plt.close()


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Plot TII results for sleep EEG")
    parser.add_argument('--channels', nargs='+', default=None,
                        help="Channel short names (e.g. F3 C3). Default: all found.")
    parser.add_argument('--force', action='store_true',
                        help="Regenerate existing plots")
    parser.add_argument('--hash', default=None,
                        help="Only plot results for this config hash (default: all)")
    args = parser.parse_args()

    configs = discover_configs()
    if not configs:
        print("No results found in", RESULTS_DIR)
        print("Run TII_eeg_sleep_compute.py first.")
        sys.exit(1)

    if args.hash:
        configs = [(h, p) for h, p in configs if h == args.hash]
        if not configs:
            print(f"No config with hash={args.hash} found.")
            all_hashes = [h for h, _ in discover_configs()]
            print(f"Available: {all_hashes}")
            sys.exit(1)

    for chash, params in configs:
        print(f"\n{'=' * 70}")
        print(f"CONFIG hash={chash}")
        print(f"  τ range: {params.get('TAU_SEC', ['?'])[0]} – "
              f"{params.get('TAU_SEC', ['?'])[-1]} s")
        print(f"  Window:  {params.get('WINDOW_SEC', '?')} s")
        print(f"  Bands:   {list(params['BANDS'].keys()) if params.get('BANDS') else 'broadband'}")
        print(f"{'=' * 70}")

        channels_found = discover_channels(chash, params)
        if args.channels:
            channels_found = [c for c in channels_found if c in args.channels]
        if not channels_found:
            print("  No channels found for this config")
            continue

        tau_sec = np.array(params.get('TAU_SEC', []))

        # For cross-channel plot
        all_channel_data = {}

        for channel in channels_found:
            ch_dir = RESULTS_DIR / channel
            bands = discover_bands(ch_dir, chash)
            print(f"\n  CHANNEL: {channel}  (bands: {bands})")

            all_band_data = {}

            for band in bands:
                band_dir = ch_dir / band
                plot_dir = band_dir / "plots" / chash
                plot_dir.mkdir(parents=True, exist_ok=True)

                tii_df, npz, stages = load_results(ch_dir, band, chash)
                if tii_df is None or len(tii_df) < 10:
                    print(f"    [{band}] Insufficient data — skipping")
                    continue

                # Use NPZ tau_sec (reflects adaptive trimming) over config
                if npz is not None and 'tau_sec' in npz:
                    tau_sec = npz['tau_sec']

                print(f"    [{band}] {len(tii_df)} windows, "
                      f"stages: {dict(pd.Series(stages).value_counts())}")

                ch_label = f"{channel}_{band}"
                all_band_data[band] = {'tii_df': tii_df, 'npz': npz}

                # Store first band for cross-channel
                if channel not in all_channel_data:
                    all_channel_data[channel] = {'tii_df': tii_df, 'npz': npz}

                def _skip(path):
                    """Return True if plot already exists and --force not set."""
                    return path.exists() and not args.force

                # --- Generate all plots ---
                n_skipped = 0
                n_plotted = 0

                # 1. 12-panel detail for each metric
                for m in ALL_METRIC_NAMES:
                    if f'{m}_tii' not in tii_df.columns or m not in npz:
                        continue
                    out = plot_dir / f"detail_{m}_{ch_label}.png"
                    if _skip(out):
                        n_skipped += 1
                        continue
                    plot_12_panel(tii_df, npz, ch_label, m, tau_sec, plot_dir)
                    n_plotted += 1

                # 1b. Per-stage 12-panel detail
                for m in ALL_METRIC_NAMES:
                    if f'{m}_tii' not in tii_df.columns or m not in npz:
                        continue
                    for stage in _present_stages(tii_df['stage'].values):
                        out = plot_dir / f"detail_{m}_{ch_label}_stage_{stage}.png"
                        if _skip(out):
                            n_skipped += 1
                            continue
                    plot_12_panel_per_stage(tii_df, npz, ch_label, m,
                                           tau_sec, plot_dir)
                    n_plotted += 1

                # 2. Hypnogram + TII
                out = plot_dir / f"hypnogram_tii_{ch_label}.png"
                if _skip(out):
                    n_skipped += 1
                else:
                    plot_hypnogram_tii(tii_df, ch_label, plot_dir)
                    n_plotted += 1

                # 3. MI-proportion by stage (dynamics + IIT)
                out = plot_dir / f"dynamics_tii_by_stage_{ch_label}.png"
                if _skip(out):
                    n_skipped += 1
                else:
                    plot_tii_by_stage(tii_df, ch_label, plot_dir,
                                      DYNAMICS_GROUPS, prefix='dynamics_',
                                      npz=npz)
                    n_plotted += 1
                out = plot_dir / f"iit_tii_by_stage_{ch_label}.png"
                if _skip(out):
                    n_skipped += 1
                else:
                    plot_tii_by_stage(tii_df, ch_label, plot_dir,
                                      IIT_METRICS, prefix='iit_',
                                      npz=npz)
                    n_plotted += 1

                # 3b. Raw TII by stage (dynamics + IIT)
                out = plot_dir / f"dynamics_raw_tii_tii_by_stage_{ch_label}.png"
                if _skip(out):
                    n_skipped += 1
                else:
                    plot_tii_by_stage(tii_df, ch_label, plot_dir,
                                      DYNAMICS_GROUPS,
                                      prefix='dynamics_raw_tii_')
                    n_plotted += 1
                out = plot_dir / f"iit_raw_tii_tii_by_stage_{ch_label}.png"
                if _skip(out):
                    n_skipped += 1
                else:
                    plot_tii_by_stage(tii_df, ch_label, plot_dir,
                                      IIT_METRICS,
                                      prefix='iit_raw_tii_')
                    n_plotted += 1

                # 4. TII spectrum by stage
                out = plot_dir / f"tii_spectrum_by_stage_{ch_label}.png"
                if _skip(out):
                    n_skipped += 1
                else:
                    plot_tii_spectrum_by_stage(tii_df, npz, ch_label, plot_dir)
                    n_plotted += 1

                # 5. Stage transitions
                out = plot_dir / f"stage_transitions_{ch_label}.png"
                if _skip(out):
                    n_skipped += 1
                else:
                    plot_stage_transitions(tii_df, ch_label, plot_dir)
                    n_plotted += 1

                # 6. Metric fingerprint radar
                out = plot_dir / f"metric_fingerprint_{ch_label}.png"
                if _skip(out):
                    n_skipped += 1
                else:
                    plot_metric_fingerprint_radar(tii_df, ch_label, plot_dir)
                    n_plotted += 1

                # 7. IIT dashboard
                out = plot_dir / f"iit_dashboard_{ch_label}.png"
                if _skip(out):
                    n_skipped += 1
                else:
                    plot_iit_dashboard(tii_df, npz, ch_label, tau_sec, plot_dir)
                    n_plotted += 1

                # 8. Mean vs divergence
                out = plot_dir / f"mean_vs_divergence_{ch_label}.png"
                if _skip(out):
                    n_skipped += 1
                else:
                    plot_mean_vs_divergence(tii_df, npz, ch_label, tau_sec, plot_dir)
                    n_plotted += 1

                # 9. All metrics summary
                out = plot_dir / f"dynamics_summary_{ch_label}.png"
                if _skip(out):
                    n_skipped += 1
                else:
                    plot_all_metrics_summary(tii_df, ch_label, plot_dir)
                    n_plotted += 1

                # 10. Regime comparison plots
                if _has_regime_columns(tii_df):
                    regime_plots = [
                        (f"regime_comparison_timeseries_{ch_label}.png",
                         lambda: plot_regime_comparison_timeseries(tii_df, ch_label, plot_dir)),
                        (f"regime_by_stage_{ch_label}.png",
                         lambda: plot_regime_by_stage(tii_df, ch_label, plot_dir)),
                        (f"regime_scatter_{ch_label}.png",
                         lambda: plot_regime_scatter(tii_df, ch_label, plot_dir)),
                        (f"regime_zscore_comparison_{ch_label}.png",
                         lambda: plot_regime_zscore_comparison(tii_df, ch_label, plot_dir)),
                    ]
                    for fname, fn in regime_plots:
                        if _skip(plot_dir / fname):
                            n_skipped += 1
                        else:
                            fn()
                            n_plotted += 1

                print(f"    [{band}] {n_plotted} plots generated, "
                      f"{n_skipped} cached")

            # 11. Band comparison (if multiple bands)
            if len(all_band_data) >= 2:
                band_plot_dir = ch_dir / "plots" / chash
                band_plot_dir.mkdir(parents=True, exist_ok=True)
                out = band_plot_dir / f"band_comparison_{channel}.png"
                if out.exists() and not args.force:
                    print(f"    Band comparison — cached")
                else:
                    print(f"    Band comparison ...")
                    plot_band_comparison(all_band_data, channel, band_plot_dir)

        # 12. Cross-channel comparison
        if len(all_channel_data) >= 2:
            cross_dir = RESULTS_DIR / "plots" / chash
            cross_dir.mkdir(parents=True, exist_ok=True)
            out = cross_dir / f"cross_channel_comparison.png"
            if out.exists() and not args.force:
                print(f"\n  Cross-channel comparison — cached")
            else:
                print(f"\n  Cross-channel comparison ({len(all_channel_data)} channels) ...")
                plot_cross_channel(all_channel_data, cross_dir, chash)

    print(f"\n{'=' * 70}")
    print("ALL PLOTS DONE")
    print(f"Results in {RESULTS_DIR}/")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
