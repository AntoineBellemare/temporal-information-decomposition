#!/usr/bin/env python3
"""
TII EEG Sleep — Cross-Channel Comparison Plots
================================================

Generates inter-electrode comparison figures from pre-computed TII results.
Loads data for all available channels under a given config hash and produces:

 1. TII Correlation Matrix (channel × channel per metric)
 2. Channel Divergence by Stage (paired TII differences)
 3. Raw Metric Profiles by Channel × Stage (bar charts, 2-way ANOVA)
 4. Channel Metric Radar Overlay (one radar per stage, channels overlaid)
 5. Channel Effect Size Dashboard (Cohen's d grid)
 6. Metric Variance Across τ by Channel × Stage
 7. Per-Stage Channel Ranking (bump chart)
 8. Dynamics TII Violin — all channels on one figure

Usage:
    python TII_eeg_sleep_cross_channel.py                        # all subjects + group average
    python TII_eeg_sleep_cross_channel.py --subjects sub-1 sub-3 # specific subjects
    python TII_eeg_sleep_cross_channel.py --hash abc12345        # specific hash
    python TII_eeg_sleep_cross_channel.py --force                # regenerate
"""

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import argparse
import json
import sys
import warnings
from itertools import combinations

warnings.filterwarnings('ignore')

from scipy.stats import kruskal, mannwhitneyu, pearsonr, spearmanr

# =============================================================================
# MATPLOTLIB DEFAULTS — paper-ready
# =============================================================================

plt.rcParams.update({
    'font.family':       'sans-serif',
    'font.sans-serif':   ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size':         10,
    'axes.titlesize':    11,
    'axes.labelsize':    10,
    'xtick.labelsize':   9,
    'ytick.labelsize':   9,
    'legend.fontsize':   9,
    'figure.dpi':        300,
    'savefig.dpi':       300,
    'savefig.bbox':      'tight',
    'savefig.pad_inches': 0.1,
    'axes.spines.top':   False,
    'axes.spines.right': False,
})

DPI = 300  # output resolution

# =============================================================================
# CONFIGURATION
# =============================================================================

PROJECT_DIR = Path(__file__).parent.parent.parent
RESULTS_DIR = PROJECT_DIR / "results" / "phiid" / "tii_eeg_sleep"

STAGE_ORDER = ['Wake', 'N2', 'N3', 'REM']  # N1 excluded (too few windows)
STAGE_COLORS = {
    'Wake': '#FFD700', 'N1': '#87CEEB', 'N2': '#4169E1',
    'N3': '#191970', 'REM': '#DC143C', '?': '#D3D3D3',
}

CHANNEL_COLORS = {
    'C3': '#3498DB', 'C4': '#2980B9',
    'F3': '#E67E22', 'F4': '#D35400',
    'O1': '#27AE60', 'O2': '#229954',
}

CHANNEL_MARKERS = {'C3': 'o', 'F3': 's', 'O1': '^', 'C4': 'D', 'F4': 'v', 'O2': 'p'}

# Cross-channel normalization: divide each channel's raw metrics by its
# per-window total MI (sum of 16 atoms).  This puts all channels on the
# same scale so plots show *relative* decomposition, not absolute power.
NORMALIZE_BY_TOTAL_MI = True


def _panel_label(ax, label, x=-0.08, y=1.06):
    """Add bold panel letter (a, b, c ...) to top-left of axes."""
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=13, fontweight='bold', va='top', ha='right')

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


# =============================================================================
# DISCOVERY & LOADING  (shared with TII_eeg_sleep_plot.py)
# =============================================================================

def discover_configs():
    configs = []
    for pf in sorted(RESULTS_DIR.glob("params_*.json")):
        chash = pf.stem.replace("params_", "")
        with open(pf) as f:
            params = json.load(f)
        configs.append((chash, params))
    return configs


def discover_subjects(chash):
    """Return subject IDs that have results for the given config hash."""
    subjects = []
    for d in sorted(RESULTS_DIR.iterdir()):
        if not d.is_dir() or not d.name.startswith("sub-"):
            continue
        # Check if any channel under this subject has results
        for ch_dir in d.iterdir():
            if ch_dir.is_dir() and (ch_dir / f"stage_labels_{chash}.csv").exists():
                subjects.append(d.name)
                break
    return subjects


def discover_channels(chash, subject_dir=None):
    """Discover channels with results under a subject directory."""
    base = subject_dir if subject_dir is not None else RESULTS_DIR
    channels = []
    for d in sorted(base.iterdir()):
        if not d.is_dir() or d.name.startswith(("__", "plots")):
            continue
        if (d / f"stage_labels_{chash}.csv").exists():
            channels.append(d.name)
    return channels


def discover_bands(ch_dir, chash):
    bands = []
    for d in sorted(ch_dir.iterdir()):
        if d.is_dir() and (d / f"tii_per_window_{chash}.csv").exists():
            bands.append(d.name)
    return bands


def load_results(ch_dir, band, chash):
    band_dir = ch_dir / band
    tii_csv = band_dir / f"tii_per_window_{chash}.csv"
    npz_file = band_dir / f"metrics_by_tau_{chash}.npz"
    if not tii_csv.exists():
        return None, None
    tii_df = pd.read_csv(tii_csv)
    npz = np.load(npz_file, allow_pickle=True) if npz_file.exists() else None
    above_csv = band_dir / f"tii_per_window_above_{chash}.csv"
    if above_csv.exists():
        above_df = pd.read_csv(above_csv)
        above_cols = [c for c in above_df.columns if c not in ('window', 'time_min', 'stage')]
        if above_cols:
            tii_df = tii_df.merge(above_df[['window'] + above_cols], on='window', how='left')
    return tii_df, npz


def _present_stages(stages):
    present = [s for s in STAGE_ORDER if s in set(stages)]
    return present if present else sorted(set(stages))


def _ch_color(ch):
    return CHANNEL_COLORS.get(ch, '#888888')


def _cohens_d(a, b):
    """Cohen's d (pooled SD)."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    pooled = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1))
                     / (na + nb - 2))
    if pooled == 0:
        return 0.0
    return (np.mean(a) - np.mean(b)) / pooled


# =============================================================================
# PLOT 1 — TII Correlation Matrix (channel × channel)
# =============================================================================

def plot_tii_correlation_matrix(all_data, channels, out_dir):
    """For each metric, Pearson correlation of TII timeseries between channel pairs."""
    metrics = [m for m in ALL_METRIC_NAMES
               if all(f'{m}_tii' in all_data[ch]['tii_df'].columns for ch in channels)]
    if not metrics or len(channels) < 2:
        return

    # Align on common windows
    common_windows: set = set()
    for i, ch in enumerate(channels):
        ws = set(all_data[ch]['tii_df']['window'].values)
        common_windows = ws if i == 0 else common_windows & ws
    common_win_sorted = sorted(common_windows)
    if len(common_win_sorted) < 10:
        print("    Correlation matrix — too few common windows, skipping")
        return

    n_ch = len(channels)
    n_met = len(metrics)
    ncols = min(n_met, 5)
    nrows = (n_met + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.0 * nrows))
    axes = np.atleast_2d(axes)

    for idx, m in enumerate(metrics):
        ax = axes.flat[idx]
        corr = np.full((n_ch, n_ch), np.nan)
        pvals = np.full((n_ch, n_ch), 1.0)

        # Get aligned TII arrays
        aligned = {}
        for ch in channels:
            df = all_data[ch]['tii_df']
            df_c = df[df['window'].isin(common_win_sorted)].sort_values('window')
            aligned[ch] = df_c[f'{m}_tii'].values

        for i in range(n_ch):
            for j in range(n_ch):
                a, b = aligned[channels[i]], aligned[channels[j]]
                valid = np.isfinite(a) & np.isfinite(b)
                if valid.sum() >= 10:
                    r_val, p_val = pearsonr(a[valid], b[valid])
                    corr[i, j] = r_val
                    pvals[i, j] = p_val

        # Use warm single-sided colourmap (all r ≥ 0 expected)
        vmin_r = 0 if np.nanmin(corr) >= -0.05 else -1
        cmap = 'Oranges' if vmin_r == 0 else 'RdBu_r'
        im = ax.imshow(corr, cmap=cmap, vmin=vmin_r, vmax=1)
        for i in range(n_ch):
            for j in range(n_ch):
                if np.isfinite(corr[i, j]):
                    sig = '***' if pvals[i, j] < 0.001 else '**' if pvals[i, j] < 0.01 else '*' if pvals[i, j] < 0.05 else ''
                    txt_col = 'white' if corr[i, j] > 0.65 else 'black'
                    ax.text(j, i, f'{corr[i,j]:.2f}\n{sig}', ha='center', va='center',
                            fontsize=8, fontweight='bold' if sig == '***' else 'normal',
                            color=txt_col)
        ax.set_xticks(range(n_ch))
        ax.set_xticklabels(channels)
        ax.set_yticks(range(n_ch))
        ax.set_yticklabels(channels)
        ax.set_title(m.replace('_', ' '))
        # re-enable spines for heatmap cells
        for spine in ax.spines.values():
            spine.set_visible(True)
        plt.colorbar(im, ax=ax, shrink=0.75, label='Pearson r')

    for idx in range(n_met, nrows * ncols):
        axes.flat[idx].axis('off')

    fig.suptitle(f'Cross-channel TII correlation  (n = {len(common_win_sorted)} windows)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_dir / "xchan_tii_correlation_matrix.png", dpi=DPI)
    plt.close()
    print(f"    Saved xchan_tii_correlation_matrix.png")


# =============================================================================
# PLOT 2 — Cross-channel TII divergence summary heatmap
# =============================================================================

def plot_channel_divergence_by_stage(all_data, channels, out_dir):
    """Metric-specific divergence heatmap.

    For each pair × stage cell we first compute the ΔTII for every metric,
    then subtract the cross-metric mean so that the common channel bias is
    removed.  What remains is the *metric-specific* residual — showing which
    metrics diverge more (or less) between this pair than average.
    """
    if len(channels) < 2:
        return

    from scipy.stats import wilcoxon

    pairs = list(combinations(channels, 2))
    metrics = [m for m in ALL_METRIC_NAMES
               if all(f'{m}_tii' in all_data[ch]['tii_df'].columns for ch in channels)]
    if not metrics:
        return

    # Align windows
    common_windows: set = set()
    for i, ch in enumerate(channels):
        ws = set(all_data[ch]['tii_df']['window'].values)
        common_windows = ws if i == 0 else common_windows & ws
    common_win_sorted = sorted(common_windows)
    if len(common_win_sorted) < 10:
        return

    aligned = {}
    for ch in channels:
        df = all_data[ch]['tii_df']
        aligned[ch] = df[df['window'].isin(common_win_sorted)].sort_values('window').reset_index(drop=True)

    stages = aligned[channels[0]]['stage'].values
    present = _present_stages(stages)

    n_pairs = len(pairs)
    n_met = len(metrics)
    n_st = len(present)

    # ── Compute raw ΔTII and sig for every metric × pair × stage ──────
    raw_d = np.full((n_met, n_pairs, n_st), np.nan)
    sig_matrix = np.full((n_met, n_pairs, n_st), '', dtype=object)

    for mi, m in enumerate(metrics):
        for pi, (ch_a, ch_b) in enumerate(pairs):
            for si, stage in enumerate(present):
                mask = stages == stage
                a = aligned[ch_a].loc[mask, f'{m}_tii'].values
                b = aligned[ch_b].loc[mask, f'{m}_tii'].values
                valid = np.isfinite(a) & np.isfinite(b)
                diff = a[valid] - b[valid]
                if len(diff) >= 5:
                    raw_d[mi, pi, si] = np.mean(diff)
                    try:
                        p_w = wilcoxon(diff).pvalue
                        if p_w < 0.001:
                            sig_matrix[mi, pi, si] = '***'
                        elif p_w < 0.01:
                            sig_matrix[mi, pi, si] = '**'
                        elif p_w < 0.05:
                            sig_matrix[mi, pi, si] = '*'
                    except Exception:
                        pass

    # ── Subtract cross-metric mean for each pair × stage ──────────────
    cross_met_mean = np.nanmean(raw_d, axis=0, keepdims=True)  # (1, n_pairs, n_st)
    residual_d = raw_d - cross_met_mean  # metric-specific divergence

    # ── Plot ──────────────────────────────────────────────────────────
    ncols = min(n_met, 5)
    nrows = (n_met + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(2.2 * n_st + 1.5 * ncols, 0.42 * n_pairs * nrows + 1.5),
                             squeeze=False)

    pair_labels = [f'{a} \u2212 {b}' for a, b in pairs]

    for mi, m in enumerate(metrics):
        ax = axes.flat[mi]
        d_panel = residual_d[mi]  # (n_pairs, n_st)

        vmax = np.nanmax(np.abs(d_panel)) if np.any(np.isfinite(d_panel)) else 0.1
        vmax = max(vmax, 0.005)
        im = ax.imshow(d_panel, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')

        for pi in range(n_pairs):
            for si in range(n_st):
                val = d_panel[pi, si]
                star = sig_matrix[mi, pi, si]
                if np.isfinite(val):
                    txt_col = 'white' if abs(val) > vmax * 0.6 else 'black'
                    label = f'{val:+.4f}' if abs(val) < 0.01 else (
                            f'{val:+.3f}' if abs(val) < 0.1 else f'{val:+.2f}')
                    ax.text(si, pi, f'{label}\n{star}', ha='center', va='center',
                            fontsize=7, color=txt_col)

        ax.set_xticks(range(n_st))
        ax.set_xticklabels(present, fontsize=8)
        ax.set_yticks(range(n_pairs))
        ax.set_yticklabels(pair_labels if mi % ncols == 0 else [], fontsize=8)
        ax.set_title(m.replace('_', ' '), fontweight='bold', fontsize=9)
        for spine in ax.spines.values():
            spine.set_visible(True)
        plt.colorbar(im, ax=ax, shrink=0.75, label='residual ΔTII', pad=0.02)

    for idx in range(n_met, nrows * ncols):
        axes.flat[idx].axis('off')

    fig.suptitle('Metric-specific channel divergence\n'
                 '(cross-metric mean subtracted per pair × stage)',
                 fontsize=12, fontweight='bold')
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    plt.savefig(out_dir / "xchan_divergence_by_stage.png", dpi=DPI)
    plt.close()
    print(f"    Saved xchan_divergence_by_stage.png")


# =============================================================================
# PLOT 3 — Raw Metric Profiles by Channel × Stage
# =============================================================================

def plot_raw_metric_profiles(all_data, channels, out_dir):
    """Grouped bar chart: mean raw metric per channel, faceted by metric, grouped by stage."""
    # Use NPZ raw matrices — mean across τ and windows per stage
    present_stages: list = []
    for i, ch in enumerate(channels):
        stg = all_data[ch]['tii_df']['stage'].values
        ps = _present_stages(stg)
        present_stages = ps if i == 0 else [s for s in ps if s in present_stages]
    if not present_stages:
        return

    metrics = [m for m in ALL_METRIC_NAMES
               if all(m in all_data[ch]['npz'] for ch in channels)]
    if not metrics:
        return

    n_met = len(metrics)
    ncols = min(n_met, 5)
    nrows = (n_met + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4 * nrows))
    axes = np.atleast_2d(axes)

    n_ch = len(channels)
    n_st = len(present_stages)
    width = 0.8 / n_ch

    for idx, m in enumerate(metrics):
        ax = axes.flat[idx]
        x = np.arange(n_st)

        for ci, ch in enumerate(channels):
            df = all_data[ch]['tii_df']
            npz = all_data[ch]['npz']
            raw = npz[m]  # (n_tau, n_windows)
            stages = df['stage'].values

            means = []
            sems = []
            for stage in present_stages:
                mask = stages == stage
                if mask.sum() == 0:
                    means.append(0)
                    sems.append(0)
                    continue
                # Mean across τ for each window, then mean across windows
                vals_per_window = np.nanmean(raw[:, mask], axis=0)
                valid = vals_per_window[np.isfinite(vals_per_window)]
                means.append(np.mean(valid) if len(valid) else 0)
                sems.append(np.std(valid) / np.sqrt(max(len(valid), 1)))

            ax.bar(x + ci * width, means, width, yerr=sems,
                   label=ch, color=_ch_color(ch), alpha=0.85,
                   edgecolor='white', lw=0.6, capsize=2)

        ax.set_xticks(x + width * (n_ch - 1) / 2)
        ax.set_xticklabels(present_stages)
        ax.set_ylabel('MI proportion' if NORMALIZE_BY_TOTAL_MI else 'Mean atom value (bits)')
        ax.set_title(m.replace('_', ' '))
        if not NORMALIZE_BY_TOTAL_MI:
            ax.ticklabel_format(axis='y', style='scientific', scilimits=(-2, -2))
        ax.grid(alpha=0.2, axis='y')
        if idx == 0:
            ax.legend(frameon=False)

    for idx in range(n_met, nrows * ncols):
        axes.flat[idx].axis('off')

    _title = ('MI-normalized PhiID — channel × stage' if NORMALIZE_BY_TOTAL_MI
              else 'Raw PhiID atom values — channel × stage')
    fig.suptitle(_title, fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_dir / "xchan_raw_metric_profiles.png", dpi=DPI)
    plt.close()
    print(f"    Saved xchan_raw_metric_profiles.png")


# =============================================================================
# PLOT 4 — Channel Metric Radar Overlay (one per stage)
# =============================================================================

def plot_channel_radar_overlay(all_data, channels, out_dir):
    """One radar per stage, all channels overlaid. Spokes = metrics."""
    present_stages: list = []
    for i, ch in enumerate(channels):
        stg = all_data[ch]['tii_df']['stage'].values
        ps = _present_stages(stg)
        present_stages = ps if i == 0 else [s for s in ps if s in present_stages]

    metrics = [m for m in ALL_METRIC_NAMES
               if all(f'{m}_tii' in all_data[ch]['tii_df'].columns for ch in channels)]
    if not metrics or not present_stages:
        return

    n_st = len(present_stages)
    # Force single row for ≤5 stages
    ncols = n_st
    nrows = 1
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4.5),
                             subplot_kw=dict(polar=True))
    if n_st == 1:
        axes = np.array([[axes]])
    else:
        axes = np.atleast_2d(axes)

    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # close
    labels = [m.replace('_', ' ') for m in metrics]

    for si, stage in enumerate(present_stages):
        ax = axes.flat[si]
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title(stage, fontsize=12, fontweight='bold', pad=18,
                     color=STAGE_COLORS.get(stage, 'black'))

        for ch in channels:
            df = all_data[ch]['tii_df']
            mask = df['stage'].values == stage
            vals = []
            for m in metrics:
                col = df.loc[mask, f'{m}_tii'].dropna().values
                vals.append(np.mean(col) if len(col) else 0)
            vals += vals[:1]
            mk = CHANNEL_MARKERS.get(ch, 'o')
            ax.plot(angles, vals, marker=mk, lw=2, ms=5, label=ch,
                    color=_ch_color(ch), alpha=0.85)
            ax.fill(angles, vals, alpha=0.08, color=_ch_color(ch))

        if si == 0:
            ax.legend(loc='upper right', bbox_to_anchor=(1.25, 1.15), frameon=False)

    fig.suptitle('TII fingerprint by stage — channel overlay', fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(out_dir / "xchan_radar_overlay.png", dpi=DPI)
    plt.close()
    print(f"    Saved xchan_radar_overlay.png")


# =============================================================================
# PLOT 5 — Channel Effect Profile (z-score heatmap)
# =============================================================================

def plot_effect_size_dashboard(all_data, channels, out_dir):
    """Heatmap per stage: rows = metrics, columns = channels.
    Color = z-score of that channel's mean TII relative to the cross-channel
    mean.  Shows at a glance which channels are high/low per metric per stage.
    Replaces the old 15-pair Cohen's d dashboard.
    """
    if len(channels) < 2:
        return

    common_windows: set = set()
    for i, ch in enumerate(channels):
        ws = set(all_data[ch]['tii_df']['window'].values)
        common_windows = ws if i == 0 else common_windows & ws
    common_win_sorted = sorted(common_windows)
    if len(common_win_sorted) < 10:
        return

    aligned = {}
    for ch in channels:
        df = all_data[ch]['tii_df']
        aligned[ch] = df[df['window'].isin(common_win_sorted)].sort_values('window').reset_index(drop=True)

    stages = aligned[channels[0]]['stage'].values
    present = _present_stages(stages)
    metrics = [m for m in ALL_METRIC_NAMES
               if all(f'{m}_tii' in aligned[ch].columns for ch in channels)]
    if not metrics:
        return

    n_ch = len(channels)
    n_met = len(metrics)
    n_st = len(present)

    # Compute mean TII per channel × metric × stage
    means = np.full((n_ch, n_met, n_st), np.nan)
    for ci, ch in enumerate(channels):
        for mi, m in enumerate(metrics):
            for si, stage in enumerate(present):
                mask = stages == stage
                vals = aligned[ch].loc[mask, f'{m}_tii'].dropna().values
                if len(vals) >= 3:
                    means[ci, mi, si] = np.mean(vals)

    # z-score across channels (axis=0) for each metric × stage
    z = np.full_like(means, np.nan)
    for mi in range(n_met):
        for si in range(n_st):
            col = means[:, mi, si]
            valid = np.isfinite(col)
            if valid.sum() >= 2:
                mu = np.nanmean(col)
                sd = np.nanstd(col)
                if sd > 0:
                    z[:, mi, si] = (col - mu) / sd

    # Layout: one subplot per stage, rows = metrics, columns = channels
    ncols = n_st
    fig, axes = plt.subplots(1, ncols,
                             figsize=(max(2.5 * n_ch, 4) * ncols / max(ncols, 2),
                                      0.5 * n_met + 2.5),
                             squeeze=False)

    for si, stage in enumerate(present):
        ax = axes[0, si]
        mat = z[:, :, si].T  # (n_met, n_ch)
        vabs = np.nanmax(np.abs(mat)) if np.any(np.isfinite(mat)) else 1.0
        vabs = max(vabs, 0.5)
        im = ax.imshow(mat, cmap='RdBu_r', vmin=-vabs, vmax=vabs, aspect='auto')

        for mi in range(n_met):
            for ci in range(n_ch):
                val = mat[mi, ci]
                if np.isfinite(val):
                    txt_col = 'white' if abs(val) > vabs * 0.6 else 'black'
                    ax.text(ci, mi, f'{val:+.1f}', ha='center', va='center',
                            fontsize=8, color=txt_col)

        ax.set_xticks(range(n_ch))
        ax.set_xticklabels(channels, fontsize=9, rotation=45, ha='right')
        ax.set_yticks(range(n_met))
        ax.set_yticklabels([m.replace('_', ' ') for m in metrics] if si == 0 else [],
                           fontsize=8)
        ax.set_title(stage, fontweight='bold', fontsize=11,
                     color=STAGE_COLORS.get(stage, 'black'))
        for spine in ax.spines.values():
            spine.set_visible(True)
        if si == ncols - 1:
            plt.colorbar(im, ax=ax, shrink=0.7, label='z-score (across channels)', pad=0.04)

    norm_label = " (MI proportion)" if NORMALIZE_BY_TOTAL_MI else ""
    fig.suptitle(f'Channel effect profile{norm_label}\n'
                 'z-score of mean TII across channels per metric × stage',
                 fontsize=12, fontweight='bold')
    plt.tight_layout(rect=(0, 0, 1, 0.90))
    plt.savefig(out_dir / "xchan_effect_size_dashboard.png", dpi=DPI)
    plt.close()
    print(f"    Saved xchan_effect_size_dashboard.png")


# =============================================================================
# PLOT 6 — Metric Variance Across τ by Channel × Stage
# =============================================================================

def plot_metric_tau_variance(all_data, channels, out_dir):
    """SD of raw metric across τ (temporal spread), per channel per stage."""
    present_stages: list = []
    for i, ch in enumerate(channels):
        stg = all_data[ch]['tii_df']['stage'].values
        ps = _present_stages(stg)
        present_stages = ps if i == 0 else [s for s in ps if s in present_stages]

    metrics = [m for m in ALL_METRIC_NAMES
               if all(m in all_data[ch]['npz'] for ch in channels)]
    if not metrics:
        return

    n_met = len(metrics)
    ncols = min(n_met, 5)
    nrows = (n_met + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4 * nrows))
    axes = np.atleast_2d(axes)

    n_ch = len(channels)
    n_st = len(present_stages)
    width = 0.8 / n_ch

    for idx, m in enumerate(metrics):
        ax = axes.flat[idx]
        x = np.arange(n_st)

        for ci, ch in enumerate(channels):
            df = all_data[ch]['tii_df']
            npz = all_data[ch]['npz']
            raw = npz[m]  # (n_tau, n_windows)
            stages = df['stage'].values

            means = []
            sems = []
            for stage in present_stages:
                mask = stages == stage
                if mask.sum() == 0:
                    means.append(0)
                    sems.append(0)
                    continue
                # SD across τ for each window, then mean across windows
                sd_per_window = np.nanstd(raw[:, mask], axis=0)
                valid = sd_per_window[np.isfinite(sd_per_window)]
                means.append(np.mean(valid) if len(valid) else 0)
                sems.append(np.std(valid) / np.sqrt(max(len(valid), 1)))

            ax.bar(x + ci * width, means, width, yerr=sems,
                   label=ch, color=_ch_color(ch), alpha=0.85,
                   edgecolor='white', lw=0.6, capsize=2)

        ax.set_xticks(x + width * (n_ch - 1) / 2)
        ax.set_xticklabels(present_stages)
        ax.set_ylabel('SD across $\\tau$')
        ax.set_title(m.replace('_', ' '))
        ax.ticklabel_format(axis='y', style='scientific', scilimits=(-2, -2))
        ax.grid(alpha=0.2, axis='y')
        if idx == 0:
            ax.legend(frameon=False)

    for idx in range(n_met, nrows * ncols):
        axes.flat[idx].axis('off')

    fig.suptitle('Temporal-scale variability of PhiID atoms — channel $\\times$ stage',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_dir / "xchan_metric_tau_variance.png", dpi=DPI)
    plt.close()
    print(f"    Saved xchan_metric_tau_variance.png")


# =============================================================================
# PLOT 7 — Per-Stage Channel Ranking (bump chart)
# =============================================================================

def plot_channel_ranking(all_data, channels, out_dir):
    """Bump chart: for each metric, rank channels by mean TII per stage."""
    metrics = [m for m in ALL_METRIC_NAMES
               if all(f'{m}_tii' in all_data[ch]['tii_df'].columns for ch in channels)]
    if not metrics or len(channels) < 2:
        return

    present_stages = None
    for ch in channels:
        ps = _present_stages(all_data[ch]['tii_df']['stage'].values)
        present_stages = ps if present_stages is None else [s for s in ps if s in present_stages]
    if not present_stages:
        return

    n_met = len(metrics)
    ncols = min(n_met, 5)
    nrows = (n_met + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.5 * nrows))
    axes = np.atleast_2d(axes)

    n_ch = len(channels)
    n_st = len(present_stages)

    for idx, m in enumerate(metrics):
        ax = axes.flat[idx]

        # Compute mean TII per channel per stage
        means = np.zeros((n_ch, n_st))
        for ci, ch in enumerate(channels):
            df = all_data[ch]['tii_df']
            stages = df['stage'].values
            for si, stage in enumerate(present_stages):
                vals = df.loc[stages == stage, f'{m}_tii'].dropna().values
                means[ci, si] = np.mean(vals) if len(vals) else np.nan

        # Rank (1 = highest TII)
        ranks = np.zeros_like(means)
        for si in range(n_st):
            col = means[:, si]
            valid_mask = np.isfinite(col)
            if valid_mask.sum() > 0:
                order = np.argsort(-col[valid_mask])
                r = np.zeros(valid_mask.sum())
                r[order] = np.arange(1, valid_mask.sum() + 1)
                ranks[valid_mask, si] = r
                ranks[~valid_mask, si] = np.nan

        x = np.arange(n_st)
        for ci, ch in enumerate(channels):
            mk = CHANNEL_MARKERS.get(ch, 'o')
            ax.plot(x, ranks[ci], marker=mk, lw=2.5, ms=9, label=ch,
                    color=_ch_color(ch), alpha=0.85, zorder=3)

        ax.set_xticks(x)
        ax.set_xticklabels(present_stages)
        ax.set_ylabel('Rank')
        ax.set_ylim(n_ch + 0.5, 0.5)
        ax.set_yticks(range(1, n_ch + 1))
        ax.set_yticklabels([f'#{r}' for r in range(1, n_ch + 1)])
        ax.set_title(m.replace('_', ' '))
        ax.grid(alpha=0.15, zorder=0)
        if idx == 0:
            ax.legend(frameon=False, loc='best')

    for idx in range(n_met, nrows * ncols):
        axes.flat[idx].axis('off')

    fig.suptitle('Channel ranking by stage  (1 = highest TII)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_dir / "xchan_ranking_bump.png", dpi=DPI)
    plt.close()
    print(f"    Saved xchan_ranking_bump.png")


# =============================================================================
# PLOT 8 — Dynamics TII Violin — All Channels on One Figure
# =============================================================================

def plot_dynamics_tii_all_channels(all_data, channels, out_dir,
                                   metric_groups=None, prefix='dynamics'):
    """Violin + box of TII by stage, one column per channel, one row per metric."""
    if metric_groups is None:
        metric_groups = DYNAMICS_GROUPS
    metrics = [m for m in metric_groups
               if all(f'{m}_tii' in all_data[ch]['tii_df'].columns for ch in channels)]
    if not metrics:
        return

    present_stages: list = []
    for i, ch in enumerate(channels):
        ps = _present_stages(all_data[ch]['tii_df']['stage'].values)
        present_stages = ps if i == 0 else [s for s in ps if s in present_stages]
    if not present_stages:
        return

    n_met = len(metrics)
    n_ch = len(channels)
    fig, axes = plt.subplots(n_met, n_ch, figsize=(4.2 * n_ch, 3.0 * n_met),
                             squeeze=False)

    for mi, m in enumerate(metrics):
        for ci, ch in enumerate(channels):
            ax = axes[mi, ci]
            df = all_data[ch]['tii_df']
            stages = df['stage'].values
            data = []
            labels = []
            for s in present_stages:
                vals = df.loc[stages == s, f'{m}_tii'].dropna().values
                data.append(vals)
                labels.append(f'{s}\n(n={len(vals)})')

            colors = [STAGE_COLORS.get(s, '#ccc') for s in present_stages]
            nonempty_idx = [i for i, d in enumerate(data) if len(d) > 0]
            nonempty_d = [data[i] for i in nonempty_idx]
            nonempty_c = [colors[i] for i in nonempty_idx]
            if nonempty_d:
                vp = ax.violinplot(nonempty_d, positions=nonempty_idx, showmedians=True)
                for body, col in zip(vp['bodies'], nonempty_c):
                    body.set_facecolor(col)
                    body.set_alpha(0.4)
                for partname in ('cbars', 'cmins', 'cmaxes', 'cmedians'):
                    vp[partname].set_linewidth(0.8)
                bp = ax.boxplot(nonempty_d, positions=nonempty_idx,
                                widths=0.25, patch_artist=True, showfliers=False)
                for patch, col in zip(bp['boxes'], nonempty_c):
                    patch.set_facecolor(col)
                    patch.set_alpha(0.65)
                for element in ['whiskers', 'caps']:
                    for line in bp[element]:
                        line.set_linewidth(0.8)

            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, fontsize=8)
            ax.set_ylim(0, 1.05)
            ax.grid(alpha=0.15, axis='y')

            # KW + effect size — compact annotation
            valid = [d for d in data if len(d) >= 3]
            if len(valid) >= 2:
                try:
                    stat, p = kruskal(*valid)
                    N = sum(len(d) for d in valid)
                    k = len(valid)
                    eps2 = max(0, (stat - k + 1) / (N - k))
                    sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
                    # Put stats in top-right corner of panel, not title
                    ax.text(0.97, 0.97, f'{sig}  $\\varepsilon^2$={eps2:.2f}',
                            transform=ax.transAxes, fontsize=8, ha='right', va='top',
                            bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7, lw=0.5))
                except Exception:
                    pass

            # Title: channel on top row only, metric on left column only
            if mi == 0:
                ax.set_title(ch, fontweight='bold')
            if ci == 0:
                ax.set_ylabel(m.replace('_', ' '), fontsize=10)
            else:
                ax.set_ylabel('')

    label = prefix.replace('_', ' ').title()
    fig.suptitle(f'{label} TII by stage — all channels', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_dir / f"xchan_{prefix}_tii_violins.png", dpi=DPI)
    plt.close()
    print(f"    Saved xchan_{prefix}_tii_violins.png")


# =============================================================================
# PLOT 9 — Grouped violins: channels side-by-side within each stage
# =============================================================================

def plot_grouped_violins(all_data, channels, out_dir, metric_groups=None,
                         prefix='grouped'):
    """
    One subplot per metric.  X-axis = stages, within each stage the channels
    appear as side-by-side thin violins coloured by channel.
    """
    if metric_groups is None:
        metric_groups = {m: None for m in ALL_METRIC_NAMES}
    metrics = [m for m in metric_groups
               if all(f'{m}_tii' in all_data[ch]['tii_df'].columns for ch in channels)]
    if not metrics:
        return

    present_stages: list = []
    for i, ch in enumerate(channels):
        ps = _present_stages(all_data[ch]['tii_df']['stage'].values)
        present_stages = ps if i == 0 else [s for s in ps if s in present_stages]
    if not present_stages:
        return

    n_met = len(metrics)
    n_ch = len(channels)
    n_st = len(present_stages)
    ncols = min(n_met, 5)
    nrows = (n_met + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.8 * nrows))
    axes = np.atleast_2d(axes)

    vw = 0.7 / n_ch  # violin width per channel
    offsets = np.linspace(-(n_ch - 1) / 2 * vw, (n_ch - 1) / 2 * vw, n_ch)

    for idx, m in enumerate(metrics):
        ax = axes.flat[idx]

        for ci, ch in enumerate(channels):
            df = all_data[ch]['tii_df']
            stages = df['stage'].values
            for si, stage in enumerate(present_stages):
                vals = df.loc[stages == stage, f'{m}_tii'].dropna().values
                if len(vals) < 3:
                    continue
                pos = si + offsets[ci]
                vp = ax.violinplot([vals], positions=[pos], widths=vw * 0.92,
                                   showmedians=False, showextrema=False)
                for body in vp['bodies']:
                    body.set_facecolor(_ch_color(ch))
                    body.set_alpha(0.45)
                    body.set_edgecolor(_ch_color(ch))
                    body.set_linewidth(0.6)
                # Overlay a thin box
                bp = ax.boxplot([vals], positions=[pos], widths=vw * 0.45,
                                patch_artist=True, showfliers=False,
                                medianprops=dict(color='black', lw=1.2),
                                whiskerprops=dict(lw=0.7),
                                capprops=dict(lw=0.7))
                bp['boxes'][0].set_facecolor(_ch_color(ch))
                bp['boxes'][0].set_alpha(0.6)
                bp['boxes'][0].set_edgecolor('black')
                bp['boxes'][0].set_linewidth(0.5)

        # Stage separators
        for si in range(1, n_st):
            ax.axvline(si - 0.5, color='grey', lw=0.4, ls=':', alpha=0.5)

        ax.set_xticks(range(n_st))
        ax.set_xticklabels(present_stages)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel('TII')
        ax.set_title(m.replace('_', ' '))
        ax.grid(alpha=0.15, axis='y')

        # KW across channels (pooled across stages)
        channel_pools = []
        for ch in channels:
            df = all_data[ch]['tii_df']
            channel_pools.append(df[f'{m}_tii'].dropna().values)
        valid_pools = [p for p in channel_pools if len(p) >= 3]
        if len(valid_pools) >= 2:
            try:
                stat, p = kruskal(*valid_pools)
                sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
                ax.text(0.97, 0.97, f'ch: {sig}', transform=ax.transAxes,
                        fontsize=8, ha='right', va='top',
                        bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7, lw=0.5))
            except Exception:
                pass

        # Legend on first panel only
        if idx == 0:
            from matplotlib.patches import Patch
            handles = [Patch(facecolor=_ch_color(ch), edgecolor='black',
                             lw=0.5, alpha=0.7, label=ch) for ch in channels]
            ax.legend(handles=handles, frameon=False, loc='lower left', fontsize=8)

    for idx in range(n_met, nrows * ncols):
        axes.flat[idx].axis('off')

    label = prefix.replace('_', ' ').title()
    fig.suptitle(f'{label} TII — channels compared within each stage',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_dir / f"xchan_{prefix}_grouped_violins.png", dpi=DPI)
    plt.close()
    print(f"    Saved xchan_{prefix}_grouped_violins.png")


# =============================================================================
# PLOT 10 — Channel profile lines (mean TII ± SEM across stages)
# =============================================================================

def plot_channel_profiles(all_data, channels, out_dir, metric_groups=None,
                          prefix='profile'):
    """
    One subplot per metric.  X-axis = stages, one line per channel showing
    mean TII ± SEM.  Clean connected-dot style.
    """
    if metric_groups is None:
        metric_groups = {m: None for m in ALL_METRIC_NAMES}
    metrics = [m for m in metric_groups
               if all(f'{m}_tii' in all_data[ch]['tii_df'].columns for ch in channels)]
    if not metrics:
        return

    present_stages: list = []
    for i, ch in enumerate(channels):
        ps = _present_stages(all_data[ch]['tii_df']['stage'].values)
        present_stages = ps if i == 0 else [s for s in ps if s in present_stages]
    if not present_stages:
        return

    n_met = len(metrics)
    n_st = len(present_stages)
    ncols = min(n_met, 5)
    nrows = (n_met + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.5 * nrows))
    axes = np.atleast_2d(axes)

    x = np.arange(n_st)

    for idx, m in enumerate(metrics):
        ax = axes.flat[idx]

        for ch in channels:
            df = all_data[ch]['tii_df']
            stages = df['stage'].values
            means = []
            sems = []
            for stage in present_stages:
                vals = df.loc[stages == stage, f'{m}_tii'].dropna().values
                means.append(np.mean(vals) if len(vals) else np.nan)
                sems.append(np.std(vals) / np.sqrt(max(len(vals), 1)) if len(vals) else 0)

            mk = CHANNEL_MARKERS.get(ch, 'o')
            ax.errorbar(x, means, yerr=sems, marker=mk, lw=2, ms=7,
                        capsize=3, capthick=1.2, label=ch,
                        color=_ch_color(ch), alpha=0.85, zorder=3)

        ax.set_xticks(x)
        ax.set_xticklabels(present_stages)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel('Mean TII')
        ax.set_title(m.replace('_', ' '))
        ax.grid(alpha=0.15, axis='y')
        if idx == 0:
            ax.legend(frameon=False, fontsize=8)

    for idx in range(n_met, nrows * ncols):
        axes.flat[idx].axis('off')

    label = prefix.replace('_', ' ').title()
    fig.suptitle(f'{label} — mean TII across stages by channel',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_dir / f"xchan_{prefix}_lines.png", dpi=DPI)
    plt.close()
    print(f"    Saved xchan_{prefix}_lines.png")


# =============================================================================
# PLOT 11 — Mean TII heatmap (compact overview)
# =============================================================================

def plot_tii_heatmap(all_data, channels, out_dir):
    """
    Single heatmap: rows = metrics, columns = channel × stage.
    Cell colour = mean TII.  Gives a compact bird's-eye view.
    """
    present_stages: list = []
    for i, ch in enumerate(channels):
        ps = _present_stages(all_data[ch]['tii_df']['stage'].values)
        present_stages = ps if i == 0 else [s for s in ps if s in present_stages]
    if not present_stages:
        return

    metrics = [m for m in ALL_METRIC_NAMES
               if all(f'{m}_tii' in all_data[ch]['tii_df'].columns for ch in channels)]
    if not metrics:
        return

    n_met = len(metrics)
    n_ch = len(channels)
    n_st = len(present_stages)
    n_cols = n_ch * n_st

    matrix = np.full((n_met, n_cols), np.nan)
    col_labels = []
    for si, stage in enumerate(present_stages):
        for ci, ch in enumerate(channels):
            col_idx = si * n_ch + ci
            col_labels.append(f'{ch}\n{stage}')
            df = all_data[ch]['tii_df']
            stages_arr = df['stage'].values
            for mi, m in enumerate(metrics):
                vals = df.loc[stages_arr == stage, f'{m}_tii'].dropna().values
                matrix[mi, col_idx] = np.mean(vals) if len(vals) else np.nan

    fig, ax = plt.subplots(figsize=(max(8, 1.1 * n_cols), max(5, 0.45 * n_met)))
    im = ax.imshow(matrix, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)

    # Annotate cells
    for mi in range(n_met):
        for ci in range(n_cols):
            val = matrix[mi, ci]
            if np.isfinite(val):
                txt_col = 'white' if val > 0.75 else 'black'
                ax.text(ci, mi, f'{val:.2f}', ha='center', va='center',
                        fontsize=8, color=txt_col, fontweight='bold' if val > 0.85 else 'normal')

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(col_labels, fontsize=8, rotation=0)
    ax.set_yticks(range(n_met))
    ax.set_yticklabels([m.replace('_', ' ') for m in metrics])
    for spine in ax.spines.values():
        spine.set_visible(True)

    # Stage group separators
    for si in range(1, n_st):
        ax.axvline(si * n_ch - 0.5, color='white', lw=2)

    cb = plt.colorbar(im, ax=ax, shrink=0.8, label='Mean TII', pad=0.02)
    cb.ax.tick_params(labelsize=8)

    fig.suptitle('Mean TII overview — channel $\\times$ stage', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_dir / "xchan_tii_heatmap.png", dpi=DPI)
    plt.close()
    print(f"    Saved xchan_tii_heatmap.png")


# =============================================================================
# PLOT 12 — Metric ranking within each channel × stage (bump chart)
# =============================================================================

METRIC_COLORS = {
    'Storage':               '#e6194b',
    'Copy':                  '#f58231',
    'Transfer':              '#ffe119',
    'Erasure':               '#3cb44b',
    'Upward_causation':      '#42d4f4',
    'Downward_causation':    '#4363d8',
    'Information_storage':   '#911eb4',
    'Transfer_entropy':      '#f032e6',
    'Causal_density':        '#a9a9a9',
    'Integrated_information': '#000075',
}

METRIC_SHORT = {
    'Storage': 'Stor', 'Copy': 'Copy', 'Transfer': 'Tran',
    'Erasure': 'Eras', 'Upward_causation': 'Up.C',
    'Downward_causation': 'Dn.C', 'Information_storage': 'I.St',
    'Transfer_entropy': 'TE', 'Causal_density': 'CD',
    'Integrated_information': 'Φ',
}


def plot_metric_ranking_per_channel(all_data, channels, out_dir):
    """
    One subplot per channel.  Lines = metrics, x = stages.
    y = rank (1 = highest mean TII).  Shows how the internal metric
    hierarchy reshuffles across sleep stages per electrode.
    """
    metrics = [m for m in ALL_METRIC_NAMES
               if all(f'{m}_tii' in all_data[ch]['tii_df'].columns for ch in channels)]
    if not metrics:
        return

    present_stages: list = []
    for i, ch in enumerate(channels):
        ps = _present_stages(all_data[ch]['tii_df']['stage'].values)
        present_stages = ps if i == 0 else [s for s in ps if s in present_stages]
    if not present_stages:
        return

    n_ch = len(channels)
    n_met = len(metrics)
    n_st = len(present_stages)

    fig, axes = plt.subplots(1, n_ch, figsize=(5.5 * n_ch, 5), squeeze=False)
    x = np.arange(n_st)

    for ci, ch in enumerate(channels):
        ax = axes[0, ci]
        df = all_data[ch]['tii_df']
        stages_arr = df['stage'].values

        # Compute mean TII per metric × stage
        means = np.zeros((n_met, n_st))
        for mi, m in enumerate(metrics):
            for si, stage in enumerate(present_stages):
                vals = df.loc[stages_arr == stage, f'{m}_tii'].dropna().values
                means[mi, si] = np.mean(vals) if len(vals) else np.nan

        # Rank within each stage (1 = highest)
        ranks = np.full_like(means, np.nan)
        for si in range(n_st):
            col = means[:, si]
            valid = np.isfinite(col)
            if valid.sum() > 0:
                order = np.argsort(-col[valid])
                r = np.empty(valid.sum())
                r[order] = np.arange(1, valid.sum() + 1)
                ranks[valid, si] = r

        for mi, m in enumerate(metrics):
            col = METRIC_COLORS.get(m, '#888')
            short = METRIC_SHORT.get(m, m[:4])
            ax.plot(x, ranks[mi], 'o-', lw=2, ms=6, color=col,
                    alpha=0.85, label=f'{short}', zorder=3)
            # Label at right end
            if np.isfinite(ranks[mi, -1]):
                ax.text(x[-1] + 0.12, ranks[mi, -1], short,
                        fontsize=7.5, va='center', color=col, fontweight='bold')

        ax.set_xticks(x)
        ax.set_xticklabels(present_stages)
        ax.set_ylim(n_met + 0.8, 0.2)
        ax.set_yticks(range(1, n_met + 1))
        ax.set_yticklabels([f'#{r}' for r in range(1, n_met + 1)])
        ax.set_ylabel('Rank (1 = highest TII)')
        ax.set_title(ch, fontweight='bold', fontsize=12)
        ax.grid(alpha=0.12, zorder=0)

        # Stage background shading
        for si, stage in enumerate(present_stages):
            ax.axvspan(si - 0.4, si + 0.4, alpha=0.06,
                       color=STAGE_COLORS.get(stage, '#eee'), zorder=0)

    # Shared legend below
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, [m.replace('_', ' ') for m in metrics],
               loc='lower center', ncol=min(5, n_met), fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, -0.02))

    fig.suptitle('Metric ranking within each electrode across stages',
                 fontsize=13, fontweight='bold')
    plt.tight_layout(rect=(0, 0.06, 1, 0.97))
    plt.savefig(out_dir / "xchan_metric_ranking_per_channel.png", dpi=DPI)
    plt.close()
    print(f"    Saved xchan_metric_ranking_per_channel.png")


# =============================================================================
# PLOT 13 — Raw metric ranking within each channel × stage (bump chart)
# =============================================================================

def plot_raw_metric_ranking_per_channel(all_data, channels, out_dir):
    """
    Same layout as plot 12 but ranks are based on mean *raw atom values*
    (mean across τ and windows) instead of TII.
    """
    metrics = [m for m in ALL_METRIC_NAMES
               if all(m in all_data[ch]['npz'] for ch in channels)]
    if not metrics:
        return

    present_stages: list = []
    for i, ch in enumerate(channels):
        ps = _present_stages(all_data[ch]['tii_df']['stage'].values)
        present_stages = ps if i == 0 else [s for s in ps if s in present_stages]
    if not present_stages:
        return

    n_ch = len(channels)
    n_met = len(metrics)
    n_st = len(present_stages)

    fig, axes = plt.subplots(1, n_ch, figsize=(5.5 * n_ch, 5), squeeze=False)
    x = np.arange(n_st)

    for ci, ch in enumerate(channels):
        ax = axes[0, ci]
        df = all_data[ch]['tii_df']
        npz = all_data[ch]['npz']
        stages_arr = df['stage'].values

        # Compute mean raw value per metric × stage
        means = np.zeros((n_met, n_st))
        for mi, m in enumerate(metrics):
            raw = npz[m]  # (n_tau, n_windows)
            for si, stage in enumerate(present_stages):
                mask = stages_arr == stage
                if mask.sum() == 0:
                    means[mi, si] = np.nan
                    continue
                # Mean across τ for each window, then mean across windows
                vals_per_window = np.nanmean(raw[:, mask], axis=0)
                valid = vals_per_window[np.isfinite(vals_per_window)]
                means[mi, si] = np.mean(valid) if len(valid) else np.nan

        # Rank within each stage (1 = highest raw value)
        ranks = np.full_like(means, np.nan)
        for si in range(n_st):
            col = means[:, si]
            valid = np.isfinite(col)
            if valid.sum() > 0:
                order = np.argsort(-col[valid])
                r = np.empty(valid.sum())
                r[order] = np.arange(1, valid.sum() + 1)
                ranks[valid, si] = r

        for mi, m in enumerate(metrics):
            col = METRIC_COLORS.get(m, '#888')
            short = METRIC_SHORT.get(m, m[:4])
            ax.plot(x, ranks[mi], 'o-', lw=2, ms=6, color=col,
                    alpha=0.85, label=f'{short}', zorder=3)
            # Label at right end
            if np.isfinite(ranks[mi, -1]):
                ax.text(x[-1] + 0.12, ranks[mi, -1], short,
                        fontsize=7.5, va='center', color=col, fontweight='bold')

        ax.set_xticks(x)
        ax.set_xticklabels(present_stages)
        ax.set_ylim(n_met + 0.8, 0.2)
        ax.set_yticks(range(1, n_met + 1))
        ax.set_yticklabels([f'#{r}' for r in range(1, n_met + 1)])
        ax.set_ylabel('Rank (1 = highest raw value)')
        ax.set_title(ch, fontweight='bold', fontsize=12)
        ax.grid(alpha=0.12, zorder=0)

        # Stage background shading
        for si, stage in enumerate(present_stages):
            ax.axvspan(si - 0.4, si + 0.4, alpha=0.06,
                       color=STAGE_COLORS.get(stage, '#eee'), zorder=0)

    # Shared legend below
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, [m.replace('_', ' ') for m in metrics],
               loc='lower center', ncol=min(5, n_met), fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, -0.02))

    fig.suptitle('Raw atom ranking within each electrode across stages',
                 fontsize=13, fontweight='bold')
    plt.tight_layout(rect=(0, 0.06, 1, 0.97))
    plt.savefig(out_dir / "xchan_raw_metric_ranking_per_channel.png", dpi=DPI)
    plt.close()
    print(f"    Saved xchan_raw_metric_ranking_per_channel.png")


# =============================================================================
# PLOT 14 — Cross-τ coupling comparison across electrodes
# =============================================================================

def _per_stage_tau_corr(npz, metric, stage):
    """Compute τ×τ Pearson-r matrix using only windows belonging to *stage*.

    Parameters
    ----------
    npz : NpzFile  – must contain ``metric`` (n_tau × n_windows) and ``stages``
    metric : str   – key inside npz for the raw matrix
    stage : str    – e.g. 'Wake', 'N2', …

    Returns
    -------
    corr : ndarray (n_tau, n_tau) or None if insufficient data
    """
    raw = npz[metric]                       # (n_tau, n_windows)
    stages = npz['stages']
    mask = stages == stage
    sub = raw[:, mask]                       # (n_tau, n_stage_windows)

    # Drop τ rows that are entirely NaN
    valid_rows = ~np.all(np.isnan(sub), axis=1)
    if valid_rows.sum() < 2:
        return None

    n_tau = raw.shape[0]
    corr = np.full((n_tau, n_tau), np.nan)
    for i in range(n_tau):
        for j in range(i, n_tau):
            ok = np.isfinite(sub[i]) & np.isfinite(sub[j])
            if ok.sum() >= 5:
                r, _ = pearsonr(sub[i, ok], sub[j, ok])
                corr[i, j] = corr[j, i] = r
            elif i == j:
                corr[i, j] = 1.0
    return corr


def plot_cross_tau_coupling_comparison(all_data, channels, out_dir):
    """Side-by-side τ×τ coupling heatmaps: one row per metric, columns = channels,
    with a final column showing the max absolute difference across channel pairs.

    Recomputes per-stage correlations from the raw τ-window matrices so that
    coupling structure can be compared across sleep stages AND electrodes.
    """

    # Metrics available in all channels' NPZ
    metrics = [m for m in ALL_METRIC_NAMES
               if all(m in all_data[ch]['npz'] for ch in channels)]
    if not metrics:
        return

    tau_sec = all_data[channels[0]]['npz']['tau_sec']
    tau_labels = [f"{int(t)}s" for t in tau_sec]
    n_tau = len(tau_sec)

    # Collect stages present in all channels
    present_stages = None
    for ch in channels:
        st = _present_stages(all_data[ch]['tii_df']['stage'])
        present_stages = st if present_stages is None else [s for s in st if s in present_stages]
    if not present_stages:
        return

    n_ch = len(channels)

    for stage in present_stages:
        n_met = len(metrics)
        n_cols = n_ch + 1          # channels + max-diff column
        fig, axes = plt.subplots(n_met, n_cols,
                                 figsize=(3.4 * n_cols, 3.0 * n_met),
                                 squeeze=False)

        for mi, metric in enumerate(metrics):
            corrs = {}
            for ci, ch in enumerate(channels):
                # Use raw (unnormalized) data — MI proportions crush variance
                npz = all_data[ch].get('npz_raw') or all_data[ch]['npz']
                corr = _per_stage_tau_corr(npz, metric, stage)
                corrs[ch] = corr

                ax = axes[mi, ci]
                if corr is not None:
                    im = ax.imshow(corr, vmin=-1, vmax=1, cmap='RdBu_r',
                                   aspect='equal', origin='lower')
                    ax.set_xticks(range(n_tau))
                    ax.set_yticks(range(n_tau))
                    ax.set_xticklabels(tau_labels, fontsize=6, rotation=45)
                    ax.set_yticklabels(tau_labels, fontsize=6)
                else:
                    ax.text(0.5, 0.5, 'n/a', transform=ax.transAxes,
                            ha='center', va='center', fontsize=10, color='grey')

                if mi == 0:
                    ax.set_title(ch, fontweight='bold', fontsize=11)
                if ci == 0:
                    ax.set_ylabel(metric.replace('_', ' '), fontsize=9,
                                  fontweight='bold')

            # Max absolute difference column
            ax_diff = axes[mi, n_ch]
            valid_corrs = [corrs[ch] for ch in channels if corrs[ch] is not None]
            if len(valid_corrs) >= 2:
                diffs = []
                for a, b in combinations(valid_corrs, 2):
                    diffs.append(np.abs(a - b))
                max_diff = np.nanmax(np.stack(diffs), axis=0)
                im_d = ax_diff.imshow(max_diff, vmin=0, vmax=1, cmap='magma',
                                       aspect='equal', origin='lower')
                ax_diff.set_xticks(range(n_tau))
                ax_diff.set_yticks(range(n_tau))
                ax_diff.set_xticklabels(tau_labels, fontsize=6, rotation=45)
                ax_diff.set_yticklabels(tau_labels, fontsize=6)
            else:
                ax_diff.text(0.5, 0.5, 'n/a', transform=ax_diff.transAxes,
                             ha='center', va='center', fontsize=10, color='grey')
            if mi == 0:
                ax_diff.set_title('Max |Δr|', fontweight='bold', fontsize=11)

        # Colorbars
        fig.subplots_adjust(right=0.88)
        cbar_ax1 = fig.add_axes([0.90, 0.55, 0.015, 0.35])
        fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-1, 1),
                     cmap='RdBu_r'), cax=cbar_ax1, label='Pearson r')

        cbar_ax2 = fig.add_axes([0.90, 0.10, 0.015, 0.35])
        fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1),
                     cmap='magma'), cax=cbar_ax2, label='|Δr|')

        stage_color = STAGE_COLORS.get(stage, '#888')
        fig.suptitle(f'Cross-τ coupling — {stage}',
                     fontsize=14, fontweight='bold', color=stage_color)
        plt.savefig(out_dir / f"xchan_cross_tau_coupling_{stage}.png", dpi=DPI)
        plt.close()
        print(f"    Saved xchan_cross_tau_coupling_{stage}.png")


# =============================================================================
# ATOM NAMES and colours for 16 individual PhiID atoms
# =============================================================================

ATOM_NAMES = ['rtr', 'rtx', 'rty', 'rts', 'xtr', 'xtx', 'xty', 'xts',
              'ytr', 'ytx', 'yty', 'yts', 'str', 'stx', 'sty', 'sts']

# 16 distinct colours (tab20-ish, easily distinguishable)
_TAB16 = [
    '#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231', '#911eb4',
    '#42d4f4', '#f032e6', '#bfef45', '#fabed4', '#469990', '#dcbeff',
    '#9a6324', '#800000', '#aaffc3', '#000075',
]
ATOM_COLORS = {a: _TAB16[i] for i, a in enumerate(ATOM_NAMES)}


# =============================================================================
# PLOT 15 — Atom-level TII ranking per channel × stage (bump chart)
# =============================================================================

def plot_atom_tii_ranking_per_channel(all_data, channels, out_dir):
    """
    One subplot per channel.  Lines = 16 individual PhiID atoms.
    x = stages, y = rank (1 = highest mean TII).
    """
    # Check which atom keys are available (stored as atom_rtr etc.)
    atoms = [a for a in ATOM_NAMES
             if all(f'atom_{a}_tii' in all_data[ch]['tii_df'].columns
                    for ch in channels)]
    if len(atoms) < 4:
        print("    (atom TII ranking: not enough atom columns — skipping)")
        return

    present_stages: list = []
    for i, ch in enumerate(channels):
        ps = _present_stages(all_data[ch]['tii_df']['stage'].values)
        present_stages = ps if i == 0 else [s for s in ps if s in present_stages]
    if not present_stages:
        return

    n_ch = len(channels)
    n_atoms = len(atoms)
    n_st = len(present_stages)

    fig, axes = plt.subplots(1, n_ch, figsize=(5.5 * n_ch, 6), squeeze=False)
    x = np.arange(n_st)

    for ci, ch in enumerate(channels):
        ax = axes[0, ci]
        df = all_data[ch]['tii_df']
        stages_arr = df['stage'].values

        means = np.zeros((n_atoms, n_st))
        for ai, a in enumerate(atoms):
            for si, stage in enumerate(present_stages):
                vals = df.loc[stages_arr == stage, f'atom_{a}_tii'].dropna().values
                means[ai, si] = np.mean(vals) if len(vals) else np.nan

        ranks = np.full_like(means, np.nan)
        for si in range(n_st):
            col = means[:, si]
            valid = np.isfinite(col)
            if valid.sum() > 0:
                order = np.argsort(-col[valid])
                r = np.empty(valid.sum())
                r[order] = np.arange(1, valid.sum() + 1)
                ranks[valid, si] = r

        for ai, a in enumerate(atoms):
            col = ATOM_COLORS.get(a, '#888')
            ax.plot(x, ranks[ai], 'o-', lw=1.6, ms=5, color=col,
                    alpha=0.85, label=a, zorder=3)
            if np.isfinite(ranks[ai, -1]):
                ax.text(x[-1] + 0.12, ranks[ai, -1], a,
                        fontsize=6.5, va='center', color=col, fontweight='bold')

        ax.set_xticks(x)
        ax.set_xticklabels(present_stages)
        ax.set_ylim(n_atoms + 0.8, 0.2)
        ax.set_yticks(range(1, n_atoms + 1))
        ax.set_yticklabels([f'#{r}' for r in range(1, n_atoms + 1)], fontsize=7)
        ax.set_ylabel('Rank (1 = highest TII)')
        ax.set_title(ch, fontweight='bold', fontsize=12)
        ax.grid(alpha=0.12, zorder=0)

        for si, stage in enumerate(present_stages):
            ax.axvspan(si - 0.4, si + 0.4, alpha=0.06,
                       color=STAGE_COLORS.get(stage, '#eee'), zorder=0)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, atoms, loc='lower center',
               ncol=min(8, n_atoms), fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, -0.04))

    fig.suptitle('Individual atom TII ranking within each electrode across stages',
                 fontsize=13, fontweight='bold')
    plt.tight_layout(rect=(0, 0.06, 1, 0.97))
    plt.savefig(out_dir / "xchan_atom_tii_ranking_per_channel.png", dpi=DPI)
    plt.close()
    print(f"    Saved xchan_atom_tii_ranking_per_channel.png")


# =============================================================================
# PLOT 16 — Atom-level raw value ranking per channel × stage (bump chart)
# =============================================================================

def plot_atom_raw_ranking_per_channel(all_data, channels, out_dir):
    """
    One subplot per channel.  Lines = 16 individual PhiID atoms.
    x = stages, y = rank (1 = highest mean raw value, averaged across τ & windows).
    """
    atoms = [a for a in ATOM_NAMES
             if all(f'atom_{a}' in all_data[ch]['npz'] for ch in channels)]
    if len(atoms) < 4:
        print("    (atom raw ranking: not enough atom keys in NPZ — skipping)")
        return

    present_stages: list = []
    for i, ch in enumerate(channels):
        ps = _present_stages(all_data[ch]['tii_df']['stage'].values)
        present_stages = ps if i == 0 else [s for s in ps if s in present_stages]
    if not present_stages:
        return

    n_ch = len(channels)
    n_atoms = len(atoms)
    n_st = len(present_stages)

    fig, axes = plt.subplots(1, n_ch, figsize=(5.5 * n_ch, 6), squeeze=False)
    x = np.arange(n_st)

    for ci, ch in enumerate(channels):
        ax = axes[0, ci]
        df = all_data[ch]['tii_df']
        npz = all_data[ch]['npz']
        stages_arr = df['stage'].values

        means = np.zeros((n_atoms, n_st))
        for ai, a in enumerate(atoms):
            raw = npz[f'atom_{a}']  # (n_tau, n_windows)
            for si, stage in enumerate(present_stages):
                mask = stages_arr == stage
                if mask.sum() == 0:
                    means[ai, si] = np.nan
                    continue
                vals_per_window = np.nanmean(raw[:, mask], axis=0)
                valid = vals_per_window[np.isfinite(vals_per_window)]
                means[ai, si] = np.mean(valid) if len(valid) else np.nan

        ranks = np.full_like(means, np.nan)
        for si in range(n_st):
            col = means[:, si]
            valid = np.isfinite(col)
            if valid.sum() > 0:
                order = np.argsort(-col[valid])
                r = np.empty(valid.sum())
                r[order] = np.arange(1, valid.sum() + 1)
                ranks[valid, si] = r

        for ai, a in enumerate(atoms):
            col = ATOM_COLORS.get(a, '#888')
            ax.plot(x, ranks[ai], 'o-', lw=1.6, ms=5, color=col,
                    alpha=0.85, label=a, zorder=3)
            if np.isfinite(ranks[ai, -1]):
                ax.text(x[-1] + 0.12, ranks[ai, -1], a,
                        fontsize=6.5, va='center', color=col, fontweight='bold')

        ax.set_xticks(x)
        ax.set_xticklabels(present_stages)
        ax.set_ylim(n_atoms + 0.8, 0.2)
        ax.set_yticks(range(1, n_atoms + 1))
        ax.set_yticklabels([f'#{r}' for r in range(1, n_atoms + 1)], fontsize=7)
        ax.set_ylabel('Rank (1 = highest raw value)')
        ax.set_title(ch, fontweight='bold', fontsize=12)
        ax.grid(alpha=0.12, zorder=0)

        for si, stage in enumerate(present_stages):
            ax.axvspan(si - 0.4, si + 0.4, alpha=0.06,
                       color=STAGE_COLORS.get(stage, '#eee'), zorder=0)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, atoms, loc='lower center',
               ncol=min(8, n_atoms), fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, -0.04))

    fig.suptitle('Individual atom raw ranking within each electrode across stages',
                 fontsize=13, fontweight='bold')
    plt.tight_layout(rect=(0, 0.06, 1, 0.97))
    plt.savefig(out_dir / "xchan_atom_raw_ranking_per_channel.png", dpi=DPI)
    plt.close()
    print(f"    Saved xchan_atom_raw_ranking_per_channel.png")


# =============================================================================
# PLOT 17 — Optimal lag (τ) for temporal integration
# =============================================================================

def plot_optimal_lag(all_data, channels, out_dir):
    """
    Two simple panels answering 'which τ produces the highest raw atom values?'

    Panel A:  Mean raw value vs τ, one line per stage (averaged across channels
              & all 10 grouped metrics).  Shows the overall τ preference per stage.
    Panel B:  Mean raw value vs τ, one line per channel (averaged across stages
              & all 10 metrics).  Shows the overall τ preference per electrode.
    """

    metrics = [m for m in ALL_METRIC_NAMES
               if all(m in all_data[ch]['npz'] for ch in channels)]
    if not metrics:
        return

    tau_sec = all_data[channels[0]]['npz']['tau_sec']
    n_tau = len(tau_sec)

    present_stages = None
    for ch in channels:
        st = _present_stages(all_data[ch]['tii_df']['stage'])
        present_stages = st if present_stages is None else [s for s in st if s in present_stages]
    if not present_stages:
        return

    # Build array: mean raw value at each τ, per stage, per channel
    # shape: (n_stages, n_channels, n_tau)
    n_st = len(present_stages)
    n_ch = len(channels)
    vals = np.full((n_st, n_ch, n_tau), np.nan)

    for si, stage in enumerate(present_stages):
        for ci, ch in enumerate(channels):
            npz = all_data[ch]['npz']
            stages_arr = all_data[ch]['tii_df']['stage'].values
            mask = stages_arr == stage
            if mask.sum() == 0:
                continue
            # Average across metrics then across windows
            metric_means = []
            for m in metrics:
                raw = npz[m]  # (n_tau, n_windows)
                sub = raw[:, mask]
                # mean across windows at each τ
                metric_means.append(np.nanmean(sub, axis=1))
            # stack -> (n_metrics, n_tau), mean across metrics
            vals[si, ci] = np.nanmean(np.stack(metric_means), axis=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Panel A: τ profile per stage (averaged across channels)
    for si, stage in enumerate(present_stages):
        stage_mean = np.nanmean(vals[si], axis=0)  # avg across channels
        ax1.plot(tau_sec, stage_mean, 'o-', lw=2, ms=5,
                 color=STAGE_COLORS.get(stage, '#888'), label=stage)
        # Mark peak
        peak_idx = np.nanargmax(stage_mean)
        ax1.plot(tau_sec[peak_idx], stage_mean[peak_idx], '*',
                 ms=14, color=STAGE_COLORS.get(stage, '#888'),
                 markeredgecolor='k', markeredgewidth=0.5, zorder=5)

    ax1.set_xlabel('τ (s)')
    _ylabel = 'Mean MI proportion' if NORMALIZE_BY_TOTAL_MI else 'Mean raw atom value'
    ax1.set_ylabel(_ylabel)
    ax1.set_title('Optimal lag by sleep stage', fontweight='bold')
    ax1.legend(frameon=False, fontsize=9)
    ax1.grid(alpha=0.15)
    _panel_label(ax1, 'A')

    # Panel B: τ profile per channel (averaged across stages)
    for ci, ch in enumerate(channels):
        ch_mean = np.nanmean(vals[:, ci], axis=0)  # avg across stages
        ax2.plot(tau_sec, ch_mean, 'o-', lw=2, ms=5,
                 color=_ch_color(ch), marker=CHANNEL_MARKERS.get(ch, 'o'),
                 label=ch)
        peak_idx = np.nanargmax(ch_mean)
        ax2.plot(tau_sec[peak_idx], ch_mean[peak_idx], '*',
                 ms=14, color=_ch_color(ch),
                 markeredgecolor='k', markeredgewidth=0.5, zorder=5)

    ax2.set_xlabel('τ (s)')
    ax2.set_ylabel(_ylabel)
    ax2.set_title('Optimal lag by electrode', fontweight='bold')
    ax2.legend(frameon=False, fontsize=9)
    ax2.grid(alpha=0.15)
    _panel_label(ax2, 'B')

    fig.suptitle('Optimal lag for temporal integration',
                 fontsize=13, fontweight='bold')
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    plt.savefig(out_dir / "xchan_optimal_lag.png", dpi=DPI)
    plt.close()
    print(f"    Saved xchan_optimal_lag.png")


# =============================================================================
# PLOT 18 — Optimal lag per metric (heatmap)
# =============================================================================

def plot_optimal_lag_per_metric(all_data, channels, out_dir):
    """
    Heatmap: rows = metrics (10 grouped), columns = stage × channel.
    Cell colour = τ that maximises mean raw value.
    Annotated with the actual τ (seconds).
    """
    metrics = [m for m in ALL_METRIC_NAMES
               if all(m in all_data[ch]['npz'] for ch in channels)]
    if not metrics:
        return

    tau_sec = all_data[channels[0]]['npz']['tau_sec']
    n_tau = len(tau_sec)

    present_stages = None
    for ch in channels:
        st = _present_stages(all_data[ch]['tii_df']['stage'])
        present_stages = st if present_stages is None else [s for s in st if s in present_stages]
    if not present_stages:
        return

    n_st = len(present_stages)
    n_ch = len(channels)
    n_met = len(metrics)
    n_cols = n_st * n_ch

    # Build optimal-τ matrix  (n_met × n_cols)
    opt_tau = np.full((n_met, n_cols), np.nan)
    col_labels = []

    for si, stage in enumerate(present_stages):
        for ci, ch in enumerate(channels):
            col_idx = si * n_ch + ci
            col_labels.append(f'{ch}\n{stage}')
            npz = all_data[ch]['npz']
            stages_arr = all_data[ch]['tii_df']['stage'].values
            mask = stages_arr == stage
            if mask.sum() == 0:
                continue
            for mi, m in enumerate(metrics):
                raw = npz[m]
                sub = raw[:, mask]
                tau_means = np.nanmean(sub, axis=1)  # mean across windows per τ
                if np.any(np.isfinite(tau_means)):
                    opt_tau[mi, col_idx] = tau_sec[np.nanargmax(tau_means)]

    fig, ax = plt.subplots(figsize=(max(8, n_cols * 1.1), n_met * 0.55 + 1.5))
    im = ax.imshow(opt_tau, aspect='auto', cmap='YlOrRd',
                   vmin=float(tau_sec[0]), vmax=float(tau_sec[-1]))

    # Annotate cells
    for mi in range(n_met):
        for ci in range(n_cols):
            v = opt_tau[mi, ci]
            if np.isfinite(v):
                ax.text(ci, mi, f'{int(v)}s', ha='center', va='center',
                        fontsize=7, color='k' if v < tau_sec[-1] * 0.7 else 'w')

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(col_labels, fontsize=8)
    ax.set_yticks(range(n_met))
    ax.set_yticklabels([m.replace('_', ' ') for m in metrics], fontsize=8)

    fig.colorbar(im, ax=ax, label='Optimal τ (s)', shrink=0.8)

    ax.set_title('Optimal lag (τ with highest mean raw value) per metric',
                 fontweight='bold', fontsize=12)
    plt.tight_layout()
    plt.savefig(out_dir / "xchan_optimal_lag_per_metric.png", dpi=DPI)
    plt.close()
    print(f"    Saved xchan_optimal_lag_per_metric.png")


# =============================================================================
# PLOT 18b — Optimal lag line plots for every metric (stage breakdown)
# =============================================================================

def plot_optimal_lag_all_metrics(all_data, channels, out_dir):
    """
    Dot-strip plot: one panel per stage.
    y-axis  = metric name
    x-axis  = optimal τ (s) — the τ where mean raw value peaks
    dots    = one per channel, coloured by channel
    diamond = cross-channel mean optimal τ

    Much more readable than the old 10-subplot line chart.
    """
    metrics = [m for m in ALL_METRIC_NAMES
               if all(m in all_data[ch]['npz'] for ch in channels)]
    if not metrics:
        return

    tau_sec = all_data[channels[0]]['npz']['tau_sec']

    present_stages = None
    for ch in channels:
        st = _present_stages(all_data[ch]['tii_df']['stage'])
        present_stages = st if present_stages is None else [s for s in st if s in present_stages]
    if not present_stages:
        return

    n_met = len(metrics)
    n_st = len(present_stages)

    fig, axes = plt.subplots(1, n_st,
                             figsize=(4.5 * n_st, 0.42 * n_met + 1.8),
                             sharey=True, squeeze=False)

    for si, stage in enumerate(present_stages):
        ax = axes[0, si]
        opt_taus = {m: [] for m in metrics}  # metric → list of optimal τ per channel

        for ch in channels:
            npz = all_data[ch]['npz']
            stages_arr = all_data[ch]['tii_df']['stage'].values
            mask = stages_arr == stage
            if mask.sum() == 0:
                continue

            for m in metrics:
                raw = npz[m][:, mask]
                mean_curve = np.nanmean(raw, axis=1)
                if np.any(np.isfinite(mean_curve)):
                    peak_idx = np.nanargmax(mean_curve)
                    opt_taus[m].append((ch, float(tau_sec[peak_idx])))

        # Plot dots
        for mi, m in enumerate(metrics):
            taus_for_metric = opt_taus[m]
            if not taus_for_metric:
                continue
            for ch, t in taus_for_metric:
                jitter = (np.random.default_rng(hash(ch) & 0xFFFFFFFF).random() - 0.5) * 0.3
                ax.scatter(t, mi + jitter, color=_ch_color(ch), s=50, alpha=0.8,
                           edgecolors='white', linewidths=0.4, zorder=3)
            # Cross-channel mean
            mean_t = np.mean([t for _, t in taus_for_metric])
            ax.scatter(mean_t, mi, marker='D', color='black', s=70,
                       edgecolors='white', linewidths=0.8, zorder=4)

        ax.set_yticks(range(n_met))
        ax.set_yticklabels([m.replace('_', ' ') for m in metrics], fontsize=9)
        ax.set_xlabel('Optimal τ (s)')
        ax.set_title(stage, fontweight='bold', fontsize=12,
                     color=STAGE_COLORS.get(stage, 'black'))
        ax.set_xlim(tau_sec[0] - 10, tau_sec[-1] + 10)
        ax.grid(alpha=0.15, axis='x')
        ax.invert_yaxis()

    # Legend for channels
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker='o', ls='', color=_ch_color(ch),
                       markersize=7, label=ch) for ch in channels]
    handles.append(Line2D([0], [0], marker='D', ls='', color='black',
                           markersize=7, label='mean'))
    axes[0, -1].legend(handles=handles, loc='lower right',
                       fontsize=8, frameon=True, framealpha=0.9)

    fig.suptitle('Optimal lag per metric × stage',
                 fontsize=13, fontweight='bold')
    plt.tight_layout(rect=(0, 0, 1, 0.94))
    plt.savefig(out_dir / "xchan_optimal_lag_all_metrics.png", dpi=DPI)
    plt.close()
    print(f"    Saved xchan_optimal_lag_all_metrics.png")


# =============================================================================
# MI-NORMALIZATION HELPER
# =============================================================================

def _get_atom_proportions(npz):
    """Return dict of atom proportion matrices: atom_value / total_MI.

    Parameters
    ----------
    npz : NpzFile with ``atom_{name}`` keys, each shape (n_tau, n_windows)

    Returns
    -------
    proportions : dict[str, ndarray]   atom_name → (n_tau, n_windows)
    total_mi    : ndarray              (n_tau, n_windows)
    """
    atoms_present = [a for a in ATOM_NAMES if f'atom_{a}' in npz]
    if len(atoms_present) < 16:
        return None, None

    # Stack all 16 atoms → (16, n_tau, n_windows)
    stack = np.stack([npz[f'atom_{a}'] for a in atoms_present], axis=0)
    total_mi = np.nansum(stack, axis=0)         # (n_tau, n_windows)
    # Avoid division by zero
    total_mi_safe = np.where(total_mi == 0, np.nan, total_mi)

    proportions = {}
    for i, a in enumerate(atoms_present):
        proportions[a] = stack[i] / total_mi_safe

    return proportions, total_mi


def _get_grouped_metric_proportions(npz, metric_groups):
    """Compute MI-proportion for each grouped metric.

    For a grouped metric defined as a list of atoms, its proportion =
    sum of those atoms' proportions (each atom / total MI).

    Returns
    -------
    grouped_props : dict[str, ndarray]  metric_name → (n_tau, n_windows)
    total_mi      : ndarray             (n_tau, n_windows)
    """
    proportions, total_mi = _get_atom_proportions(npz)
    if proportions is None:
        return None, None

    grouped = {}
    for mname, atoms in metric_groups.items():
        acc = np.zeros_like(total_mi)
        for a in atoms:
            if a in proportions:
                acc = acc + proportions[a]
        grouped[mname] = acc
    return grouped, total_mi


# =============================================================================
# PLOT 8a — TII profile lines with stats (all 10 metrics, compact)
# =============================================================================

def plot_tii_lines(all_data, channels, out_dir):
    """
    Relative TII: each metric's TII minus the mean TII across all 10 metrics
    for that window, then averaged per stage.  One subplot per electrode,
    all 10 metrics as coloured lines.  Positive = more temporally consistent
    than the average process; negative = less consistent.
    Also shows stats (KW across metrics within each stage).
    """
    present_stages: list = []
    for i, ch in enumerate(channels):
        ps = _present_stages(all_data[ch]['tii_df']['stage'].values)
        present_stages = ps if i == 0 else [s for s in ps if s in present_stages]
    if not present_stages:
        return

    all_metrics = list(DYNAMICS_GROUPS.keys()) + list(IIT_METRICS.keys())
    metrics = [m for m in all_metrics
               if all(f'{m}_tii' in all_data[ch]['tii_df'].columns for ch in channels)]
    if not metrics:
        return

    n_met = len(metrics)
    n_st = len(present_stages)
    n_ch = len(channels)

    fig, axes = plt.subplots(1, n_ch, figsize=(5.5 * n_ch, 5), squeeze=False)
    x = np.arange(n_st)

    for ci, ch in enumerate(channels):
        ax = axes[0, ci]
        df = all_data[ch]['tii_df']
        stages_arr = df['stage'].values

        # Build matrix: (n_windows, n_metrics) of TII values
        tii_mat = np.column_stack([df[f'{m}_tii'].values for m in metrics])
        # Per-window mean across all metrics
        row_mean = np.nanmean(tii_mat, axis=1, keepdims=True)
        # Relative TII: deviation from row mean
        rel_tii = tii_mat - row_mean

        # Collect per-stage means and per-stage flat arrays for stats
        vals_by_met_stage = {}
        for mi, m in enumerate(metrics):
            means_m = []
            sems_m = []
            for si, stage in enumerate(present_stages):
                mask = stages_arr == stage
                flat = rel_tii[mask, mi]
                flat = flat[np.isfinite(flat)]
                vals_by_met_stage[(m, stage)] = flat
                means_m.append(np.mean(flat) if len(flat) else np.nan)
                sems_m.append(np.std(flat) / np.sqrt(len(flat)) if len(flat) > 1 else 0)

            means_m = np.array(means_m)
            sems_m = np.array(sems_m)
            ax.errorbar(x, means_m, yerr=sems_m, fmt='o-', lw=1.6, ms=4,
                        capsize=2, color=METRIC_COLORS.get(m, '#888'),
                        label=m.replace('_', ' ') if ci == 0 else None)

        # Zero line
        ax.axhline(0, color='grey', ls='--', lw=0.8, zorder=0)

        # Per-stage KW across metrics
        y_top = ax.get_ylim()[1]
        for si, stage in enumerate(present_stages):
            groups = [vals_by_met_stage.get((m, stage), np.array([]))
                      for m in metrics]
            valid = [g for g in groups if len(g) >= 3]
            if len(valid) >= 2:
                try:
                    _, p = kruskal(*valid)
                    sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
                    if sig:
                        ax.text(si, y_top, sig, ha='center', va='bottom',
                                fontsize=8, fontweight='bold', color='#333')
                except Exception:
                    pass

        ax.set_xticks(x)
        ax.set_xticklabels(present_stages, fontsize=9)
        ax.set_title(ch, fontweight='bold', fontsize=12)
        ax.set_ylabel('Relative TII (vs mean of all metrics)', fontsize=8)
        ax.grid(alpha=0.15)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center',
               ncol=min(5, n_met), fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, -0.06))

    fig.suptitle('Relative TII — which processes are more/less temporally consistent?',
                 fontsize=13, fontweight='bold')
    plt.tight_layout(rect=(0, 0.07, 1, 0.96))
    plt.savefig(out_dir / "xchan_tii_lines.png", dpi=DPI)
    plt.close()
    print(f"    Saved xchan_tii_lines.png")


# =============================================================================
# PLOT 8r — MI-proportion heatmap (replaces old TII heatmap)
# =============================================================================

def plot_mi_proportion_heatmap(all_data, channels, out_dir):
    """
    Row-normalized heatmap: each metric row is z-scored across all
    channel × stage cells so that metrics with different numbers of
    atoms are visually comparable.  Cell annotations show raw MI-proportion;
    colour encodes the z-score (diverging blue–red).
    """
    present_stages: list = []
    for i, ch in enumerate(channels):
        ps = _present_stages(all_data[ch]['tii_df']['stage'].values)
        present_stages = ps if i == 0 else [s for s in ps if s in present_stages]
    if not present_stages:
        return

    all_groups = {**DYNAMICS_GROUPS, **IIT_METRICS}
    metrics = list(all_groups.keys())

    n_met = len(metrics)
    n_ch = len(channels)
    n_st = len(present_stages)
    n_cols = n_ch * n_st

    matrix = np.full((n_met, n_cols), np.nan)
    col_labels = []

    for si, stage in enumerate(present_stages):
        for ci, ch in enumerate(channels):
            col_idx = si * n_ch + ci
            col_labels.append(f'{ch}\n{stage}')

            gprops, _ = _get_grouped_metric_proportions(
                all_data[ch]['npz'], all_groups)
            if gprops is None:
                continue

            stages_arr = all_data[ch]['tii_df']['stage'].values
            mask = stages_arr == stage
            if mask.sum() == 0:
                continue

            for mi, m in enumerate(metrics):
                sub = gprops[m][:, mask]
                vals = sub[np.isfinite(sub)]
                matrix[mi, col_idx] = np.mean(vals) if len(vals) else np.nan

    # Row-wise z-score for colouring
    z_matrix = np.full_like(matrix, np.nan)
    for mi in range(n_met):
        row = matrix[mi, :]
        valid = np.isfinite(row)
        if valid.sum() >= 2:
            mu = np.nanmean(row)
            sd = np.nanstd(row)
            if sd > 0:
                z_matrix[mi, :] = (row - mu) / sd

    vabs = np.nanmax(np.abs(z_matrix)) if np.any(np.isfinite(z_matrix)) else 1.0
    vabs = max(vabs, 0.5)

    fig, ax = plt.subplots(figsize=(max(8, 1.1 * n_cols), max(5, 0.45 * n_met)))
    im = ax.imshow(z_matrix, cmap='RdBu_r', aspect='auto', vmin=-vabs, vmax=vabs)

    for mi in range(n_met):
        for ci in range(n_cols):
            val = matrix[mi, ci]
            z = z_matrix[mi, ci]
            if np.isfinite(val):
                txt_col = 'white' if np.isfinite(z) and abs(z) > vabs * 0.6 else 'black'
                ax.text(ci, mi, f'{val:.3f}', ha='center', va='center',
                        fontsize=8, color=txt_col,
                        fontweight='bold' if np.isfinite(z) and abs(z) > 1.0 else 'normal')

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(col_labels, fontsize=8, rotation=0)
    ax.set_yticks(range(n_met))
    ax.set_yticklabels([m.replace('_', ' ') for m in metrics])
    for spine in ax.spines.values():
        spine.set_visible(True)

    for si in range(1, n_st):
        ax.axvline(si * n_ch - 0.5, color='white', lw=2)

    cb = plt.colorbar(im, ax=ax, shrink=0.8,
                      label='z-score (row-normalised)', pad=0.02)
    cb.ax.tick_params(labelsize=8)

    fig.suptitle('MI-proportion overview — row-normalised (channel × stage)\n'
                 'cell value = raw proportion · colour = z-score within metric',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_dir / "xchan_mi_proportion_heatmap.png", dpi=DPI)
    plt.close()
    print(f"    Saved xchan_mi_proportion_heatmap.png")


# =============================================================================
# PLOT 10r — MI-proportion profile lines (replaces old lines)
# =============================================================================

def plot_mi_proportion_lines(all_data, channels, out_dir):
    """
    Mean MI-proportion of each grouped metric across stages, one line per
    electrode.  All 10 metrics in a single figure (5+4+1 = 10 subplots).
    Annotated with:
      - Per-stage Kruskal-Wallis across electrodes (stars above stage)
      - Overall electrode effect (KW pooled across stages, top-right box)
    """
    present_stages: list = []
    for i, ch in enumerate(channels):
        ps = _present_stages(all_data[ch]['tii_df']['stage'].values)
        present_stages = ps if i == 0 else [s for s in ps if s in present_stages]
    if not present_stages:
        return

    all_groups = {**DYNAMICS_GROUPS, **IIT_METRICS}
    metrics = list(all_groups.keys())
    n_met = len(metrics)
    n_st = len(present_stages)
    n_ch = len(channels)

    ncols = min(5, n_met)
    nrows = int(np.ceil(n_met / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.0 * nrows),
                             squeeze=False)

    x = np.arange(n_st)

    # Pre-compute all grouped proportions per channel
    gprops_all = {}
    for ch in channels:
        gp, _ = _get_grouped_metric_proportions(all_data[ch]['npz'], all_groups)
        gprops_all[ch] = gp

    for mi, m in enumerate(metrics):
        ax = axes[mi // ncols, mi % ncols]

        # Collect per-channel, per-stage flat value arrays
        vals_by_ch_stage = {}   # (ch, stage) → 1-D array
        for ch in channels:
            if gprops_all[ch] is None:
                continue
            stages_arr = all_data[ch]['tii_df']['stage'].values
            means_ch = []
            sems_ch = []
            for stage in present_stages:
                mask = stages_arr == stage
                sub = gprops_all[ch][m][:, mask]
                flat = sub[np.isfinite(sub)]
                vals_by_ch_stage[(ch, stage)] = flat
                means_ch.append(np.mean(flat) if len(flat) else np.nan)
                sems_ch.append(np.std(flat) / np.sqrt(len(flat)) if len(flat) > 1 else 0)

            means_ch = np.array(means_ch)
            sems_ch = np.array(sems_ch)
            ax.errorbar(x, means_ch, yerr=sems_ch, fmt='o-', lw=1.8, ms=5,
                        capsize=3, color=_ch_color(ch),
                        marker=CHANNEL_MARKERS.get(ch, 'o'),
                        label=ch if mi == 0 else None)

        # --- Stats ---
        def _sig_str(p):
            if p < 0.001:
                return '***'
            elif p < 0.01:
                return '**'
            elif p < 0.05:
                return '*'
            return ''

        # 1. Per-stage KW across electrodes → star above x-tick
        y_top = ax.get_ylim()[1]
        for si, stage in enumerate(present_stages):
            groups = [vals_by_ch_stage.get((ch, stage), np.array([]))
                      for ch in channels]
            valid = [g for g in groups if len(g) >= 3]
            if len(valid) >= 2:
                try:
                    _, p = kruskal(*valid)
                    sig = _sig_str(p)
                    if sig:
                        ax.text(si, y_top, sig, ha='center', va='bottom',
                                fontsize=8, fontweight='bold', color='#333')
                except Exception:
                    pass

        # 2. Overall electrode effect (pool stages) → top-right box
        pooled = []
        for ch in channels:
            ch_vals = np.concatenate([vals_by_ch_stage.get((ch, s), np.array([]))
                                      for s in present_stages])
            if len(ch_vals) >= 3:
                pooled.append(ch_vals)
        if len(pooled) >= 2:
            try:
                stat, p = kruskal(*pooled)
                N = sum(len(d) for d in pooled)
                k = len(pooled)
                eps2 = max(0, (stat - k + 1) / (N - k))
                sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
                ax.text(0.97, 0.97,
                        f'ch: {sig}\n$\\varepsilon^2$={eps2:.3f}',
                        transform=ax.transAxes, fontsize=7, ha='right', va='top',
                        bbox=dict(boxstyle='round,pad=0.2', fc='white',
                                  alpha=0.7, lw=0.5))
            except Exception:
                pass

        ax.set_xticks(x)
        ax.set_xticklabels(present_stages, fontsize=8)
        ax.set_title(m.replace('_', ' '), fontweight='bold', fontsize=10)
        ax.set_ylabel('MI proportion', fontsize=8)
        ax.grid(alpha=0.15)

    # Hide unused subplots
    for idx in range(n_met, nrows * ncols):
        axes[idx // ncols, idx % ncols].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right', frameon=False, fontsize=9)

    fig.suptitle('MI-proportion across stages by electrode',
                 fontsize=13, fontweight='bold')
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    plt.savefig(out_dir / "xchan_mi_proportion_lines.png", dpi=DPI)
    plt.close()
    print(f"    Saved xchan_mi_proportion_lines.png")


# =============================================================================
# PLOT 19 — Total MI across stages and electrodes
# =============================================================================

def plot_total_mi_comparison(all_data, channels, out_dir):
    """
    Panel A:  Violin / box of total MI per stage (pooled across electrodes
              and τ). Shows the baseline confound.
    Panel B:  Mean total MI vs τ, one line per stage (averaged across
              electrodes).
    Panel C:  Mean total MI vs τ, one line per electrode (averaged across
              stages).
    """
    present_stages = None
    for ch in channels:
        st = _present_stages(all_data[ch]['tii_df']['stage'])
        present_stages = st if present_stages is None else [s for s in st if s in present_stages]
    if not present_stages:
        return

    tau_sec = all_data[channels[0]]['npz']['tau_sec']
    n_tau = len(tau_sec)
    n_ch = len(channels)
    n_st = len(present_stages)

    # Collect total MI at each (τ, window) for each channel
    # total_mi_by_ch[ch] = (n_tau, n_windows)
    total_mi_by_ch = {}
    for ch in channels:
        _, total_mi = _get_atom_proportions(all_data[ch]['npz'])
        if total_mi is None:
            return
        total_mi_by_ch[ch] = total_mi

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.5))

    # Panel A — violin of mean-over-τ total MI per stage
    violin_data = {s: [] for s in present_stages}
    for ch in channels:
        stages_arr = all_data[ch]['tii_df']['stage'].values
        # Mean total MI across τ per window
        mean_mi_per_window = np.nanmean(total_mi_by_ch[ch], axis=0)
        for si, stage in enumerate(present_stages):
            mask = stages_arr == stage
            vals = mean_mi_per_window[mask]
            vals = vals[np.isfinite(vals)]
            violin_data[stage].extend(vals.tolist())

    parts = ax1.violinplot([violin_data[s] for s in present_stages],
                           positions=range(n_st), showmedians=True)
    for i, body in enumerate(parts['bodies']):
        body.set_facecolor(STAGE_COLORS.get(present_stages[i], '#888'))
        body.set_alpha(0.6)
    ax1.set_xticks(range(n_st))
    ax1.set_xticklabels(present_stages)
    ax1.set_ylabel('Mean total MI (across τ)')
    ax1.set_title('Total MI by stage', fontweight='bold')
    ax1.grid(alpha=0.15)
    _panel_label(ax1, 'A')

    # Panel B — total MI vs τ per stage
    for si, stage in enumerate(present_stages):
        tau_means = np.zeros(n_tau)
        counts = np.zeros(n_tau)
        for ch in channels:
            stages_arr = all_data[ch]['tii_df']['stage'].values
            mask = stages_arr == stage
            if mask.sum() == 0:
                continue
            sub = total_mi_by_ch[ch][:, mask]   # (n_tau, n_stage)
            tau_means += np.nansum(sub, axis=1)
            counts += np.sum(np.isfinite(sub), axis=1)
        counts[counts == 0] = np.nan
        ax2.plot(tau_sec, tau_means / counts, 'o-', lw=2, ms=4,
                 color=STAGE_COLORS.get(stage, '#888'), label=stage)
    ax2.set_xlabel('τ (s)')
    ax2.set_ylabel('Mean total MI')
    ax2.set_title('Total MI vs τ by stage', fontweight='bold')
    ax2.legend(frameon=False, fontsize=9)
    ax2.grid(alpha=0.15)
    _panel_label(ax2, 'B')

    # Panel C — total MI vs τ per electrode
    for ci, ch in enumerate(channels):
        ch_mean = np.nanmean(total_mi_by_ch[ch], axis=1)
        ax3.plot(tau_sec, ch_mean, 'o-', lw=2, ms=4,
                 color=_ch_color(ch), marker=CHANNEL_MARKERS.get(ch, 'o'),
                 label=ch)
    ax3.set_xlabel('τ (s)')
    ax3.set_ylabel('Mean total MI')
    ax3.set_title('Total MI vs τ by electrode', fontweight='bold')
    ax3.legend(frameon=False, fontsize=9)
    ax3.grid(alpha=0.15)
    _panel_label(ax3, 'C')

    fig.suptitle('Total MI comparison — the normalization baseline',
                 fontsize=13, fontweight='bold')
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    plt.savefig(out_dir / "xchan_total_mi_comparison.png", dpi=DPI)
    plt.close()
    print(f"    Saved xchan_total_mi_comparison.png")


# =============================================================================
# PLOT 19b — Value vs τ by stage (atoms / dynamics / IIT)
# =============================================================================

def _plot_value_vs_tau_by_stage(all_data, channels, out_dir,
                                metric_dict, filename, title):
    """Generic helper: one subplot per metric/atom key.

    Each subplot shows mean raw value vs τ, one line per stage
    (averaged across all channels).  Uses raw (un-normalised) NPZ
    so that the decay slope is meaningful.

    Parameters
    ----------
    metric_dict : dict  name → ignored (just need keys) *or* list of names
    filename    : str   output .png name
    title       : str   figure suptitle
    """
    # Accept dict or list
    names = list(metric_dict.keys()) if isinstance(metric_dict, dict) else list(metric_dict)

    # Figure out which NPZ to use — prefer raw
    sample_npz = (all_data[channels[0]].get('npz_raw')
                  or all_data[channels[0]]['npz'])
    tau_sec = sample_npz['tau_sec']
    n_tau = len(tau_sec)

    # Filter to names actually present in the NPZ
    names = [n for n in names
             if all((n in (all_data[ch].get('npz_raw') or all_data[ch]['npz']))
                    for ch in channels)]
    if not names:
        return

    present_stages = None
    for ch in channels:
        st = _present_stages(all_data[ch]['tii_df']['stage'])
        present_stages = st if present_stages is None else [s for s in st if s in present_stages]
    if not present_stages:
        return

    n = len(names)
    ncols = min(n, 4)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.5 * nrows),
                             squeeze=False)

    for mi, name in enumerate(names):
        ax = axes.flat[mi]
        for stage in present_stages:
            ch_curves = []
            for ch in channels:
                npz = all_data[ch].get('npz_raw') or all_data[ch]['npz']
                stages_arr = npz['stages'] if 'stages' in npz else all_data[ch]['tii_df']['stage'].values
                mask = stages_arr == stage
                if mask.sum() == 0:
                    continue
                raw = npz[name]  # (n_tau, n_windows)
                ch_curves.append(np.nanmean(raw[:, mask], axis=1))
            if not ch_curves:
                continue
            stage_mean = np.nanmean(np.stack(ch_curves), axis=0)
            # Normalise to first τ so curves start at 1.0 (like the panel B)
            baseline = stage_mean[0] if stage_mean[0] != 0 else np.nan
            stage_norm = stage_mean / baseline
            color = STAGE_COLORS.get(stage, '#888')
            ax.plot(tau_sec, stage_norm, 'o-', lw=2, ms=4,
                    color=color, label=stage)

        ax.set_xlabel('τ (s)', fontsize=8)
        ax.set_ylabel('Normalised value', fontsize=8)
        ax.set_title(name.replace('_', ' '), fontweight='bold', fontsize=10)
        ax.grid(alpha=0.15)
        ax.set_ylim(bottom=-0.05)
        if mi == 0:
            ax.legend(frameon=False, fontsize=8)

    for idx in range(n, nrows * ncols):
        axes.flat[idx].axis('off')

    fig.suptitle(title, fontsize=13, fontweight='bold')
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    plt.savefig(out_dir / filename, dpi=DPI)
    plt.close()
    print(f"    Saved {filename}")


def plot_decay_atoms(all_data, channels, out_dir):
    """Value vs τ by stage for all 16 individual PhiID atoms."""
    atom_dict = {f'atom_{a}': None for a in ATOM_NAMES}
    _plot_value_vs_tau_by_stage(
        all_data, channels, out_dir, atom_dict,
        "xchan_decay_atoms.png",
        "Temporal decay by stage — individual atoms")


def plot_decay_dynamics(all_data, channels, out_dir):
    """Value vs τ by stage for the 6 dynamics-group metrics."""
    _plot_value_vs_tau_by_stage(
        all_data, channels, out_dir, DYNAMICS_GROUPS,
        "xchan_decay_dynamics.png",
        "Temporal decay by stage — dynamics metrics")


def plot_decay_iit(all_data, channels, out_dir):
    """Value vs τ by stage for the 4 IIT metrics."""
    _plot_value_vs_tau_by_stage(
        all_data, channels, out_dir, IIT_METRICS,
        "xchan_decay_iit.png",
        "Temporal decay by stage — IIT metrics")


# =============================================================================
# PLOT 20 — MI-normalized atom proportion ranking (bump chart)
# =============================================================================

def plot_atom_proportion_ranking(all_data, channels, out_dir):
    """
    Same bump-chart layout as plots 15/16, but atoms are ranked by their
    *proportion* of total MI (mean across τ and windows per stage).
    This removes the total-MI confound.
    """
    all_ok = all(_get_atom_proportions(all_data[ch]['npz'])[0] is not None
                 for ch in channels)
    if not all_ok:
        print("    (atom proportion ranking: missing atom data — skipping)")
        return

    present_stages: list = []
    for i, ch in enumerate(channels):
        ps = _present_stages(all_data[ch]['tii_df']['stage'].values)
        present_stages = ps if i == 0 else [s for s in ps if s in present_stages]
    if not present_stages:
        return

    n_ch = len(channels)
    n_atoms = len(ATOM_NAMES)
    n_st = len(present_stages)

    fig, axes = plt.subplots(1, n_ch, figsize=(5.5 * n_ch, 6), squeeze=False)
    x = np.arange(n_st)

    for ci, ch in enumerate(channels):
        ax = axes[0, ci]
        props, _ = _get_atom_proportions(all_data[ch]['npz'])
        stages_arr = all_data[ch]['tii_df']['stage'].values

        means = np.zeros((n_atoms, n_st))
        for ai, a in enumerate(ATOM_NAMES):
            raw_prop = props[a]   # (n_tau, n_windows)
            for si, stage in enumerate(present_stages):
                mask = stages_arr == stage
                if mask.sum() == 0:
                    means[ai, si] = np.nan
                    continue
                vals_per_window = np.nanmean(raw_prop[:, mask], axis=0)
                valid = vals_per_window[np.isfinite(vals_per_window)]
                means[ai, si] = np.mean(valid) if len(valid) else np.nan

        # Rank within each stage (1 = highest proportion)
        ranks = np.full_like(means, np.nan)
        for si in range(n_st):
            col = means[:, si]
            valid = np.isfinite(col)
            if valid.sum() > 0:
                order = np.argsort(-col[valid])
                r = np.empty(valid.sum())
                r[order] = np.arange(1, valid.sum() + 1)
                ranks[valid, si] = r

        for ai, a in enumerate(ATOM_NAMES):
            col = ATOM_COLORS.get(a, '#888')
            ax.plot(x, ranks[ai], 'o-', lw=1.6, ms=5, color=col,
                    alpha=0.85, label=a, zorder=3)
            if np.isfinite(ranks[ai, -1]):
                ax.text(x[-1] + 0.12, ranks[ai, -1], a,
                        fontsize=6.5, va='center', color=col, fontweight='bold')

        ax.set_xticks(x)
        ax.set_xticklabels(present_stages)
        ax.set_ylim(n_atoms + 0.8, 0.2)
        ax.set_yticks(range(1, n_atoms + 1))
        ax.set_yticklabels([f'#{r}' for r in range(1, n_atoms + 1)], fontsize=7)
        ax.set_ylabel('Rank (1 = highest MI proportion)')
        ax.set_title(ch, fontweight='bold', fontsize=12)
        ax.grid(alpha=0.12, zorder=0)

        for si, stage in enumerate(present_stages):
            ax.axvspan(si - 0.4, si + 0.4, alpha=0.06,
                       color=STAGE_COLORS.get(stage, '#eee'), zorder=0)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, ATOM_NAMES, loc='lower center',
               ncol=min(8, n_atoms), fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, -0.04))

    fig.suptitle('Atom MI-proportion ranking within each electrode across stages',
                 fontsize=13, fontweight='bold')
    plt.tight_layout(rect=(0, 0.06, 1, 0.97))
    plt.savefig(out_dir / "xchan_atom_proportion_ranking.png", dpi=DPI)
    plt.close()
    print(f"    Saved xchan_atom_proportion_ranking.png")


# =============================================================================
# PLOT 21 — MI-normalized optimal lag
# =============================================================================

def plot_optimal_lag_normalized(all_data, channels, out_dir):
    """
    Same two-panel layout as plot 17, but uses MI-normalized atom proportions
    instead of raw values.  Shows where compositional structure peaks vs τ.

    Panel A:  Mean atom proportion vs τ per stage
    Panel B:  Mean atom proportion vs τ per electrode
    """

    tau_sec = all_data[channels[0]]['npz']['tau_sec']
    n_tau = len(tau_sec)
    n_ch = len(channels)

    present_stages = None
    for ch in channels:
        st = _present_stages(all_data[ch]['tii_df']['stage'])
        present_stages = st if present_stages is None else [s for s in st if s in present_stages]
    if not present_stages:
        return
    n_st = len(present_stages)

    # We want: mean proportion of a "representative atom" vs τ.
    # Since proportions sum to 1, the mean across all 16 atoms is always ~0.0625.
    # Instead, look at the *entropy* of the proportion vector — low entropy means
    # a few atoms dominate (less even), high entropy means uniform.
    # Alternatively, use the std of proportions as a measure of "specialization".
    # HIGH std = some atoms dominate → more specialized decomposition.
    # Low std ≈ 1/16 each → generic / uninformative.

    # Build: specialization at each (τ, window) = std of 16 proportions
    spec_by_ch = {}
    for ch in channels:
        props, _ = _get_atom_proportions(all_data[ch]['npz'])
        if props is None:
            return
        prop_stack = np.stack([props[a] for a in ATOM_NAMES], axis=0)  # (16, n_tau, n_win)
        spec_by_ch[ch] = np.nanstd(prop_stack, axis=0)  # (n_tau, n_win)

    # Also compute total MI for a second y-axis
    total_by_ch = {}
    for ch in channels:
        _, total_mi = _get_atom_proportions(all_data[ch]['npz'])
        total_by_ch[ch] = total_mi

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Panel A — specialization vs τ per stage
    for si, stage in enumerate(present_stages):
        tau_means = np.zeros(n_tau)
        counts = np.zeros(n_tau)
        for ch in channels:
            stages_arr = all_data[ch]['tii_df']['stage'].values
            mask = stages_arr == stage
            if mask.sum() == 0:
                continue
            sub = spec_by_ch[ch][:, mask]
            tau_means += np.nansum(sub, axis=1)
            counts += np.sum(np.isfinite(sub), axis=1)
        counts[counts == 0] = np.nan
        vals = tau_means / counts
        ax1.plot(tau_sec, vals, 'o-', lw=2, ms=5,
                 color=STAGE_COLORS.get(stage, '#888'), label=stage)
        peak_idx = np.nanargmax(vals)
        ax1.plot(tau_sec[peak_idx], vals[peak_idx], '*', ms=14,
                 color=STAGE_COLORS.get(stage, '#888'),
                 markeredgecolor='k', markeredgewidth=0.5, zorder=5)

    ax1.set_xlabel('τ (s)')
    ax1.set_ylabel('Atom proportion SD (specialization)')
    ax1.set_title('Decomposition specialization by stage', fontweight='bold')
    ax1.legend(frameon=False, fontsize=9)
    ax1.grid(alpha=0.15)
    _panel_label(ax1, 'A')

    # Panel B — specialization vs τ per electrode
    for ci, ch in enumerate(channels):
        ch_mean = np.nanmean(spec_by_ch[ch], axis=1)
        ax2.plot(tau_sec, ch_mean, 'o-', lw=2, ms=5,
                 color=_ch_color(ch), marker=CHANNEL_MARKERS.get(ch, 'o'),
                 label=ch)
        peak_idx = np.nanargmax(ch_mean)
        ax2.plot(tau_sec[peak_idx], ch_mean[peak_idx], '*', ms=14,
                 color=_ch_color(ch),
                 markeredgecolor='k', markeredgewidth=0.5, zorder=5)

    ax2.set_xlabel('τ (s)')
    ax2.set_ylabel('Atom proportion SD (specialization)')
    ax2.set_title('Decomposition specialization by electrode', fontweight='bold')
    ax2.legend(frameon=False, fontsize=9)
    ax2.grid(alpha=0.15)
    _panel_label(ax2, 'B')

    fig.suptitle('MI-normalized: which τ produces the most specialized decomposition?',
                 fontsize=13, fontweight='bold')
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    plt.savefig(out_dir / "xchan_optimal_lag_normalized.png", dpi=DPI)
    plt.close()
    print(f"    Saved xchan_optimal_lag_normalized.png")


# =============================================================================
# HELPER — run all plot types on one all_data dict
# =============================================================================

def _generate_all_plots(all_data, ch_list, out_dir, force=False):
    """Run every cross-channel plot type on the given data dict."""

    def _skip(fname):
        return (out_dir / fname).exists() and not force

    # 1. TII Correlation Matrix
    if _skip("xchan_tii_correlation_matrix.png"):
        print("    xchan_tii_correlation_matrix — cached")
    else:
        plot_tii_correlation_matrix(all_data, ch_list, out_dir)

    # 2. Channel Divergence by Stage
    if _skip("xchan_divergence_by_stage.png"):
        print("    xchan_divergence_by_stage — cached")
    else:
        plot_channel_divergence_by_stage(all_data, ch_list, out_dir)

    # 3. Raw Metric Profiles
    if _skip("xchan_raw_metric_profiles.png"):
        print("    xchan_raw_metric_profiles — cached")
    else:
        plot_raw_metric_profiles(all_data, ch_list, out_dir)

    # 4. Channel Radar Overlay
    if _skip("xchan_radar_overlay.png"):
        print("    xchan_radar_overlay — cached")
    else:
        plot_channel_radar_overlay(all_data, ch_list, out_dir)

    # 5. Effect Size Dashboard
    if _skip("xchan_effect_size_dashboard.png"):
        print("    xchan_effect_size_dashboard — cached")
    else:
        plot_effect_size_dashboard(all_data, ch_list, out_dir)

    # 6. Metric τ Variance
    if _skip("xchan_metric_tau_variance.png"):
        print("    xchan_metric_tau_variance — cached")
    else:
        plot_metric_tau_variance(all_data, ch_list, out_dir)

    # 7. Channel Ranking Bump Chart
    if _skip("xchan_ranking_bump.png"):
        print("    xchan_ranking_bump — cached")
    else:
        plot_channel_ranking(all_data, ch_list, out_dir)

    # 8a. TII profile lines with stats (all 10 metrics compact)
    if _skip("xchan_tii_lines.png"):
        print("    xchan_tii_lines — cached")
    else:
        plot_tii_lines(all_data, ch_list, out_dir)

    # 8b. MI-proportion heatmap
    if _skip("xchan_mi_proportion_heatmap.png"):
        print("    xchan_mi_proportion_heatmap — cached")
    else:
        plot_mi_proportion_heatmap(all_data, ch_list, out_dir)

    # 9. Grouped violins — channels side-by-side within stage (dynamics)
    if _skip("xchan_dynamics_grouped_violins.png"):
        print("    xchan_dynamics_grouped_violins — cached")
    else:
        plot_grouped_violins(all_data, ch_list, out_dir,
                             DYNAMICS_GROUPS, prefix='dynamics')

    # 9b. Grouped violins — IIT metrics
    if _skip("xchan_iit_grouped_violins.png"):
        print("    xchan_iit_grouped_violins — cached")
    else:
        plot_grouped_violins(all_data, ch_list, out_dir,
                             IIT_METRICS, prefix='iit')

    # 10. MI-proportion profile lines
    if _skip("xchan_mi_proportion_lines.png"):
        print("    xchan_mi_proportion_lines — cached")
    else:
        plot_mi_proportion_lines(all_data, ch_list, out_dir)

    # 12. Metric ranking per channel (bump chart)
    if _skip("xchan_metric_ranking_per_channel.png"):
        print("    xchan_metric_ranking_per_channel — cached")
    else:
        plot_metric_ranking_per_channel(all_data, ch_list, out_dir)

    # 13. Raw metric ranking per channel (bump chart)
    if _skip("xchan_raw_metric_ranking_per_channel.png"):
        print("    xchan_raw_metric_ranking_per_channel — cached")
    else:
        plot_raw_metric_ranking_per_channel(all_data, ch_list, out_dir)

    # 14. Cross-τ coupling comparison across electrodes
    existing_coupling = list(out_dir.glob("xchan_cross_tau_coupling_*.png"))
    if existing_coupling and not force:
        print("    xchan_cross_tau_coupling — cached")
    else:
        plot_cross_tau_coupling_comparison(all_data, ch_list, out_dir)

    # 15. Atom-level TII ranking per channel (bump chart, 16 atoms)
    if _skip("xchan_atom_tii_ranking_per_channel.png"):
        print("    xchan_atom_tii_ranking_per_channel — cached")
    else:
        plot_atom_tii_ranking_per_channel(all_data, ch_list, out_dir)

    # 16. Atom-level raw ranking per channel (bump chart, 16 atoms)
    if _skip("xchan_atom_raw_ranking_per_channel.png"):
        print("    xchan_atom_raw_ranking_per_channel — cached")
    else:
        plot_atom_raw_ranking_per_channel(all_data, ch_list, out_dir)

    # 17. Optimal lag for temporal integration (overview)
    if _skip("xchan_optimal_lag.png"):
        print("    xchan_optimal_lag — cached")
    else:
        plot_optimal_lag(all_data, ch_list, out_dir)

    # 18. Optimal lag per metric (heatmap)
    if _skip("xchan_optimal_lag_per_metric.png"):
        print("    xchan_optimal_lag_per_metric — cached")
    else:
        plot_optimal_lag_per_metric(all_data, ch_list, out_dir)

    # 18b. Optimal lag line plots for every metric (stage breakdown)
    if _skip("xchan_optimal_lag_all_metrics.png"):
        print("    xchan_optimal_lag_all_metrics — cached")
    else:
        plot_optimal_lag_all_metrics(all_data, ch_list, out_dir)

    # 19. Total MI comparison (stage × electrode)
    if _skip("xchan_total_mi_comparison.png"):
        print("    xchan_total_mi_comparison — cached")
    else:
        plot_total_mi_comparison(all_data, ch_list, out_dir)

    # 19b. Temporal decay curves — atoms
    if _skip("xchan_decay_atoms.png"):
        print("    xchan_decay_atoms — cached")
    else:
        plot_decay_atoms(all_data, ch_list, out_dir)

    # 19c. Temporal decay curves — dynamics metrics
    if _skip("xchan_decay_dynamics.png"):
        print("    xchan_decay_dynamics — cached")
    else:
        plot_decay_dynamics(all_data, ch_list, out_dir)

    # 19d. Temporal decay curves — IIT metrics
    if _skip("xchan_decay_iit.png"):
        print("    xchan_decay_iit — cached")
    else:
        plot_decay_iit(all_data, ch_list, out_dir)

    # 20. Atom MI-proportion ranking (bump chart)
    if _skip("xchan_atom_proportion_ranking.png"):
        print("    xchan_atom_proportion_ranking — cached")
    else:
        plot_atom_proportion_ranking(all_data, ch_list, out_dir)

    # 21. MI-normalized optimal lag (specialization vs τ)
    if _skip("xchan_optimal_lag_normalized.png"):
        print("    xchan_optimal_lag_normalized — cached")
    else:
        plot_optimal_lag_normalized(all_data, ch_list, out_dir)


# =============================================================================
# HELPER — load one subject's cross-channel data
# =============================================================================

def _normalize_npz(npz):
    """Normalize all metric / atom matrices in the NPZ by per-window total MI.

    Divides every (n_tau, n_windows) raw-value matrix by the sum of the 16
    atom matrices at each (tau, window).  The result is MI-proportion: values
    in [0, 1] that are comparable across channels regardless of signal power.

    Works with both NpzFile objects and plain dicts.
    """
    keys = npz.files if hasattr(npz, 'files') else list(npz.keys())
    atoms_present = [a for a in ATOM_NAMES if f'atom_{a}' in keys]
    if len(atoms_present) < 16:
        return npz  # can't normalise without all 16 atoms

    stack = np.stack([np.asarray(npz[f'atom_{a}']) for a in atoms_present], axis=0)
    total_mi = np.nansum(stack, axis=0)  # (n_tau, n_windows)
    total_mi_safe = np.where(total_mi == 0, np.nan, total_mi)

    # Build a mutable dict (NpzFile is read-only)
    out = {k: np.asarray(npz[k]) for k in keys}
    tau_len = len(out.get('tau_sec', []))

    for key in keys:
        arr = out[key]
        if (arr.ndim == 2 and arr.shape[0] == tau_len
                and arr.shape[1] == total_mi.shape[1]
                and '_corr' not in key):
            out[key] = arr / total_mi_safe

    return out


def _pool_npz_list(npz_list):
    """Concatenate a list of NPZ dicts along the window axis (axis=1).

    2D arrays (n_tau, n_windows) are concatenated along axis=1.
    1D per-window arrays are concatenated. Metadata kept from first.
    """
    if not npz_list:
        return {}
    first = npz_list[0]
    keys = first.files if hasattr(first, 'files') else list(first.keys())
    out = {k: np.asarray(first[k]) for k in keys}
    tau_len = len(out.get('tau_sec', []))
    n_win = out.get('windows', np.array([])).shape[0]
    _1d_keys = {'windows', 'time_min', 'stages', 'above_windows'}

    for key in list(out.keys()):
        arr = out[key]
        if arr.ndim == 2 and arr.shape[0] == tau_len and '_corr' not in key:
            parts = [arr]
            for other in npz_list[1:]:
                okeys = other.files if hasattr(other, 'files') else other
                if key in okeys:
                    o = np.asarray(other[key])
                    if o.ndim == 2:
                        parts.append(o)
            out[key] = np.concatenate(parts, axis=1)
        elif key in _1d_keys and arr.ndim == 1 and arr.shape[0] == n_win:
            parts = [arr]
            for other in npz_list[1:]:
                okeys = other.files if hasattr(other, 'files') else other
                if key in okeys:
                    parts.append(np.asarray(other[key]))
            out[key] = np.concatenate(parts)
    return out


def _load_subject_data(subject_id, chash, band_pref='broadband'):
    """Load all channel data for one subject. Returns (all_data, ch_list) or None."""
    subject_dir = RESULTS_DIR / subject_id
    channels = discover_channels(chash, subject_dir)
    if len(channels) < 2:
        print(f"  {subject_id}: need ≥2 channels, found {channels} — skipping")
        return None, []

    all_data = {}
    for ch in channels:
        ch_dir = subject_dir / ch
        bands = discover_bands(ch_dir, chash)
        band = band_pref if band_pref in bands else (bands[0] if bands else None)
        if band is None:
            continue
        tii_df, npz = load_results(ch_dir, band, chash)
        if tii_df is None or len(tii_df) < 10:
            continue
        npz_raw = {k: np.asarray(npz[k]) for k in (npz.files if hasattr(npz, 'files') else npz.keys())} if npz is not None else None
        if NORMALIZE_BY_TOTAL_MI and npz is not None:
            npz = _normalize_npz(npz)
        all_data[ch] = {'tii_df': tii_df, 'npz': npz, 'npz_raw': npz_raw}

    ch_list = list(all_data.keys())
    if len(ch_list) < 2:
        print(f"  {subject_id}: need ≥2 channels with data — skipping")
        return None, []
    return all_data, ch_list


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Cross-channel comparison plots for TII sleep EEG")
    parser.add_argument('--hash', default=None,
                        help="Config hash to plot (default: latest)")
    parser.add_argument('--subjects', nargs='+', default=None,
                        help="Subject IDs to plot (default: all available). "
                             "e.g. --subjects sub-1 sub-3")
    parser.add_argument('--force', action='store_true',
                        help="Regenerate existing plots")
    parser.add_argument('--band', default='broadband',
                        help="Band to use (default: broadband)")
    args = parser.parse_args()

    configs = discover_configs()
    if not configs:
        print("No results found in", RESULTS_DIR)
        sys.exit(1)

    if args.hash:
        configs = [(h, p) for h, p in configs if h == args.hash]
        if not configs:
            print(f"No config with hash={args.hash}")
            all_hashes = [h for h, _ in discover_configs()]
            print(f"Available: {all_hashes}")
            sys.exit(1)

    for chash, params in configs:
        print(f"\n{'=' * 70}")
        print(f"CONFIG hash={chash}")

        # --- Resolve subjects ---
        available_subjects = discover_subjects(chash)
        if not available_subjects:
            print(f"  No subjects found for hash={chash} — skipping")
            continue

        if args.subjects:
            subjects = [s for s in args.subjects if s in available_subjects]
            missing = [s for s in args.subjects if s not in available_subjects]
            if missing:
                print(f"  Subjects not found: {missing}. "
                      f"Available: {available_subjects}")
            if not subjects:
                continue
        else:
            subjects = available_subjects

        print(f"  Subjects to plot: {subjects}")

        # ── Per-subject plots ──────────────────────────────────────────
        group_data_by_subject = {}  # subject → (all_data, ch_list)

        for subject_id in subjects:
            print(f"\n  {'─' * 60}")
            print(f"  Subject: {subject_id}")

            all_data, ch_list = _load_subject_data(subject_id, chash, args.band)
            if all_data is None:
                continue

            for ch in ch_list:
                n = len(all_data[ch]['tii_df'])
                print(f"    {ch}: {n} windows")

            out_dir = RESULTS_DIR / "plots" / chash / subject_id / "cross_channel"
            out_dir.mkdir(parents=True, exist_ok=True)

            print(f"  Generating cross-channel plots for {ch_list} ...")
            _generate_all_plots(all_data, ch_list, out_dir, force=args.force)

            group_data_by_subject[subject_id] = (all_data, ch_list)

        # ── Group-average plots (pool windows from all subjects) ───────
        if len(group_data_by_subject) >= 2:
            print(f"\n  {'─' * 60}")
            print(f"  GROUP AVERAGE ({len(group_data_by_subject)} subjects: "
                  f"{list(group_data_by_subject.keys())})")

            # Find channels common to all subjects
            common_channels = None
            for subj, (_, ch_list) in group_data_by_subject.items():
                ch_set = set(ch_list)
                common_channels = ch_set if common_channels is None else common_channels & ch_set
            common_channels = sorted(common_channels) if common_channels else []

            if len(common_channels) < 2:
                print("    Need ≥2 common channels across subjects — skipping group")
            else:
                # Concatenate DataFrames for each channel across subjects
                # Offset window numbers per subject to avoid collisions
                pooled_data = {}
                for ch in common_channels:
                    dfs = []
                    npz_list = []
                    npz_raw_list = []
                    win_offset = 0
                    for subj, (subj_data, _) in group_data_by_subject.items():
                        if ch not in subj_data:
                            continue
                        df = subj_data[ch]['tii_df'].copy()
                        max_win = df['window'].max() + 1 if len(df) > 0 else 0
                        df['window'] = df['window'] + win_offset
                        df['subject'] = subj
                        dfs.append(df)
                        npz_list.append(subj_data[ch]['npz'])
                        npz_raw_list.append(subj_data[ch].get('npz_raw') or subj_data[ch]['npz'])
                        win_offset += max_win

                    if dfs:
                        pooled_df = pd.concat(dfs, ignore_index=True)
                        # Merge NPZ arrays: concatenate 2D metric matrices
                        # along the window axis (axis=1), keep metadata from first
                        first_npz = npz_list[0]
                        pooled_npz = {key: np.asarray(first_npz[key])
                                       for key in first_npz.files
                                       } if hasattr(first_npz, 'files') else dict(first_npz)
                        # Identify 2D keys (n_tau × n_windows) to concatenate
                        _tau_len = len(pooled_npz.get('tau_sec', []))
                        _n_win = pooled_npz.get('windows', np.array([])).shape[0]
                        # Also concatenate 1D per-window arrays
                        _1d_window_keys = {'windows', 'time_min', 'stages',
                                           'above_windows'}
                        for key in list(pooled_npz.keys()):
                            arr = pooled_npz[key]
                            # 2D metric matrices (n_tau × n_windows)
                            if arr.ndim == 2 and arr.shape[0] == _tau_len and '_corr' not in key:
                                parts = [arr]
                                for other_npz in npz_list[1:]:
                                    if key in (other_npz.files if hasattr(other_npz, 'files')
                                               else other_npz):
                                        other_arr = np.asarray(other_npz[key])
                                        if other_arr.ndim == 2:
                                            parts.append(other_arr)
                                pooled_npz[key] = np.concatenate(parts, axis=1)
                            # 1D per-window arrays
                            elif key in _1d_window_keys and arr.ndim == 1 and arr.shape[0] == _n_win:
                                parts = [arr]
                                for other_npz in npz_list[1:]:
                                    if key in (other_npz.files if hasattr(other_npz, 'files')
                                               else other_npz):
                                        parts.append(np.asarray(other_npz[key]))
                                pooled_npz[key] = np.concatenate(parts)
                        pooled_data[ch] = {
                            'tii_df': pooled_df,
                            'npz': pooled_npz,
                            'npz_raw': _pool_npz_list(npz_raw_list),
                        }

                pooled_ch_list = [ch for ch in common_channels if ch in pooled_data]
                if len(pooled_ch_list) >= 2:
                    n_subj = len(group_data_by_subject)
                    total_win = sum(len(pooled_data[ch]['tii_df'])
                                    for ch in pooled_ch_list)
                    for ch in pooled_ch_list:
                        print(f"    {ch}: {len(pooled_data[ch]['tii_df'])} "
                              f"pooled windows")

                    group_dir = (RESULTS_DIR / "plots" / chash
                                 / "group_average" / "cross_channel")
                    group_dir.mkdir(parents=True, exist_ok=True)
                    print(f"  Generating group-average cross-channel plots "
                          f"({n_subj} subjects, {total_win} total windows) ...")
                    _generate_all_plots(pooled_data, pooled_ch_list,
                                        group_dir, force=args.force)
                else:
                    print("    Not enough pooled channels — skipping group")

    print(f"\n{'=' * 70}")
    print("CROSS-CHANNEL PLOTS DONE")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
