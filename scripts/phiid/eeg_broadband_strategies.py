"""
EEG Broadband PhiID with Autocorrelation Strategies
====================================================

Analyzes broadband EEG (no band separation) using PhiID with proper
autocorrelation handling strategies.

KEY INSIGHT:
Naive small-lag PhiID on autocorrelated signals (like EEG) will show
inflated redundancy that's just "smooth temporal continuity" - not
genuine information structure.

STRATEGIES:
1. NAIVE: Use all τ values including small lags (potentially confounded)
2. BEYOND_CORR: Only use τ ≥ τ_corr where autocorrelation < threshold
3. AR1_BASELINE: Subtract AR(1) surrogate PhiID to get "excess" structure

This script implements all three strategies and compares results.

Usage:
    python eeg_broadband_strategies.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
from scipy import signal as sig
from scipy.stats import zscore
import warnings
warnings.filterwarnings('ignore')

# Import PhiID internal functions (bypass calc_PhiID for Takens embedding)
from phyid.calculate import (
    _get_entropy_four_vec,
    _get_coinfo_four_vec,
    _get_redundancy_four_vec,
    _get_double_redundancy_four_vec,
    _get_atoms_four_vec
)

# Configuration
SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent.parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results" / "phiid" / "eeg_broadband_strategies"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# PhiID atom names (16 atoms)
ATOM_NAMES = [
    "rtr", "rtx", "rty", "rts",
    "xtr", "xtx", "xty", "xts",
    "ytr", "ytx", "yty", "yts",
    "str", "stx", "sty", "sts",
]

# Information Dynamics groupings
DYNAMICS_GROUPS = {
    'Storage': ['rtr', 'xtx', 'yty', 'sts'],
    'Copy': ['xtx', 'yty'],
    'Transfer': ['xty', 'ytx'],
    'Erasure': ['rtx', 'rty'],
    'Upward_causation': ['xts', 'yts', 'rts'],
    'Downward_causation': ['stx', 'sty', 'str'],
}

# IIT-inspired metrics (from Mediano et al. / goofi PhiID)
IIT_METRICS = {
    'Info_storage': ['xtx', 'yty', 'rtr', 'sts'],
    'Transfer_entropy': ['xty', 'xtr', 'str', 'sty'],
    'Causal_density': ['xtr', 'ytr', 'sty', 'str', 'str', 'xty', 'ytx', 'stx'],
    'Integrated_info': ['rts', 'xts', 'sts', 'sty', 'str', 'yts', 'ytx', 'stx', 'xty'],  # minus rtr
}


# =============================================================================
# SIGNAL PROCESSING
# =============================================================================

def highpass_filter(data, cutoff, fs, order=4):
    """Apply Butterworth highpass filter to remove DC drift."""
    nyq = 0.5 * fs
    high = max(0.001, min(cutoff / nyq, 0.99))
    b, a = sig.butter(order, high, btype='high')
    try:
        return sig.filtfilt(b, a, data)
    except:
        return sig.lfilter(b, a, data)


def lowpass_filter(data, cutoff, fs, order=4):
    """Apply Butterworth lowpass filter."""
    nyq = 0.5 * fs
    low = max(0.001, min(cutoff / nyq, 0.99))
    b, a = sig.butter(order, low, btype='low')
    try:
        return sig.filtfilt(b, a, data)
    except:
        return sig.lfilter(b, a, data)


# =============================================================================
# AUTOCORRELATION ANALYSIS
# =============================================================================

def estimate_correlation_time(signal, threshold=0.1, max_lag_frac=0.25):
    """
    Estimate the correlation time (τ_corr) of a signal.
    
    τ_corr is defined as the lag where autocorrelation drops below threshold.
    
    Parameters
    ----------
    signal : array
        Input time series
    threshold : float
        Autocorrelation threshold (default 0.1 = 10% correlation remaining)
    max_lag_frac : float
        Maximum fraction of signal length to check
        
    Returns
    -------
    tau_corr : int
        Correlation time in samples
    autocorr : array
        Full autocorrelation function
    """
    signal = np.asarray(signal, dtype=float)
    signal = signal - np.mean(signal)
    
    n = len(signal)
    max_lag = int(n * max_lag_frac)
    
    # Compute normalized autocorrelation
    autocorr = np.correlate(signal, signal, mode='full')
    autocorr = autocorr[n-1:n-1+max_lag] / autocorr[n-1]
    
    # Find where autocorrelation drops below threshold
    below_threshold = np.where(np.abs(autocorr) < threshold)[0]
    
    if len(below_threshold) > 0:
        tau_corr = below_threshold[0]
    else:
        tau_corr = max_lag
    
    return tau_corr, autocorr


def fit_ar1(signal):
    """
    Fit AR(1) model to signal.
    
    AR(1): x[t] = phi * x[t-1] + noise
    
    Returns
    -------
    phi : float
        AR(1) coefficient (lag-1 autocorrelation)
    sigma : float
        Noise standard deviation
    """
    signal = np.asarray(signal, dtype=float)
    signal = signal - np.mean(signal)
    
    n = len(signal)
    autocorr = np.correlate(signal, signal, mode='full')
    autocorr = autocorr[n-1:] / autocorr[n-1]
    
    phi = autocorr[1] if len(autocorr) > 1 else 0.0
    sigma = np.std(signal) * np.sqrt(max(0, 1 - phi**2))
    
    return phi, sigma


def generate_ar1_surrogate(n_samples, phi, sigma, seed=None):
    """Generate AR(1) surrogate with matched autocorrelation structure."""
    if seed is not None:
        np.random.seed(seed)
    
    noise = np.random.randn(n_samples) * sigma
    x = np.zeros(n_samples)
    x[0] = noise[0]
    
    for t in range(1, n_samples):
        x[t] = phi * x[t-1] + noise[t]
    
    return x


# =============================================================================
# PhiID COMPUTATION (Takens Embedding)
# =============================================================================

def takens_phiid(signal, tau_embed, kind='gaussian', redundancy='MMI'):
    """
    Compute PhiID using Takens delay embedding.
    
    Creates 4 vectors with perfectly regular spacing:
        p1 = x(t)       - "X past"
        p2 = x(t + τ)   - "Y past"
        t1 = x(t + 2τ)  - "X future"
        t2 = x(t + 3τ)  - "Y future"
    
    Parameters
    ----------
    signal : array
        1D time series
    tau_embed : int
        Embedding delay in samples
    kind : str
        'gaussian' for continuous data
    redundancy : str
        'MMI' or 'CCS'
        
    Returns
    -------
    atoms : dict
        Dictionary with all 16 PhiID atom values
    """
    N = len(signal) - 3 * tau_embed
    
    if N < 100:
        return None
    
    # Create 4D Takens embedding
    X = np.zeros((4, N))
    X[0] = signal[0:N]
    X[1] = signal[tau_embed:N+tau_embed]
    X[2] = signal[2*tau_embed:N+2*tau_embed]
    X[3] = signal[3*tau_embed:N+3*tau_embed]
    
    # Normalize
    if kind == 'gaussian':
        stds = np.std(X, axis=1, ddof=1, keepdims=True)
        stds = np.maximum(stds, 1e-10)
        X = X / stds
    
    try:
        # PhiID computation
        h_res = _get_entropy_four_vec(X, kind=kind)
        I_res = _get_coinfo_four_vec(h_res)
        R_res = _get_redundancy_four_vec(redundancy, I_res)
        
        calc_res = {"h_res": h_res, "I_res": I_res, "R_res": R_res}
        rtr = _get_double_redundancy_four_vec(redundancy, calc_res)
        calc_res["rtr"] = rtr
        
        atoms_res = _get_atoms_four_vec(calc_res)
        
        # Convert to scalar values
        atoms = {}
        for name in ATOM_NAMES:
            if name in atoms_res:
                val = np.nanmean(atoms_res[name])
                atoms[name] = val if np.isfinite(val) else 0.0
            else:
                atoms[name] = 0.0
        
        return atoms
        
    except Exception as e:
        return None


def compute_dynamics_metrics(atoms):
    """Compute high-level dynamics metrics from atoms."""
    metrics = {}
    
    for group_name, atom_list in DYNAMICS_GROUPS.items():
        metrics[group_name] = sum(atoms.get(a, 0) for a in atom_list)
    
    for metric_name, atom_list in IIT_METRICS.items():
        val = sum(atoms.get(a, 0) for a in atom_list)
        # Special case: Integrated info subtracts rtr
        if metric_name == 'Integrated_info':
            val -= atoms.get('rtr', 0)
        metrics[metric_name] = val
    
    return metrics


# =============================================================================
# STRATEGY IMPLEMENTATIONS
# =============================================================================

class LagStrategy:
    """Lag selection strategies."""
    NAIVE = 'naive'
    BEYOND_CORR = 'beyond_corr'
    AR1_BASELINE = 'ar1_baseline'
    ALL = [NAIVE, BEYOND_CORR, AR1_BASELINE]


def compute_phiid_naive(signal, tau_values, verbose=True):
    """
    Strategy: NAIVE
    Compute PhiID using all specified τ values, ignoring autocorrelation.
    """
    results = []
    
    for tau in tau_values:
        atoms = takens_phiid(signal, tau)
        if atoms is not None:
            row = {'tau': tau, 'strategy': LagStrategy.NAIVE}
            row.update(atoms)
            row.update(compute_dynamics_metrics(atoms))
            results.append(row)
    
    return pd.DataFrame(results)


def compute_phiid_beyond_correlation(signal, fs, tau_values_ms, threshold=0.1, verbose=True):
    """
    Strategy: BEYOND_CORR
    Only use τ values BEYOND the correlation time.
    
    This ensures time points being compared are statistically independent.
    """
    # Estimate correlation time
    tau_corr, autocorr = estimate_correlation_time(signal, threshold=threshold)
    tau_corr_ms = tau_corr / fs * 1000
    
    if verbose:
        print(f"    τ_corr = {tau_corr} samples ({tau_corr_ms:.1f} ms)")
    
    # Convert ms to samples and filter
    tau_values_samples = [max(1, int(t * fs / 1000)) for t in tau_values_ms]
    valid_taus = [t for t in tau_values_samples if t >= tau_corr]
    
    if verbose:
        print(f"    Valid τ values: {len(valid_taus)} of {len(tau_values_samples)}")
    
    if not valid_taus:
        if verbose:
            print(f"    Warning: No τ values beyond τ_corr, using largest available")
        valid_taus = tau_values_samples[-3:] if len(tau_values_samples) >= 3 else tau_values_samples
    
    results = []
    for tau in valid_taus:
        atoms = takens_phiid(signal, tau)
        if atoms is not None:
            row = {'tau': tau, 'tau_ms': tau / fs * 1000, 'strategy': LagStrategy.BEYOND_CORR, 'tau_corr': tau_corr}
            row.update(atoms)
            row.update(compute_dynamics_metrics(atoms))
            results.append(row)
    
    return pd.DataFrame(results), tau_corr, autocorr


def compute_phiid_ar1_baseline(signal, fs, tau_values_ms, n_surrogates=5, seed=42, verbose=True):
    """
    Strategy: AR1_BASELINE
    Compare actual PhiID to AR(1) surrogate baseline.
    
    Excess = Actual - Surrogate_mean
    Excess > 0 indicates genuine structure beyond linear autocorrelation.
    """
    n_samples = len(signal)
    
    # Fit AR(1) model
    phi, sigma = fit_ar1(signal)
    if verbose:
        print(f"    AR(1) φ = {phi:.3f}, σ = {sigma:.3f}")
    
    # Convert ms to samples
    tau_values_samples = [max(1, int(t * fs / 1000)) for t in tau_values_ms]
    
    # Compute actual PhiID
    actual_results = []
    for tau in tau_values_samples:
        atoms = takens_phiid(signal, tau)
        if atoms is not None:
            row = {'tau': tau, 'tau_ms': tau / fs * 1000}
            row.update(atoms)
            row.update(compute_dynamics_metrics(atoms))
            actual_results.append(row)
    
    df_actual = pd.DataFrame(actual_results)
    
    if len(df_actual) == 0:
        return pd.DataFrame(), df_actual, pd.DataFrame(), {'phi': phi, 'sigma': sigma}
    
    # Compute surrogate PhiID
    surrogate_atoms = {col: [] for col in ATOM_NAMES + list(DYNAMICS_GROUPS.keys()) + list(IIT_METRICS.keys())}
    
    for s in range(n_surrogates):
        surr = generate_ar1_surrogate(n_samples, phi, sigma, seed=seed + s)
        
        for tau in tau_values_samples:
            atoms = takens_phiid(surr, tau)
            if atoms is not None:
                metrics = compute_dynamics_metrics(atoms)
                for name in ATOM_NAMES:
                    surrogate_atoms[name].append(atoms.get(name, 0))
                for name in list(DYNAMICS_GROUPS.keys()) + list(IIT_METRICS.keys()):
                    surrogate_atoms[name].append(metrics.get(name, 0))
    
    # Compute surrogate means
    df_surrogate = df_actual.copy()
    n_taus = len(tau_values_samples)
    
    for col in ATOM_NAMES + list(DYNAMICS_GROUPS.keys()) + list(IIT_METRICS.keys()):
        if col in surrogate_atoms and len(surrogate_atoms[col]) >= n_taus:
            # Reshape to (n_surrogates, n_taus) and take mean across surrogates
            surr_array = np.array(surrogate_atoms[col]).reshape(n_surrogates, n_taus)
            df_surrogate[col] = np.mean(surr_array, axis=0)
    
    # Compute excess
    df_excess = df_actual.copy()
    df_excess['strategy'] = LagStrategy.AR1_BASELINE
    df_excess['ar1_phi'] = phi
    
    for col in ATOM_NAMES + list(DYNAMICS_GROUPS.keys()) + list(IIT_METRICS.keys()):
        if col in df_actual.columns and col in df_surrogate.columns:
            df_excess[f'{col}_actual'] = df_actual[col]
            df_excess[f'{col}_surrogate'] = df_surrogate[col]
            df_excess[col] = df_actual[col] - df_surrogate[col]
    
    return df_excess, df_actual, df_surrogate, {'phi': phi, 'sigma': sigma}


# =============================================================================
# ANALYSIS FUNCTIONS
# =============================================================================

def analyze_channel_all_strategies(signal, fs, channel_name, tau_values_ms, verbose=True):
    """
    Analyze a single channel with all three strategies.
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"ANALYZING: {channel_name}")
        print("="*60)
    
    results = {}
    
    # Estimate correlation time first
    tau_corr, autocorr = estimate_correlation_time(signal, threshold=0.1)
    results['tau_corr'] = tau_corr
    results['tau_corr_ms'] = tau_corr / fs * 1000
    results['autocorr'] = autocorr
    
    if verbose:
        print(f"\n  Correlation time: τ_corr = {tau_corr} samples ({tau_corr/fs*1000:.1f} ms)")
    
    # Convert ms to samples for naive
    tau_values_samples = [max(1, int(t * fs / 1000)) for t in tau_values_ms]
    
    # --- Strategy 1: NAIVE ---
    if verbose:
        print(f"\n  Strategy: NAIVE (all τ values)")
    df_naive = compute_phiid_naive(signal, tau_values_samples, verbose=False)
    results['naive'] = df_naive
    
    if verbose and len(df_naive) > 0:
        print(f"    Storage: {df_naive['Storage'].mean():.4f}, Transfer: {df_naive['Transfer'].mean():.4f}")
        print(f"    Copy: {df_naive['Copy'].mean():.4f}, Erasure: {df_naive['Erasure'].mean():.4f}")
        print(f"    Info_storage: {df_naive['Info_storage'].mean():.4f}, Integrated_info: {df_naive['Integrated_info'].mean():.4f}")
    
    # --- Strategy 2: BEYOND_CORR ---
    if verbose:
        print(f"\n  Strategy: BEYOND_CORR (τ ≥ τ_corr)")
    df_beyond, _, _ = compute_phiid_beyond_correlation(signal, fs, tau_values_ms, verbose=verbose)
    results['beyond_corr'] = df_beyond
    
    if verbose and len(df_beyond) > 0:
        print(f"    Storage: {df_beyond['Storage'].mean():.4f}, Transfer: {df_beyond['Transfer'].mean():.4f}")
        print(f"    Info_storage: {df_beyond['Info_storage'].mean():.4f}, Integrated_info: {df_beyond['Integrated_info'].mean():.4f}")
    
    # --- Strategy 3: AR1_BASELINE ---
    if verbose:
        print(f"\n  Strategy: AR1_BASELINE")
    df_excess, df_actual, df_surr, ar1_params = compute_phiid_ar1_baseline(
        signal, fs, tau_values_ms, n_surrogates=5, verbose=verbose
    )
    results['ar1_excess'] = df_excess
    results['ar1_actual'] = df_actual
    results['ar1_surrogate'] = df_surr
    results['ar1_params'] = ar1_params
    
    if verbose and len(df_excess) > 0:
        print(f"    EXCESS Storage: {df_excess['Storage'].mean():.4f}, Transfer: {df_excess['Transfer'].mean():.4f}")
        print(f"    EXCESS Info_storage: {df_excess['Info_storage'].mean():.4f}, Integrated_info: {df_excess['Integrated_info'].mean():.4f}")
    
    return results


def analyze_eeg_all_channels(eeg_data, fs, channels, tau_values_ms):
    """Analyze all channels with all strategies."""
    all_results = {}
    summary_rows = []
    
    for channel in channels:
        signal = zscore(eeg_data[channel].values)
        signal = highpass_filter(signal, 0.5, fs)  # Remove DC drift
        
        results = analyze_channel_all_strategies(signal, fs, channel, tau_values_ms)
        all_results[channel] = results
        
        # Collect summary
        naive = results['naive']
        beyond = results['beyond_corr']
        excess = results['ar1_excess']
        
        row = {
            'channel': channel,
            'tau_corr_ms': results['tau_corr_ms'],
            'ar1_phi': results['ar1_params']['phi'],
        }
        
        # Add metrics for each strategy - ALL metrics from both groups
        all_metrics = list(DYNAMICS_GROUPS.keys()) + list(IIT_METRICS.keys())
        for metric in all_metrics:
            row[f'naive_{metric}'] = naive[metric].mean() if len(naive) > 0 and metric in naive else np.nan
            row[f'beyond_{metric}'] = beyond[metric].mean() if len(beyond) > 0 and metric in beyond else np.nan
            row[f'excess_{metric}'] = excess[metric].mean() if len(excess) > 0 and metric in excess else np.nan
        
        summary_rows.append(row)
    
    df_summary = pd.DataFrame(summary_rows)
    return all_results, df_summary


# =============================================================================
# VISUALIZATION
# =============================================================================

def plot_strategy_comparison(df_summary, all_results, save_dir):
    """Compare strategies across channels - ALL metrics."""
    channels = df_summary['channel'].values
    n_channels = len(channels)
    x = np.arange(n_channels)
    width = 0.25
    
    # All metrics from both groups
    dynamics_metrics = list(DYNAMICS_GROUPS.keys())  # 6 metrics
    iit_metrics = list(IIT_METRICS.keys())  # 4 metrics
    all_metrics = dynamics_metrics + iit_metrics  # 10 total
    
    # Create large figure with all metrics
    n_metrics = len(all_metrics)
    n_cols = 5
    n_rows = (n_metrics + n_cols - 1) // n_cols  # Ceiling division
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 4 * n_rows))
    axes = axes.flatten()
    
    for idx, metric in enumerate(all_metrics):
        ax = axes[idx]
        
        col_naive = f'naive_{metric}'
        col_beyond = f'beyond_{metric}'
        col_excess = f'excess_{metric}'
        
        if col_naive not in df_summary.columns:
            ax.set_visible(False)
            continue
        
        naive = df_summary[col_naive].values
        beyond = df_summary[col_beyond].values
        excess = df_summary[col_excess].values
        
        ax.bar(x - width, naive, width, label='Naive', color='#3498db')
        ax.bar(x, beyond, width, label='Beyond τ_corr', color='#2ecc71')
        ax.bar(x + width, excess, width, label='AR1 Excess', color='#e74c3c')
        
        ax.set_ylabel('bits')
        ax.set_title(metric.replace('_', ' '))
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace('eeg-', '') for c in channels], rotation=45, ha='right')
        if idx == 0:
            ax.legend(fontsize=7)
        ax.axhline(0, color='black', linestyle='-', linewidth=0.5)
        ax.grid(axis='y', alpha=0.3)
    
    # Hide unused axes
    for idx in range(n_metrics, len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle('PhiID Autocorrelation Strategies: ALL Metrics\nEEG Broadband', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_dir / 'strategy_comparison_all_metrics.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir / 'strategy_comparison_all_metrics.png'}")
    
    # Also create autocorrelation plot separately
    fig, axes = plt.subplots(1, min(4, len(all_results)), figsize=(15, 4))
    if len(all_results) == 1:
        axes = [axes]
    
    plot_channels = list(all_results.keys())[:4]
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6']
    
    for i, channel in enumerate(plot_channels):
        ax = axes[i]
        autocorr = all_results[channel]['autocorr']
        tau_corr = all_results[channel]['tau_corr']
        
        ax.plot(autocorr[:min(200, len(autocorr))], color=colors[i], linewidth=2)
        ax.axhline(0.1, color='red', linestyle='--', label='Threshold (0.1)')
        ax.axhline(-0.1, color='red', linestyle='--')
        ax.axvline(tau_corr, color='green', linestyle='--', label=f'τ_corr={tau_corr}')
        ax.set_xlabel('Lag (samples)')
        ax.set_ylabel('Autocorrelation')
        ax.set_title(channel.replace('eeg-', ''))
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    
    plt.suptitle('EEG Channel Autocorrelation Functions', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_dir / 'autocorrelation_functions.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir / 'autocorrelation_functions.png'}")


def plot_ar1_baseline_detail(results, channel, save_dir):
    """Detailed AR1 baseline plot for one channel - ALL metrics."""
    df_actual = results['ar1_actual']
    df_surr = results['ar1_surrogate']
    df_excess = results['ar1_excess']
    tau_corr = results['tau_corr']
    ar1_params = results['ar1_params']
    
    if len(df_actual) == 0:
        return
    
    taus = df_actual['tau_ms'].values
    tau_corr_ms = tau_corr / 300 * 1000  # Convert to ms
    
    # All metrics
    dynamics_metrics = list(DYNAMICS_GROUPS.keys())
    iit_metrics = list(IIT_METRICS.keys())
    all_metrics = dynamics_metrics + iit_metrics
    
    # Create large figure
    n_metrics = len(all_metrics)
    n_cols = 5
    n_rows = (n_metrics + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 4 * n_rows))
    axes = axes.flatten()
    
    for idx, metric in enumerate(all_metrics):
        ax = axes[idx]
        
        if metric not in df_actual.columns:
            ax.set_visible(False)
            continue
        
        ax.plot(taus, df_actual[metric].values, 'o-', label='Actual', color='#3498db', linewidth=2)
        ax.plot(taus, df_surr[metric].values, 's--', label='AR1 Surrogate', color='gray', linewidth=2)
        ax.fill_between(taus, df_surr[metric].values, df_actual[metric].values, 
                        alpha=0.3, color='#e74c3c', label='Excess')
        
        ax.axvline(tau_corr_ms, color='green', linestyle='--', alpha=0.7, label='τ_corr')
        ax.set_xlabel('τ (ms)')
        ax.set_ylabel('bits')
        ax.set_title(metric.replace('_', ' '))
        if idx == 0:
            ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    
    # Hide unused axes
    for idx in range(n_metrics, len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle(f'{channel}: AR1 Baseline Comparison (ALL Metrics)\nφ={ar1_params["phi"]:.3f}, τ_corr={tau_corr} samples ({tau_corr_ms:.0f}ms)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    filename = f'ar1_detail_{channel.replace("eeg-", "").lower()}.png'
    plt.savefig(save_dir / filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir / filename}")
    
    # Additionally, plot individual atoms grouped
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    atom_sets = [
        (['rtr', 'xtx', 'yty', 'sts'], 'Storage (diagonal) Atoms'),
        (['xty', 'ytx'], 'Transfer Atoms'),
        (['str', 'stx', 'sty'], 'Downward Causation'),
        (['xts', 'yts', 'rts'], 'Upward Causation'),
        (['rtx', 'rty'], 'Erasure Atoms'),
        (['xtr', 'ytr'], 'Cross-redundancy'),
    ]
    
    for col, (atoms, title) in enumerate(atom_sets):
        ax = axes.flatten()[col]
        
        for atom in atoms:
            if atom in df_actual.columns:
                ax.plot(taus, df_actual[atom].values, 'o-', label=f'{atom} (actual)', linewidth=1.5)
                ax.plot(taus, df_surr[atom].values, '--', alpha=0.5, linewidth=1)
        
        ax.axvline(tau_corr_ms, color='green', linestyle='--', alpha=0.7)
        ax.set_xlabel('τ (ms)')
        ax.set_ylabel('bits')
        ax.set_title(title)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    
    plt.suptitle(f'{channel}: PhiID Atoms vs τ\nφ={ar1_params["phi"]:.3f}, τ_corr={tau_corr_ms:.0f}ms (green)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    filename = f'atoms_detail_{channel.replace("eeg-", "").lower()}.png'
    plt.savefig(save_dir / filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir / filename}")


def plot_tau_sweep_heatmap(results, channel, save_dir):
    """Plot PhiID atoms as heatmap across τ values."""
    df = results['ar1_actual']
    
    if len(df) == 0:
        return
    
    # Create atom matrix
    taus = df['tau_ms'].values
    atom_matrix = df[ATOM_NAMES].values.T
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    im = ax.imshow(atom_matrix, aspect='auto', cmap='RdBu_r')
    
    ax.set_yticks(range(len(ATOM_NAMES)))
    ax.set_yticklabels(ATOM_NAMES)
    ax.set_xticks(range(len(taus)))
    ax.set_xticklabels([f'{t:.0f}' for t in taus], rotation=45)
    ax.set_xlabel('τ (ms)')
    ax.set_ylabel('PhiID Atom')
    
    plt.colorbar(im, ax=ax, label='bits')
    
    # Mark τ_corr
    tau_corr_ms = results['tau_corr'] / 300 * 1000
    for i, t in enumerate(taus):
        if t >= tau_corr_ms:
            ax.axvline(i - 0.5, color='green', linestyle='--', linewidth=2, label='τ_corr')
            break
    
    plt.title(f'{channel}: PhiID Atoms vs τ\n(green line = τ_corr)', fontsize=12, fontweight='bold')
    plt.tight_layout()
    
    filename = f'tau_sweep_{channel.replace("eeg-", "").lower()}.png'
    plt.savefig(save_dir / filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir / filename}")


def plot_metric_decay_curves(results, channel, save_dir):
    """
    Clear visualization: Normalized decay curves for all metrics.
    
    Shows how each metric decays with lag τ, normalized to [0,1] for easy comparison.
    """
    df_actual = results['ar1_actual']
    df_surr = results['ar1_surrogate']
    tau_corr = results['tau_corr']
    ar1_params = results['ar1_params']
    
    if len(df_actual) == 0:
        return
    
    taus = df_actual['tau_ms'].values
    tau_corr_ms = tau_corr / 300 * 1000
    
    # Define distinct colors for metrics
    colors = {
        'Storage': '#1f77b4',
        'Copy': '#aec7e8', 
        'Transfer': '#ff7f0e',
        'Erasure': '#2ca02c',
        'Upward_causation': '#d62728',
        'Downward_causation': '#9467bd',
        'Info_storage': '#8c564b',
        'Transfer_entropy': '#e377c2',
        'Causal_density': '#7f7f7f',
        'Integrated_info': '#17becf',
    }
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # ---------- Panel 1: Raw values (log scale) ----------
    ax1 = axes[0]
    all_metrics = list(DYNAMICS_GROUPS.keys()) + list(IIT_METRICS.keys())
    
    for metric in all_metrics:
        if metric in df_actual.columns:
            values = df_actual[metric].values
            # Shift to positive for log scale
            values_pos = np.maximum(values, 1e-6)
            ax1.semilogy(taus, values_pos, 'o-', label=metric, color=colors[metric], 
                        linewidth=2, markersize=5, alpha=0.8)
    
    ax1.axvline(tau_corr_ms, color='black', linestyle='--', linewidth=2, alpha=0.7, label='τ_corr')
    ax1.set_xlabel('τ (ms)', fontsize=12)
    ax1.set_ylabel('bits (log scale)', fontsize=12)
    ax1.set_title('Raw Metric Values', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=8, loc='upper right', ncol=2)
    ax1.grid(alpha=0.3)
    ax1.set_xlim(0, max(taus) * 1.05)
    
    # ---------- Panel 2: Normalized decay (0-1) ----------
    ax2 = axes[1]
    
    for metric in all_metrics:
        if metric in df_actual.columns:
            values = df_actual[metric].values
            max_val = np.max(np.abs(values))
            if max_val > 1e-10:
                normalized = values / max_val
                ax2.plot(taus, normalized, 'o-', label=metric, color=colors[metric],
                        linewidth=2, markersize=5, alpha=0.8)
    
    ax2.axvline(tau_corr_ms, color='black', linestyle='--', linewidth=2, alpha=0.7)
    ax2.axhline(0, color='gray', linestyle='-', linewidth=0.5)
    ax2.set_xlabel('τ (ms)', fontsize=12)
    ax2.set_ylabel('Normalized (max=1)', fontsize=12)
    ax2.set_title('Normalized Decay Pattern', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=8, loc='upper right', ncol=2)
    ax2.grid(alpha=0.3)
    ax2.set_xlim(0, max(taus) * 1.05)
    ax2.set_ylim(-0.1, 1.1)
    
    # ---------- Panel 3: Excess over AR1 baseline ----------
    ax3 = axes[2]
    df_excess = results['ar1_excess']
    
    for metric in all_metrics:
        if metric in df_excess.columns:
            excess_vals = df_excess[metric].values
            ax3.plot(taus, excess_vals, 'o-', label=metric, color=colors[metric],
                    linewidth=2, markersize=5, alpha=0.8)
    
    ax3.axvline(tau_corr_ms, color='black', linestyle='--', linewidth=2, alpha=0.7)
    ax3.axhline(0, color='red', linestyle='-', linewidth=1.5, alpha=0.5)
    ax3.set_xlabel('τ (ms)', fontsize=12)
    ax3.set_ylabel('Excess (bits)', fontsize=12)
    ax3.set_title('Excess Over AR1 Baseline\n(>0 = genuine structure)', fontsize=14, fontweight='bold')
    ax3.legend(fontsize=8, loc='upper right', ncol=2)
    ax3.grid(alpha=0.3)
    ax3.set_xlim(0, max(taus) * 1.05)
    
    plt.suptitle(f'{channel}: Metric Behavior Across Lags\nφ={ar1_params["phi"]:.3f}, τ_corr={tau_corr_ms:.0f}ms',
                fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    filename = f'metric_decay_{channel.replace("eeg-", "").lower()}.png'
    plt.savefig(save_dir / filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir / filename}")


def plot_metrics_heatmap(results, channel, save_dir):
    """
    Heatmap: metrics × τ with normalized intensity.
    
    Easy visual scan of which metrics peak at which lags.
    """
    df_actual = results['ar1_actual']
    df_excess = results['ar1_excess']
    tau_corr = results['tau_corr']
    ar1_params = results['ar1_params']
    
    if len(df_actual) == 0:
        return
    
    taus = df_actual['tau_ms'].values
    tau_corr_ms = tau_corr / 300 * 1000
    
    all_metrics = list(DYNAMICS_GROUPS.keys()) + list(IIT_METRICS.keys())
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # ---------- Left: Actual values (normalized per metric) ----------
    ax1 = axes[0]
    
    actual_matrix = []
    for metric in all_metrics:
        if metric in df_actual.columns:
            values = df_actual[metric].values
            max_val = np.max(np.abs(values))
            if max_val > 1e-10:
                normalized = values / max_val
            else:
                normalized = values
            actual_matrix.append(normalized)
        else:
            actual_matrix.append(np.zeros(len(taus)))
    
    actual_matrix = np.array(actual_matrix)
    
    im1 = ax1.imshow(actual_matrix, aspect='auto', cmap='YlOrRd', vmin=0, vmax=1)
    ax1.set_yticks(range(len(all_metrics)))
    ax1.set_yticklabels([m.replace('_', '\n') for m in all_metrics], fontsize=10)
    ax1.set_xticks(range(len(taus)))
    ax1.set_xticklabels([f'{t:.0f}' for t in taus], rotation=45, ha='right')
    ax1.set_xlabel('τ (ms)', fontsize=12)
    ax1.set_title('Actual Values\n(normalized per metric)', fontsize=14, fontweight='bold')
    
    # Mark τ_corr
    for i, t in enumerate(taus):
        if t >= tau_corr_ms:
            ax1.axvline(i - 0.5, color='green', linestyle='--', linewidth=3)
            break
    
    plt.colorbar(im1, ax=ax1, label='Normalized value', shrink=0.7)
    
    # ---------- Right: Excess values ----------
    ax2 = axes[1]
    
    excess_matrix = []
    for metric in all_metrics:
        if metric in df_excess.columns:
            excess_matrix.append(df_excess[metric].values)
        else:
            excess_matrix.append(np.zeros(len(taus)))
    
    excess_matrix = np.array(excess_matrix)
    
    # Symmetric colormap centered at 0
    vmax = np.max(np.abs(excess_matrix))
    im2 = ax2.imshow(excess_matrix, aspect='auto', cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    ax2.set_yticks(range(len(all_metrics)))
    ax2.set_yticklabels([m.replace('_', '\n') for m in all_metrics], fontsize=10)
    ax2.set_xticks(range(len(taus)))
    ax2.set_xticklabels([f'{t:.0f}' for t in taus], rotation=45, ha='right')
    ax2.set_xlabel('τ (ms)', fontsize=12)
    ax2.set_title('Excess Over AR1 Baseline\n(blue=negative, red=positive)', fontsize=14, fontweight='bold')
    
    # Mark τ_corr
    for i, t in enumerate(taus):
        if t >= tau_corr_ms:
            ax2.axvline(i - 0.5, color='black', linestyle='--', linewidth=3)
            break
    
    plt.colorbar(im2, ax=ax2, label='Excess (bits)', shrink=0.7)
    
    plt.suptitle(f'{channel}: Metric Heatmaps vs τ\nφ={ar1_params["phi"]:.3f} | Green/Black line = τ_corr ({tau_corr_ms:.0f}ms)',
                fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    filename = f'metrics_heatmap_{channel.replace("eeg-", "").lower()}.png'
    plt.savefig(save_dir / filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir / filename}")


def plot_excess_summary(all_results, save_dir):
    """
    Summary: Mean excess per metric across all channels and lags beyond τ_corr.
    
    Shows which metrics show genuine structure beyond autocorrelation.
    """
    all_metrics = list(DYNAMICS_GROUPS.keys()) + list(IIT_METRICS.keys())
    
    # Collect mean excess for each channel
    channel_excess = {}
    for channel, results in all_results.items():
        df_excess = results['ar1_excess']
        tau_corr = results['tau_corr']
        taus = df_excess['tau_ms'].values
        tau_corr_ms = tau_corr / 300 * 1000
        
        # Only use lags beyond τ_corr
        mask = taus >= tau_corr_ms
        
        excess_means = {}
        for metric in all_metrics:
            if metric in df_excess.columns:
                if mask.sum() > 0:
                    excess_means[metric] = df_excess.loc[mask, metric].mean()
                else:
                    excess_means[metric] = df_excess[metric].iloc[-3:].mean() if len(df_excess) >= 3 else 0
        
        channel_excess[channel] = excess_means
    
    # Create DataFrame
    df_excess_summary = pd.DataFrame(channel_excess).T
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Left: Bar chart of mean excess per metric
    ax1 = axes[0]
    metric_means = df_excess_summary.mean()
    metric_stds = df_excess_summary.std()
    
    colors = ['#1f77b4' if v >= 0 else '#d62728' for v in metric_means.values]
    bars = ax1.bar(range(len(metric_means)), metric_means.values, color=colors, alpha=0.8)
    ax1.errorbar(range(len(metric_means)), metric_means.values, yerr=metric_stds.values,
                fmt='none', color='black', capsize=3)
    
    ax1.set_xticks(range(len(all_metrics)))
    ax1.set_xticklabels([m.replace('_', '\n') for m in all_metrics], rotation=45, ha='right', fontsize=10)
    ax1.axhline(0, color='red', linestyle='-', linewidth=1.5)
    ax1.set_ylabel('Mean Excess (bits)', fontsize=12)
    ax1.set_title('Mean Excess Over AR1 Baseline\n(beyond τ_corr, all channels)', fontsize=14, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    
    # Right: Heatmap by channel
    ax2 = axes[1]
    
    vmax = np.nanmax(np.abs(df_excess_summary.values))
    im = ax2.imshow(df_excess_summary.values, aspect='auto', cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    
    ax2.set_yticks(range(len(df_excess_summary)))
    ax2.set_yticklabels([c.replace('eeg-', '') for c in df_excess_summary.index], fontsize=11)
    ax2.set_xticks(range(len(all_metrics)))
    ax2.set_xticklabels([m.replace('_', '\n') for m in all_metrics], rotation=45, ha='right', fontsize=10)
    ax2.set_title('Excess by Channel\n(blue=negative, red=positive)', fontsize=14, fontweight='bold')
    
    plt.colorbar(im, ax=ax2, label='Excess (bits)', shrink=0.8)
    
    plt.suptitle('Genuine Information Structure Beyond Autocorrelation', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    plt.savefig(save_dir / 'excess_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir / 'excess_summary.png'}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("="*70)
    print("EEG BROADBAND PhiID WITH AUTOCORRELATION STRATEGIES")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    
    # Find EEG file
    eeg_files = list(DATA_DIR.glob("*eeg*.csv")) + list(DATA_DIR.glob("*dsi*.csv"))
    if not eeg_files:
        print("ERROR: No EEG files found in data/")
        return
    
    eeg_file = eeg_files[0]
    print(f"\nLoading: {eeg_file.name}")
    
    # Load data
    df = pd.read_csv(eeg_file)
    
    # Parameters
    FS = 300  # Sampling frequency
    MAX_SAMPLES = 50000  # ~166 seconds
    
    # τ values to test (in milliseconds)
    # Wide range from fast (10ms) to slow (2000ms)
    TAU_VALUES_MS = [
        10, 20, 30, 50, 75, 100,        # Fast (gamma/beta timescales)
        150, 200, 300, 500,              # Medium (alpha/theta)
        750, 1000, 1500, 2000,           # Slow (delta/cognitive)
    ]
    
    # Find EEG channels
    eeg_cols = [c for c in df.columns if 'eeg' in c.lower()]
    if not eeg_cols:
        eeg_cols = [c for c in df.columns if c not in ['timestamp', 'time', 'sample']]
    
    # Select key channels
    KEY_CHANNELS = ['eeg-Fz', 'eeg-Cz', 'eeg-O1', 'eeg-T3']
    channels = [c for c in KEY_CHANNELS if c in eeg_cols]
    if not channels:
        channels = eeg_cols[:4]
    
    # Subsample
    df = df.iloc[:MAX_SAMPLES]
    
    print(f"\nParameters:")
    print(f"  Samples: {len(df)} ({len(df)/FS:.1f}s)")
    print(f"  Sampling rate: {FS} Hz")
    print(f"  τ values (ms): {TAU_VALUES_MS}")
    print(f"  Channels: {channels}")
    print(f"\nStrategies:")
    print(f"  1. NAIVE: All τ values (potentially confounded)")
    print(f"  2. BEYOND_CORR: τ ≥ τ_corr only (conservative)")
    print(f"  3. AR1_BASELINE: Excess over AR(1) surrogate")
    
    # Run analysis
    all_results, df_summary = analyze_eeg_all_channels(df, FS, channels, TAU_VALUES_MS)
    
    # Save summary
    df_summary.to_csv(RESULTS_DIR / 'strategy_summary.csv', index=False)
    print(f"\nSaved: {RESULTS_DIR / 'strategy_summary.csv'}")
    
    # Print summary table
    print("\n" + "="*70)
    print("SUMMARY: Strategy Comparison")
    print("="*70)
    print(df_summary.to_string(index=False))
    
    # Generate plots
    print("\nGenerating visualizations...")
    
    plot_strategy_comparison(df_summary, all_results, RESULTS_DIR)
    
    for channel in channels:
        # Clearer visualizations
        plot_metric_decay_curves(all_results[channel], channel, RESULTS_DIR)
        plot_metrics_heatmap(all_results[channel], channel, RESULTS_DIR)
        # Detailed views
        plot_ar1_baseline_detail(all_results[channel], channel, RESULTS_DIR)
        plot_tau_sweep_heatmap(all_results[channel], channel, RESULTS_DIR)
    
    # Summary across all channels
    plot_excess_summary(all_results, RESULTS_DIR)
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)
    print(f"\nResults saved to: {RESULTS_DIR}")
    print(f"\nFiles created:")
    for f in sorted(RESULTS_DIR.glob("*")):
        print(f"  - {f.name}")
    print(f"\nFinished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
