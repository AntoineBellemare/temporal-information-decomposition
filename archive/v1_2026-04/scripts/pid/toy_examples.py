"""
Temporal PID Analysis Script
=============================

This script investigates the temporal structure of information using 
Partial Information Decomposition (PID) on time-delay embeddings.

Following Pedro Mediano's recommended progression:
1. Discrete logic gates with known ground truth (COPY vs XOR)
2. Simple AR/VAR processes
3. Lag sweeps to map temporal structure

Results are saved to the 'results/' directory.
Figures are saved to the 'figures/' directory.

Usage:
    python temporal_pid_analysis.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from pathlib import Path
import json
from datetime import datetime

import dit
from dit.pid import PID_MMI, PID_BROJA, PID_CCS
from dit import Distribution
from dit.pid.distributions import bivariates

# Set display options
dit.ditParams['print.exact'] = dit.ditParams['repr.print'] = True

# Create output directories
SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent.parent  # Go up from scripts/pid/ to project root
RESULTS_DIR = PROJECT_DIR / "results" / "pid" / "toy_systems"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def generate_random_binary(n_samples=1000, seed=42):
    """Generate IID random binary sequence."""
    np.random.seed(seed)
    return np.random.randint(0, 2, n_samples)


def generate_copy_process(n_samples=1000, seed=42):
    """
    Generate a process with high redundancy across lags.
    Uses 95% copy / 5% random flip to avoid degenerate constant sequences.
    """
    np.random.seed(seed)
    x = np.zeros(n_samples, dtype=int)
    x[0] = np.random.randint(2)
    for t in range(1, n_samples):
        if np.random.rand() < 0.05:
            x[t] = np.random.randint(2)
        else:
            x[t] = x[t-1]
    return x


def generate_xor_process(n_samples=1000, seed=42):
    """Generate XOR process: x_t = x_{t-1} XOR x_{t-2}"""
    np.random.seed(seed)
    x = np.zeros(n_samples, dtype=int)
    x[0] = np.random.randint(2)
    x[1] = np.random.randint(2)
    for t in range(2, n_samples):
        x[t] = x[t-1] ^ x[t-2]
    return x


def generate_noisy_copy_process(n_samples=1000, noise_prob=0.1, seed=42):
    """Generate noisy copy: x_t = x_{t-1} with probability (1-noise_prob)"""
    np.random.seed(seed)
    x = np.zeros(n_samples, dtype=int)
    x[0] = np.random.randint(2)
    for t in range(1, n_samples):
        if np.random.rand() < noise_prob:
            x[t] = 1 - x[t-1]
        else:
            x[t] = x[t-1]
    return x


def generate_ar2_process(n_samples=1000, a1=0.3, a2=0.5, noise_std=0.5, seed=42):
    """Generate AR(2) process: x_t = a1*x_{t-1} + a2*x_{t-2} + noise"""
    np.random.seed(seed)
    x = np.zeros(n_samples)
    x[0] = np.random.randn()
    x[1] = np.random.randn()
    for t in range(2, n_samples):
        x[t] = a1 * x[t-1] + a2 * x[t-2] + noise_std * np.random.randn()
    return x


def generate_mixed_timescale(n_samples=10000, seed=42):
    """
    Generate a process with multiple timescales:
    x_t = 0.4*x_{t-1} + 0.3*x_{t-3} + noise
    """
    np.random.seed(seed)
    x = np.zeros(n_samples)
    for i in range(4):
        x[i] = np.random.randn()
    for t in range(4, n_samples):
        x[t] = 0.4 * x[t-1] + 0.3 * x[t-3] + 0.4 * np.random.randn()
    return x


def generate_hierarchical_timescales(n_samples=20000, seed=42):
    """
    Generate a process with SEPARATED redundancy and synergy:
    
    - MEMORY at short timescales: x_t depends on x_{t-1} (creates redundancy at lags 1,2,3)
    - XOR at longer timescales: x_t also depends on x_{t-5} XOR x_{t-6} (creates synergy at 5,6)
    
    This should produce:
    - Redundancy peak at (1,2) or (1,3)
    - Synergy peak at (5,6)
    """
    np.random.seed(seed)
    x = np.zeros(n_samples, dtype=int)
    
    # Initialize
    for i in range(7):
        x[i] = np.random.randint(2)
    
    for t in range(7, n_samples):
        # 60% of the time: copy from lag-1 (creates redundancy in short lags)
        # 30% of the time: XOR of lag-5 and lag-6 (creates synergy in long lags)  
        # 10% of the time: random (noise)
        r = np.random.rand()
        if r < 0.6:
            x[t] = x[t-1]  # COPY → redundancy at nearby lags
        elif r < 0.9:
            x[t] = x[t-5] ^ x[t-6]  # XOR → synergy at lags 5,6
        else:
            x[t] = np.random.randint(2)  # noise
    
    return x


def discretize_timeseries(x, n_bins=4, method='quantile'):
    """Discretize continuous time series into symbols."""
    if method == 'quantile':
        percentiles = np.linspace(0, 100, n_bins + 1)
        bins = np.percentile(x, percentiles)
        bins[0] -= 1e-10
        bins[-1] += 1e-10
    else:
        bins = np.linspace(x.min() - 1e-10, x.max() + 1e-10, n_bins + 1)
    return np.digitize(x, bins[1:-1])


def build_embedding_distribution(x, lags=[1, 2]):
    """
    Build a dit Distribution from time series with specified lags.
    Sources: x[t - lag] for each lag
    Target: x[t]
    """
    max_lag = max(lags)
    n = len(x)
    
    outcomes = []
    for t in range(max_lag, n):
        outcome = tuple(x[t - lag] for lag in lags) + (x[t],)
        outcomes.append(''.join(map(str, outcome)))
    
    counts = Counter(outcomes)
    total = sum(counts.values())
    
    outcomes_list = list(counts.keys())
    probs = [counts[o] / total for o in outcomes_list]
    
    return Distribution(outcomes_list, probs)


def compute_pid_summary(dist, pid_class=PID_MMI):
    """Extract key PID values from a distribution."""
    pid = pid_class(dist)
    
    summary = {'redundancy': 0.0, 'unique_0': 0.0, 'unique_1': 0.0, 'synergy': 0.0}
    
    # Use get_pi() method which works with both local and pip-installed dit
    for node in pid._lattice:
        try:
            val = float(pid.get_pi(node))
        except:
            val = 0.0
        
        # Identify node type by structure
        if len(node) == 2 and all(len(n) == 1 for n in node):
            summary['redundancy'] = val
        elif len(node) == 1 and len(node[0]) == 2:
            summary['synergy'] = val
        elif node == ((0,),):
            summary['unique_0'] = val
        elif node == ((1,),):
            summary['unique_1'] = val
    
    return summary


# =============================================================================
# AUTOCORRELATION STRATEGIES
# =============================================================================

def estimate_correlation_time(signal, threshold=0.1, max_lag_frac=0.25):
    """
    Estimate the correlation time of a signal.
    
    The correlation time (τ_corr) is defined as the lag at which the
    autocorrelation drops below a threshold.
    
    Parameters:
    -----------
    signal : array-like
        Input time series
    threshold : float
        Autocorrelation threshold (default 0.1 = 10% correlation remaining)
    max_lag_frac : float
        Maximum fraction of signal length to check
        
    Returns:
    --------
    tau_corr : int
        Correlation time in samples
    autocorr : array
        Full autocorrelation function (for plotting)
    """
    signal = np.asarray(signal, dtype=float)
    signal = signal - np.mean(signal)
    
    n = len(signal)
    max_lag = int(n * max_lag_frac)
    
    # Compute normalized autocorrelation
    autocorr = np.correlate(signal, signal, mode='full')
    autocorr = autocorr[n-1:n-1+max_lag] / autocorr[n-1]  # Normalize and take positive lags
    
    # Find where autocorrelation drops below threshold
    below_threshold = np.where(np.abs(autocorr) < threshold)[0]
    
    if len(below_threshold) > 0:
        tau_corr = below_threshold[0]
    else:
        tau_corr = max_lag  # Never drops below threshold
    
    return tau_corr, autocorr


def fit_ar1(signal):
    """
    Fit AR(1) model to signal and return coefficient.
    
    AR(1): x[t] = phi * x[t-1] + noise
    
    Returns:
    --------
    phi : float
        AR(1) coefficient (lag-1 autocorrelation)
    sigma : float
        Noise standard deviation
    """
    signal = np.asarray(signal, dtype=float)
    signal = signal - np.mean(signal)
    
    # Lag-1 autocorrelation = AR(1) coefficient
    n = len(signal)
    autocorr = np.correlate(signal, signal, mode='full')
    autocorr = autocorr[n-1:] / autocorr[n-1]  # Normalize
    
    phi = autocorr[1] if len(autocorr) > 1 else 0.0
    
    # Noise variance: Var(residual) = Var(x) * (1 - phi^2)
    sigma = np.std(signal) * np.sqrt(max(0, 1 - phi**2))
    
    return phi, sigma


def generate_ar1_surrogate(n_samples, phi, sigma, seed=None):
    """
    Generate AR(1) surrogate with matched autocorrelation structure.
    
    This serves as a null model for "what would PID look like if the
    signal were just linear autocorrelation with no higher-order structure?"
    """
    if seed is not None:
        np.random.seed(seed)
    
    noise = np.random.randn(n_samples) * sigma
    x = np.zeros(n_samples)
    x[0] = noise[0]
    
    for t in range(1, n_samples):
        x[t] = phi * x[t-1] + noise[t]
    
    return x


# =============================================================================
# STRATEGY-BASED LAG SELECTION
# =============================================================================

class LagStrategy:
    """Base class for lag selection strategies."""
    
    NAIVE = 'naive'              # Fixed small lags, ignores autocorrelation
    BEYOND_CORR = 'beyond_corr'  # Lags beyond correlation time
    AR1_BASELINE = 'ar1_baseline'  # Compare to AR(1) surrogate
    ALL = [NAIVE, BEYOND_CORR, AR1_BASELINE]


def compute_pid_naive(signal_discrete, lags=[1, 2]):
    """
    Strategy: NAIVE
    Compute PID using fixed small lags, ignoring autocorrelation.
    
    This is the original approach - simple but potentially confounded.
    """
    dist = build_embedding_distribution(signal_discrete, lags=lags)
    pid = compute_pid_summary(dist)
    pid['strategy'] = LagStrategy.NAIVE
    pid['lag1'] = lags[0]
    pid['lag2'] = lags[1]
    return pid


def compute_pid_beyond_correlation(signal, n_bins=4, n_lags=8, threshold=0.1):
    """
    Strategy: BEYOND_CORR
    Compute PID using lags BEYOND the correlation time.
    
    This ensures the time points being compared are statistically independent
    (autocorrelation ≈ 0), not just smooth continuations of each other.
    
    Returns:
    --------
    DataFrame with PID values at lags beyond correlation time
    """
    signal = np.asarray(signal, dtype=float)
    
    # Estimate correlation time
    tau_corr, autocorr = estimate_correlation_time(signal, threshold=threshold)
    
    # Discretize
    signal_disc = discretize_timeseries(signal, n_bins=n_bins)
    
    # Define lags starting from tau_corr
    min_lag = max(tau_corr, 1)
    max_lag = min(len(signal) // 4, min_lag * 10)
    
    if max_lag <= min_lag:
        return pd.DataFrame(), tau_corr, autocorr
    
    lags = np.unique(np.geomspace(min_lag, max_lag, n_lags).astype(int))
    
    results = []
    
    for i, lag1 in enumerate(lags[:-1]):
        for lag2 in lags[i+1:]:
            max_lag_pair = max(lag1, lag2)
            
            if len(signal_disc) <= max_lag_pair:
                continue
            
            try:
                dist = build_embedding_distribution(signal_disc, lags=[lag1, lag2])
                pid = compute_pid_summary(dist)
                pid['strategy'] = LagStrategy.BEYOND_CORR
                pid['lag1'] = lag1
                pid['lag2'] = lag2
                pid['tau_corr'] = tau_corr
                results.append(pid)
            except:
                continue
    
    return pd.DataFrame(results), tau_corr, autocorr


def compute_pid_within_correlation(signal, n_bins=4, n_lags=8, threshold=0.1):
    """
    Compute PID using lags WITHIN the correlation time.
    
    These lags are where autocorrelation is still significant.
    Useful for comparison with beyond_correlation strategy.
    """
    signal = np.asarray(signal, dtype=float)
    
    # Estimate correlation time
    tau_corr, autocorr = estimate_correlation_time(signal, threshold=threshold)
    
    # Discretize
    signal_disc = discretize_timeseries(signal, n_bins=n_bins)
    
    # Use lags within tau_corr
    max_lag = max(tau_corr, 2)
    lags = np.unique(np.geomspace(1, max_lag, n_lags).astype(int))
    
    results = []
    
    for i, lag1 in enumerate(lags[:-1]):
        for lag2 in lags[i+1:]:
            if len(signal_disc) <= lag2:
                continue
            
            try:
                dist = build_embedding_distribution(signal_disc, lags=[lag1, lag2])
                pid = compute_pid_summary(dist)
                pid['strategy'] = 'within_corr'
                pid['lag1'] = lag1
                pid['lag2'] = lag2
                pid['tau_corr'] = tau_corr
                results.append(pid)
            except:
                continue
    
    return pd.DataFrame(results), tau_corr


def compute_pid_ar1_baseline(signal, n_bins=4, max_lag=10, n_surrogates=5, seed=42):
    """
    Strategy: AR1_BASELINE
    Compare actual PID to AR(1) surrogate baseline.
    
    For each lag pair, compute:
    - Actual PID from the real signal
    - Mean PID from AR(1) surrogates with matched autocorrelation
    - Excess PID = Actual - Surrogate mean
    
    Excess > 0 indicates genuine structure beyond linear autocorrelation.
    """
    signal = np.asarray(signal, dtype=float)
    n_samples = len(signal)
    
    # Fit AR(1) model
    phi, sigma = fit_ar1(signal)
    
    # Discretize original signal
    signal_disc = discretize_timeseries(signal, n_bins=n_bins)
    
    # Compute actual PID
    actual_results = []
    for lag1 in range(1, max_lag):
        for lag2 in range(lag1 + 1, max_lag + 1):
            try:
                dist = build_embedding_distribution(signal_disc, lags=[lag1, lag2])
                pid = compute_pid_summary(dist)
                pid['lag1'] = lag1
                pid['lag2'] = lag2
                actual_results.append(pid)
            except:
                continue
    
    df_actual = pd.DataFrame(actual_results)
    
    # Compute surrogate PIDs
    surrogate_pids = {m: [] for m in ['redundancy', 'synergy', 'unique_0', 'unique_1']}
    
    for s in range(n_surrogates):
        surr = generate_ar1_surrogate(n_samples, phi, sigma, seed=seed + s)
        surr_disc = discretize_timeseries(surr, n_bins=n_bins)
        
        surr_results = []
        for lag1 in range(1, max_lag):
            for lag2 in range(lag1 + 1, max_lag + 1):
                try:
                    dist = build_embedding_distribution(surr_disc, lags=[lag1, lag2])
                    pid = compute_pid_summary(dist)
                    pid['lag1'] = lag1
                    pid['lag2'] = lag2
                    surr_results.append(pid)
                except:
                    continue
        
        df_surr = pd.DataFrame(surr_results)
        for m in surrogate_pids.keys():
            surrogate_pids[m].append(df_surr[m].values)
    
    # Compute mean surrogate
    df_surrogate = df_actual.copy()
    for m in surrogate_pids.keys():
        surr_arrays = surrogate_pids[m]
        if len(surr_arrays) > 0 and len(surr_arrays[0]) == len(df_actual):
            df_surrogate[m] = np.mean(surr_arrays, axis=0)
    
    # Compute excess
    df_excess = df_actual.copy()
    for m in ['redundancy', 'synergy', 'unique_0', 'unique_1']:
        df_excess[f'{m}_actual'] = df_actual[m]
        df_excess[f'{m}_surrogate'] = df_surrogate[m]
        df_excess[m] = df_actual[m] - df_surrogate[m]  # Excess
    
    df_excess['strategy'] = LagStrategy.AR1_BASELINE
    df_excess['ar1_phi'] = phi
    df_excess['ar1_sigma'] = sigma
    
    return df_excess, df_actual, df_surrogate, {'phi': phi, 'sigma': sigma}


# =============================================================================
# MODULAR ANALYSIS WITH STRATEGIES
# =============================================================================

def analyze_with_all_strategies(signal, signal_name, n_bins=4, max_lag=10, 
                                 n_surrogates=3, verbose=True):
    """
    Analyze a signal using ALL lag selection strategies.
    
    Returns results for comparison across strategies.
    """
    results = {}
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"ANALYZING: {signal_name}")
        print("="*60)
    
    # Estimate correlation time
    tau_corr, autocorr = estimate_correlation_time(signal)
    if verbose:
        print(f"  Correlation time: τ_corr = {tau_corr} samples")
    
    # Discretize once
    signal_disc = discretize_timeseries(signal, n_bins=n_bins)
    
    # --- Strategy 1: NAIVE (fixed lags [1,2]) ---
    pid_naive = compute_pid_naive(signal_disc, lags=[1, 2])
    results['naive'] = pd.DataFrame([pid_naive])
    if verbose:
        print(f"\n  NAIVE (lags 1,2):")
        print(f"    Redundancy: {pid_naive['redundancy']:.4f}")
        print(f"    Synergy:    {pid_naive['synergy']:.4f}")
    
    # --- Strategy 2: BEYOND_CORR ---
    df_beyond, _, _ = compute_pid_beyond_correlation(signal, n_bins=n_bins)
    results['beyond_corr'] = df_beyond
    if verbose and len(df_beyond) > 0:
        print(f"\n  BEYOND CORRELATION (lags ≥ {tau_corr}):")
        print(f"    Mean Redundancy: {df_beyond['redundancy'].mean():.4f}")
        print(f"    Mean Synergy:    {df_beyond['synergy'].mean():.4f}")
    
    # --- Strategy 3: AR1_BASELINE ---
    df_excess, df_actual, df_surr, ar1_params = compute_pid_ar1_baseline(
        signal, n_bins=n_bins, max_lag=max_lag, n_surrogates=n_surrogates
    )
    results['ar1_excess'] = df_excess
    results['ar1_actual'] = df_actual
    results['ar1_surrogate'] = df_surr
    results['ar1_params'] = ar1_params
    
    if verbose:
        print(f"\n  AR1 BASELINE (φ={ar1_params['phi']:.3f}):")
        print(f"    Mean Actual Redundancy:  {df_actual['redundancy'].mean():.4f}")
        print(f"    Mean Surrog Redundancy:  {df_surr['redundancy'].mean():.4f}")
        print(f"    Mean EXCESS Redundancy:  {df_excess['redundancy'].mean():.4f}")
        print(f"    Mean Actual Synergy:     {df_actual['synergy'].mean():.4f}")
        print(f"    Mean Surrog Synergy:     {df_surr['synergy'].mean():.4f}")
        print(f"    Mean EXCESS Synergy:     {df_excess['synergy'].mean():.4f}")
    
    # Add metadata
    results['tau_corr'] = tau_corr
    results['autocorr'] = autocorr
    results['signal_name'] = signal_name
    
    return results


def analyze_continuous_processes_with_strategies(n_samples=10000, n_bins=4, max_lag=10):
    """
    Analyze continuous processes (AR, mixed-timescale) with all strategies.
    
    These are the processes most affected by autocorrelation confounds.
    """
    print("\n" + "="*70)
    print("CONTINUOUS PROCESSES WITH AUTOCORRELATION STRATEGIES")
    print("="*70)
    
    all_results = {}
    summary_rows = []
    
    # Test processes
    processes = [
        ('AR1_phi0.3', generate_ar2_process(n_samples, a1=0.3, a2=0.0)),
        ('AR1_phi0.7', generate_ar2_process(n_samples, a1=0.7, a2=0.0)),
        ('AR1_phi0.9', generate_ar2_process(n_samples, a1=0.9, a2=0.0)),
        ('AR2_balanced', generate_ar2_process(n_samples, a1=0.4, a2=0.4)),
        ('mixed_timescale', generate_mixed_timescale(n_samples)),
    ]
    
    for name, signal in processes:
        results = analyze_with_all_strategies(signal, name, n_bins=n_bins, 
                                               max_lag=max_lag, verbose=True)
        all_results[name] = results
        
        # Collect summary (only numeric columns for mean)
        naive_pid = results['naive'].iloc[0] if len(results['naive']) > 0 else {}
        beyond_mean = results['beyond_corr'].select_dtypes(include='number').mean() if len(results['beyond_corr']) > 0 else {}
        excess_mean = results['ar1_excess'].select_dtypes(include='number').mean() if len(results['ar1_excess']) > 0 else {}
        
        summary_rows.append({
            'process': name,
            'tau_corr': results['tau_corr'],
            'naive_red': naive_pid.get('redundancy', np.nan),
            'naive_syn': naive_pid.get('synergy', np.nan),
            'beyond_red': beyond_mean.get('redundancy', np.nan),
            'beyond_syn': beyond_mean.get('synergy', np.nan),
            'excess_red': excess_mean.get('redundancy', np.nan),
            'excess_syn': excess_mean.get('synergy', np.nan),
        })
    
    df_summary = pd.DataFrame(summary_rows)
    
    print("\n" + "="*70)
    print("SUMMARY: Comparing Strategies")
    print("="*70)
    print(df_summary.to_string(index=False))
    
    return df_summary, all_results


def plot_strategy_comparison(summary_df, all_results, filename='strategy_comparison.png'):
    """
    Visualize the comparison of strategies across processes.
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    processes = summary_df['process'].values
    x = np.arange(len(processes))
    width = 0.25
    
    # --- Row 1: Redundancy ---
    ax = axes[0, 0]
    ax.bar(x - width, summary_df['naive_red'], width, label='Naive', color='#3498db')
    ax.bar(x, summary_df['beyond_red'], width, label='Beyond τ_corr', color='#2ecc71')
    ax.bar(x + width, summary_df['excess_red'], width, label='AR1 Excess', color='#e74c3c')
    ax.set_ylabel('Redundancy (bits)')
    ax.set_title('Redundancy by Strategy')
    ax.set_xticks(x)
    ax.set_xticklabels(processes, rotation=45, ha='right')
    ax.legend()
    ax.axhline(0, color='black', linestyle='-', linewidth=0.5)
    ax.grid(axis='y', alpha=0.3)
    
    # --- Synergy ---
    ax = axes[0, 1]
    ax.bar(x - width, summary_df['naive_syn'], width, label='Naive', color='#3498db')
    ax.bar(x, summary_df['beyond_syn'], width, label='Beyond τ_corr', color='#2ecc71')
    ax.bar(x + width, summary_df['excess_syn'], width, label='AR1 Excess', color='#e74c3c')
    ax.set_ylabel('Synergy (bits)')
    ax.set_title('Synergy by Strategy')
    ax.set_xticks(x)
    ax.set_xticklabels(processes, rotation=45, ha='right')
    ax.legend()
    ax.axhline(0, color='black', linestyle='-', linewidth=0.5)
    ax.grid(axis='y', alpha=0.3)
    
    # --- Correlation times ---
    ax = axes[0, 2]
    ax.bar(x, summary_df['tau_corr'], color='purple', alpha=0.7)
    ax.set_ylabel('τ_corr (samples)')
    ax.set_title('Correlation Time by Process')
    ax.set_xticks(x)
    ax.set_xticklabels(processes, rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3)
    
    # --- Row 2: Autocorrelation plots ---
    # Pick a few representative processes
    plot_processes = list(all_results.keys())[:3]
    colors = ['#3498db', '#e74c3c', '#2ecc71']
    
    for i, proc_name in enumerate(plot_processes):
        ax = axes[1, i]
        autocorr = all_results[proc_name]['autocorr']
        tau_corr = all_results[proc_name]['tau_corr']
        
        ax.plot(autocorr[:min(100, len(autocorr))], color=colors[i], linewidth=2)
        ax.axhline(0.1, color='red', linestyle='--', label='Threshold (0.1)')
        ax.axhline(-0.1, color='red', linestyle='--')
        ax.axvline(tau_corr, color='green', linestyle='--', label=f'τ_corr={tau_corr}')
        ax.set_xlabel('Lag (samples)')
        ax.set_ylabel('Autocorrelation')
        ax.set_title(f'{proc_name}')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    
    plt.suptitle('Autocorrelation Strategies: Impact on PID', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {RESULTS_DIR / filename}")


def plot_ar1_baseline_detail(all_results, process_name, filename=None):
    """
    Detailed plot of AR1 baseline comparison for one process.
    """
    if process_name not in all_results:
        print(f"Process {process_name} not found")
        return
    
    results = all_results[process_name]
    df_actual = results['ar1_actual']
    df_surr = results['ar1_surrogate']
    df_excess = results['ar1_excess']
    tau_corr = results['tau_corr']
    ar1_params = results['ar1_params']
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Get unique lags for heatmap
    lags = sorted(df_actual['lag1'].unique().tolist() + df_actual['lag2'].unique().tolist())
    lags = sorted(set(lags))
    n_lags = max(lags)
    
    def make_matrix(df, col):
        matrix = np.full((n_lags, n_lags), np.nan)
        for _, row in df.iterrows():
            i = int(row['lag1']) - 1
            j = int(row['lag2']) - 1
            matrix[i, j] = row[col]
        return matrix
    
    # Row 1: Actual, Surrogate, Excess for Redundancy
    for idx, (df, title, cmap) in enumerate([
        (df_actual, 'Actual Redundancy', 'Blues'),
        (df_surr, 'AR1 Surrogate Redundancy', 'Greys'),
        (df_excess, 'Excess Redundancy', 'RdBu_r'),
    ]):
        ax = axes[0, idx]
        matrix = make_matrix(df, 'redundancy')
        vmax = np.nanmax(np.abs(matrix)) if idx == 2 else None
        vmin = -vmax if idx == 2 else None
        im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, origin='lower')
        ax.set_xlabel('Lag 2')
        ax.set_ylabel('Lag 1')
        ax.set_title(title)
        plt.colorbar(im, ax=ax)
        if tau_corr < n_lags:
            ax.axhline(tau_corr - 0.5, color='red', linestyle='--', linewidth=2)
            ax.axvline(tau_corr - 0.5, color='red', linestyle='--', linewidth=2)
    
    # Row 2: Same for Synergy
    for idx, (df, title, cmap) in enumerate([
        (df_actual, 'Actual Synergy', 'Reds'),
        (df_surr, 'AR1 Surrogate Synergy', 'Greys'),
        (df_excess, 'Excess Synergy', 'RdBu_r'),
    ]):
        ax = axes[1, idx]
        matrix = make_matrix(df, 'synergy')
        vmax = np.nanmax(np.abs(matrix)) if idx == 2 else None
        vmin = -vmax if idx == 2 else None
        im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, origin='lower')
        ax.set_xlabel('Lag 2')
        ax.set_ylabel('Lag 1')
        ax.set_title(title)
        plt.colorbar(im, ax=ax)
        if tau_corr < n_lags:
            ax.axhline(tau_corr - 0.5, color='red', linestyle='--', linewidth=2)
            ax.axvline(tau_corr - 0.5, color='red', linestyle='--', linewidth=2)
    
    plt.suptitle(f'{process_name}: AR1 Baseline Comparison\n'
                 f'φ={ar1_params["phi"]:.3f}, τ_corr={tau_corr} (red lines)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if filename is None:
        filename = f'ar1_baseline_{process_name}.png'
    plt.savefig(RESULTS_DIR / filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {RESULTS_DIR / filename}")


# =============================================================================
# ANALYSIS FUNCTIONS
# =============================================================================

def analyze_ideal_distributions():
    """Analyze DIT's built-in ideal distributions as ground truth."""
    print("\n" + "="*70)
    print("IDEAL DISTRIBUTIONS (Ground Truth)")
    print("="*70)
    
    results = []
    
    # Ideal redundancy
    ideal_rdn = bivariates['redundant']
    pid_rdn = compute_pid_summary(ideal_rdn)
    pid_rdn['distribution'] = 'ideal_redundancy'
    pid_rdn['description'] = 'X1 = X2 = Y'
    results.append(pid_rdn)
    print(f"\nIdeal Redundancy: {pid_rdn}")
    
    # Ideal synergy (XOR)
    ideal_syn = bivariates['synergy']
    pid_syn = compute_pid_summary(ideal_syn)
    pid_syn['distribution'] = 'ideal_synergy'
    pid_syn['description'] = 'Y = X1 XOR X2'
    results.append(pid_syn)
    print(f"Ideal Synergy (XOR): {pid_syn}")
    
    # Unique information
    ideal_unq = bivariates['unique 1']
    pid_unq = compute_pid_summary(ideal_unq)
    pid_unq['distribution'] = 'ideal_unique'
    pid_unq['description'] = 'Y = X1 (X2 independent)'
    results.append(pid_unq)
    print(f"Ideal Unique: {pid_unq}")
    
    return pd.DataFrame(results)


def analyze_logic_gates(n_samples=10000):
    """Analyze logic gate processes."""
    print("\n" + "="*70)
    print("LOGIC GATE PROCESSES")
    print("="*70)
    
    results = []
    
    # COPY process (with noise)
    x_copy = generate_copy_process(n_samples=n_samples)
    dist_copy = build_embedding_distribution(x_copy, lags=[1, 2])
    pid_copy = compute_pid_summary(dist_copy)
    pid_copy['process'] = 'copy_noisy'
    pid_copy['description'] = 'x_t = x_{t-1} (95% copy)'
    results.append(pid_copy)
    print(f"\nCOPY (noisy): {pid_copy}")
    
    # XOR process
    x_xor = generate_xor_process(n_samples=n_samples)
    dist_xor = build_embedding_distribution(x_xor, lags=[1, 2])
    pid_xor = compute_pid_summary(dist_xor)
    pid_xor['process'] = 'xor'
    pid_xor['description'] = 'x_t = x_{t-1} XOR x_{t-2}'
    results.append(pid_xor)
    print(f"XOR: {pid_xor}")
    
    # Noisy COPY with varying noise
    for noise in [0.05, 0.1, 0.2, 0.3]:
        x_noisy = generate_noisy_copy_process(n_samples=n_samples, noise_prob=noise)
        dist_noisy = build_embedding_distribution(x_noisy, lags=[1, 2])
        pid_noisy = compute_pid_summary(dist_noisy)
        pid_noisy['process'] = f'copy_noise_{noise}'
        pid_noisy['noise_prob'] = noise
        pid_noisy['description'] = f'x_t = x_{{t-1}} with {noise*100}% noise'
        results.append(pid_noisy)
        print(f"Noisy COPY ({noise*100}%): {pid_noisy}")
    
    return pd.DataFrame(results)


def analyze_ar_processes(n_samples=10000):
    """Analyze AR(2) processes with different coefficient ratios."""
    print("\n" + "="*70)
    print("AR(2) PROCESSES")
    print("="*70)
    
    results = []
    
    # Different (a1, a2) combinations
    coefficients = [
        (0.7, 0.1, "lag1_dominates"),
        (0.5, 0.3, "lag1_slightly"),
        (0.3, 0.5, "lag2_slightly"),
        (0.1, 0.7, "lag2_dominates"),
        (0.4, 0.4, "equal"),
    ]
    
    for a1, a2, label in coefficients:
        x = generate_ar2_process(n_samples=n_samples, a1=a1, a2=a2)
        x_discrete = discretize_timeseries(x, n_bins=4)
        dist = build_embedding_distribution(x_discrete, lags=[1, 2])
        pid = compute_pid_summary(dist)
        pid['process'] = f'ar2_{label}'
        pid['a1'] = a1
        pid['a2'] = a2
        pid['description'] = f'AR(2): a1={a1}, a2={a2}'
        results.append(pid)
        print(f"AR(2) a1={a1}, a2={a2}: Unq0={pid['unique_0']:.4f}, Unq1={pid['unique_1']:.4f}")
    
    return pd.DataFrame(results)


def analyze_lag_sweep(n_samples=10000, max_lag=6):
    """Sweep over all lag pairs for mixed-timescale process."""
    print("\n" + "="*70)
    print("LAG SWEEP: Mixed-timescale AR process")
    print("="*70)
    
    x = generate_mixed_timescale(n_samples=n_samples)
    x_discrete = discretize_timeseries(x, n_bins=4)
    
    results = []
    
    for lag1 in range(1, max_lag):
        for lag2 in range(lag1 + 1, max_lag + 1):
            dist = build_embedding_distribution(x_discrete, lags=[lag1, lag2])
            pid = compute_pid_summary(dist)
            pid['lag1'] = lag1
            pid['lag2'] = lag2
            results.append(pid)
    
    df = pd.DataFrame(results)
    print(df[['lag1', 'lag2', 'redundancy', 'unique_0', 'unique_1', 'synergy']].to_string())
    
    return df


def analyze_hierarchical_timescales(n_samples=20000, max_lag=7):
    """Analyze hierarchical timescales process with separated redundancy and synergy."""
    print("\n" + "="*70)
    print("HIERARCHICAL TIMESCALES: Memory (lags 1-2) + XOR (lags 5-6)")
    print("="*70)
    
    x = generate_hierarchical_timescales(n_samples=n_samples)
    
    results = []
    
    for lag1 in range(1, max_lag):
        for lag2 in range(lag1 + 1, max_lag + 1):
            dist = build_embedding_distribution(x, lags=[lag1, lag2])
            pid = compute_pid_summary(dist)
            pid['lag1'] = lag1
            pid['lag2'] = lag2
            results.append(pid)
    
    df = pd.DataFrame(results)
    
    # Find peaks
    red_peak = df.loc[df['redundancy'].idxmax()]
    syn_peak = df.loc[df['synergy'].idxmax()]
    
    print(f"\nREDUNDANCY PEAK: lags ({int(red_peak['lag1'])}, {int(red_peak['lag2'])}) = {red_peak['redundancy']:.4f}")
    print(f"SYNERGY PEAK:    lags ({int(syn_peak['lag1'])}, {int(syn_peak['lag2'])}) = {syn_peak['synergy']:.4f}")
    
    if (red_peak['lag1'], red_peak['lag2']) != (syn_peak['lag1'], syn_peak['lag2']):
        print("\n✓ SUCCESS: Redundancy and Synergy peak at DIFFERENT lag pairs!")
        print(f"  → Memory/persistence at lags {int(red_peak['lag1'])}-{int(red_peak['lag2'])}")
        print(f"  → Nonlinear interaction at lags {int(syn_peak['lag1'])}-{int(syn_peak['lag2'])}")
    
    # Add peak info to dataframe metadata
    df.attrs['red_peak'] = (int(red_peak['lag1']), int(red_peak['lag2']), red_peak['redundancy'])
    df.attrs['syn_peak'] = (int(syn_peak['lag1']), int(syn_peak['lag2']), syn_peak['synergy'])
    
    print(df[['lag1', 'lag2', 'redundancy', 'unique_0', 'unique_1', 'synergy']].to_string())
    
    return df


def analyze_discretization_sensitivity(n_samples=10000):
    """Test sensitivity to number of bins."""
    print("\n" + "="*70)
    print("DISCRETIZATION SENSITIVITY")
    print("="*70)
    
    x = generate_ar2_process(n_samples=n_samples, a1=0.5, a2=0.3)
    
    results = []
    
    for n_bins in [2, 3, 4, 5, 6, 8, 10]:
        x_discrete = discretize_timeseries(x, n_bins=n_bins)
        dist = build_embedding_distribution(x_discrete, lags=[1, 2])
        pid = compute_pid_summary(dist)
        pid['n_bins'] = n_bins
        results.append(pid)
        print(f"Bins={n_bins}: Red={pid['redundancy']:.4f}, Syn={pid['synergy']:.4f}")
    
    return pd.DataFrame(results)


def compare_pid_measures(n_samples=10000):
    """Compare different PID measures on the same distributions."""
    print("\n" + "="*70)
    print("COMPARING PID MEASURES")
    print("="*70)
    
    results = []
    
    # Test distributions
    test_cases = [
        ('ideal_synergy', bivariates['synergy']),
        ('ideal_redundancy', bivariates['redundant']),
    ]
    
    # Add empirical distributions
    x_xor = generate_xor_process(n_samples=n_samples)
    dist_xor = build_embedding_distribution(x_xor, lags=[1, 2])
    test_cases.append(('empirical_xor', dist_xor))
    
    x_copy = generate_copy_process(n_samples=n_samples)
    dist_copy = build_embedding_distribution(x_copy, lags=[1, 2])
    test_cases.append(('empirical_copy', dist_copy))
    
    measures = [
        ('MMI', PID_MMI),
        ('BROJA', PID_BROJA),
        ('CCS', PID_CCS),
    ]
    
    for dist_name, dist in test_cases:
        for measure_name, measure_class in measures:
            try:
                pid = compute_pid_summary(dist, pid_class=measure_class)
                pid['distribution'] = dist_name
                pid['measure'] = measure_name
                results.append(pid)
            except Exception as e:
                print(f"Warning: {measure_name} failed on {dist_name}: {e}")
    
    df = pd.DataFrame(results)
    print(df.pivot_table(
        index='distribution', 
        columns='measure', 
        values=['redundancy', 'synergy']
    ).round(4).to_string())
    
    return df


# =============================================================================
# PLOTTING FUNCTIONS
# =============================================================================

def plot_pid_bars(df, title, filename, figsize=(10, 6)):
    """Create bar plot of PID components."""
    fig, ax = plt.subplots(figsize=figsize)
    
    x = np.arange(len(df))
    width = 0.2
    
    ax.bar(x - 1.5*width, df['redundancy'], width, label='Redundancy', color='#2ecc71')
    ax.bar(x - 0.5*width, df['unique_0'], width, label='Unique (lag1)', color='#3498db')
    ax.bar(x + 0.5*width, df['unique_1'], width, label='Unique (lag2)', color='#9b59b6')
    ax.bar(x + 1.5*width, df['synergy'], width, label='Synergy', color='#e74c3c')
    
    ax.set_xlabel('Process')
    ax.set_ylabel('Information (bits)')
    ax.set_title(title)
    ax.set_xticks(x)
    
    if 'process' in df.columns:
        ax.set_xticklabels(df['process'], rotation=45, ha='right')
    elif 'distribution' in df.columns:
        ax.set_xticklabels(df['distribution'], rotation=45, ha='right')
    
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {RESULTS_DIR / filename}")


def plot_lag_sweep_heatmaps(df, filename):
    """Create heatmaps of PID components across lag pairs."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    components = ['redundancy', 'unique_0', 'unique_1', 'synergy']
    titles = ['Redundancy', 'Unique (Lag 1)', 'Unique (Lag 2)', 'Synergy']
    cmaps = ['Greens', 'Blues', 'Purples', 'Reds']
    
    max_lag = df['lag2'].max()
    
    for ax, comp, title, cmap in zip(axes.flat, components, titles, cmaps):
        # Create matrix
        matrix = np.zeros((max_lag, max_lag))
        matrix[:] = np.nan
        
        for _, row in df.iterrows():
            l1, l2 = int(row['lag1']), int(row['lag2'])
            matrix[l1-1, l2-1] = row[comp]
            matrix[l2-1, l1-1] = row[comp]  # Symmetric
        
        sns.heatmap(matrix, ax=ax, cmap=cmap, annot=True, fmt='.3f',
                    xticklabels=range(1, max_lag+1),
                    yticklabels=range(1, max_lag+1),
                    cbar_kws={'label': 'bits'})
        ax.set_title(title)
        ax.set_xlabel('Lag 2')
        ax.set_ylabel('Lag 1')
    
    plt.suptitle('PID Components Across Lag Pairs\n(Mixed-timescale AR: x_t = 0.4*x_{t-1} + 0.3*x_{t-3} + noise)', 
                 fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {RESULTS_DIR / filename}")


def plot_hierarchical_heatmaps(df, filename):
    """Create heatmaps for hierarchical timescales showing separated redundancy/synergy peaks."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    max_lag = df['lag2'].max()
    lags = list(range(1, max_lag + 1))
    n_lags = len(lags)
    
    # Initialize matrices with NaN (only upper triangle is filled)
    red_matrix = np.full((n_lags, n_lags), np.nan)
    syn_matrix = np.full((n_lags, n_lags), np.nan)
    uniq0_matrix = np.full((n_lags, n_lags), np.nan)
    uniq1_matrix = np.full((n_lags, n_lags), np.nan)
    
    # Fill matrices from results
    for _, row in df.iterrows():
        i = int(row['lag1']) - 1
        j = int(row['lag2']) - 1
        red_matrix[i, j] = row['redundancy']
        syn_matrix[i, j] = row['synergy']
        uniq0_matrix[i, j] = row['unique_0']
        uniq1_matrix[i, j] = row['unique_1']
    
    # Get peak info from dataframe attrs or compute it
    if hasattr(df, 'attrs') and 'red_peak' in df.attrs:
        red_peak = df.attrs['red_peak']
        syn_peak = df.attrs['syn_peak']
    else:
        red_idx = df['redundancy'].idxmax()
        syn_idx = df['synergy'].idxmax()
        red_peak = (int(df.loc[red_idx, 'lag1']), int(df.loc[red_idx, 'lag2']), df.loc[red_idx, 'redundancy'])
        syn_peak = (int(df.loc[syn_idx, 'lag1']), int(df.loc[syn_idx, 'lag2']), df.loc[syn_idx, 'synergy'])
    
    # Helper function for heatmap with peak marker
    def plot_heatmap(ax, matrix, title, cmap, peak_coords=None):
        mask = np.isnan(matrix)
        sns.heatmap(matrix, ax=ax, annot=True, fmt='.3f', cmap=cmap, 
                    mask=mask, xticklabels=lags, yticklabels=lags,
                    cbar_kws={'label': 'bits'})
        ax.set_xlabel('Lag 2')
        ax.set_ylabel('Lag 1')
        ax.set_title(title)
        
        # Mark peak with a star
        if peak_coords is not None:
            ax.plot(peak_coords[1] - 0.5, peak_coords[0] - 0.5, 'w*', markersize=20, 
                    markeredgecolor='black', markeredgewidth=1.5)
    
    # Plot each component
    plot_heatmap(axes[0, 0], red_matrix, 
                 f'REDUNDANCY\nPeak at lags ({red_peak[0]}, {red_peak[1]})', 
                 'Reds', peak_coords=(red_peak[0], red_peak[1]))
    
    plot_heatmap(axes[0, 1], syn_matrix, 
                 f'SYNERGY\nPeak at lags ({syn_peak[0]}, {syn_peak[1]})', 
                 'Blues', peak_coords=(syn_peak[0], syn_peak[1]))
    
    plot_heatmap(axes[1, 0], uniq0_matrix, 'UNIQUE (Lag 1)', 'Greens')
    plot_heatmap(axes[1, 1], uniq1_matrix, 'UNIQUE (Lag 2)', 'Purples')
    
    plt.suptitle('Hierarchical Timescales: Memory (lags 1-2) + XOR (lags 5-6)\n'
                 'Temporal PID across lag pairs', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {RESULTS_DIR / filename}")


def plot_ar_coefficients(df, filename):
    """Plot PID vs AR coefficient ratio."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Calculate coefficient ratio
    df = df.copy()
    df['a1_ratio'] = df['a1'] / (df['a1'] + df['a2'])
    df = df.sort_values('a1_ratio')
    
    ax.plot(df['a1_ratio'], df['redundancy'], 'o-', label='Redundancy', color='#2ecc71', linewidth=2, markersize=8)
    ax.plot(df['a1_ratio'], df['unique_0'], 's-', label='Unique (lag1)', color='#3498db', linewidth=2, markersize=8)
    ax.plot(df['a1_ratio'], df['unique_1'], '^-', label='Unique (lag2)', color='#9b59b6', linewidth=2, markersize=8)
    ax.plot(df['a1_ratio'], df['synergy'], 'd-', label='Synergy', color='#e74c3c', linewidth=2, markersize=8)
    
    ax.set_xlabel('a₁ / (a₁ + a₂)  [← lag2 dominates | lag1 dominates →]')
    ax.set_ylabel('Information (bits)')
    ax.set_title('PID Components vs AR(2) Coefficient Ratio')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 1)
    
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {RESULTS_DIR / filename}")


def plot_discretization_sensitivity(df, filename):
    """Plot PID sensitivity to number of bins."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(df['n_bins'], df['redundancy'], 'o-', label='Redundancy', color='#2ecc71', linewidth=2, markersize=8)
    ax.plot(df['n_bins'], df['unique_0'], 's-', label='Unique (lag1)', color='#3498db', linewidth=2, markersize=8)
    ax.plot(df['n_bins'], df['unique_1'], '^-', label='Unique (lag2)', color='#9b59b6', linewidth=2, markersize=8)
    ax.plot(df['n_bins'], df['synergy'], 'd-', label='Synergy', color='#e74c3c', linewidth=2, markersize=8)
    
    ax.set_xlabel('Number of Bins')
    ax.set_ylabel('Information (bits)')
    ax.set_title('PID Sensitivity to Discretization\n(AR(2) with a1=0.5, a2=0.3)')
    ax.legend()
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {RESULTS_DIR / filename}")


def plot_measure_comparison(df, filename):
    """Compare PID measures on different distributions."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Synergy comparison
    pivot_syn = df.pivot(index='distribution', columns='measure', values='synergy')
    pivot_syn.plot(kind='bar', ax=axes[0], color=['#e74c3c', '#c0392b', '#922b21'])
    axes[0].set_title('Synergy by Measure')
    axes[0].set_ylabel('Synergy (bits)')
    axes[0].set_xlabel('')
    axes[0].legend(title='Measure')
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].grid(axis='y', alpha=0.3)
    
    # Redundancy comparison
    pivot_red = df.pivot(index='distribution', columns='measure', values='redundancy')
    pivot_red.plot(kind='bar', ax=axes[1], color=['#2ecc71', '#27ae60', '#1e8449'])
    axes[1].set_title('Redundancy by Measure')
    axes[1].set_ylabel('Redundancy (bits)')
    axes[1].set_xlabel('')
    axes[1].legend(title='Measure')
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.suptitle('Comparison of PID Measures', fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {RESULTS_DIR / filename}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Run all analyses and save results."""
    print("="*70)
    print("TEMPORAL PID ANALYSIS")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Set plotting style
    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_palette("husl")
    
    all_results = {}
    
    # 1. Ideal distributions (ground truth)
    df_ideal = analyze_ideal_distributions()
    df_ideal.to_csv(RESULTS_DIR / "ideal_distributions.csv", index=False)
    all_results['ideal'] = df_ideal.to_dict('records')
    plot_pid_bars(df_ideal, 'Ideal Distributions (Ground Truth)', 'ideal_distributions.png')
    
    # 2. Logic gate processes
    df_gates = analyze_logic_gates()
    df_gates.to_csv(RESULTS_DIR / "logic_gates.csv", index=False)
    all_results['logic_gates'] = df_gates.to_dict('records')
    plot_pid_bars(df_gates, 'Logic Gate Processes', 'logic_gates.png')
    
    # 3. AR(2) processes
    df_ar = analyze_ar_processes()
    df_ar.to_csv(RESULTS_DIR / "ar_processes.csv", index=False)
    all_results['ar_processes'] = df_ar.to_dict('records')
    plot_ar_coefficients(df_ar, 'ar_coefficients.png')
    
    # 4. Lag sweep
    df_lags = analyze_lag_sweep()
    df_lags.to_csv(RESULTS_DIR / "lag_sweep.csv", index=False)
    all_results['lag_sweep'] = df_lags.to_dict('records')
    plot_lag_sweep_heatmaps(df_lags, 'lag_sweep_heatmaps.png')
    
    # 5. Discretization sensitivity
    df_bins = analyze_discretization_sensitivity()
    df_bins.to_csv(RESULTS_DIR / "discretization_sensitivity.csv", index=False)
    all_results['discretization'] = df_bins.to_dict('records')
    plot_discretization_sensitivity(df_bins, 'discretization_sensitivity.png')
    
    # 6. Hierarchical timescales (separated redundancy/synergy peaks)
    df_hier = analyze_hierarchical_timescales()
    df_hier.to_csv(RESULTS_DIR / "hierarchical_timescales.csv", index=False)
    all_results['hierarchical'] = df_hier.to_dict('records')
    plot_hierarchical_heatmaps(df_hier, 'hierarchical_timescales.png')
    
    # 7. Compare PID measures
    df_measures = compare_pid_measures()
    df_measures.to_csv(RESULTS_DIR / "measure_comparison.csv", index=False)
    all_results['measures'] = df_measures.to_dict('records')
    plot_measure_comparison(df_measures, 'measure_comparison.png')
    
    # 8. Autocorrelation strategies comparison
    print("\n" + "="*70)
    print("AUTOCORRELATION STRATEGY COMPARISON")
    print("="*70)
    df_strategies, all_strategy_results = analyze_continuous_processes_with_strategies()
    df_strategies.to_csv(RESULTS_DIR / "strategy_comparison.csv", index=False)
    all_results['strategies'] = df_strategies.to_dict('records')
    
    # Plot strategy comparison
    plot_strategy_comparison(df_strategies, all_strategy_results)
    
    # Detailed AR(1) baseline plots for key processes
    for proc_name, proc_data in all_strategy_results.items():
        # proc_data has keys like 'ar1_actual', 'ar1_surrogate', etc.
        if 'ar1_actual' in proc_data:
            plot_ar1_baseline_detail(
                all_strategy_results,
                proc_name,
                f"ar1_baseline_{proc_name.lower().replace(' ', '_')}.png"
            )
    
    # Save all results as JSON
    with open(RESULTS_DIR / "all_results.json", 'w') as f:
        json.dump(all_results, f, indent=2)
    
    # Summary
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)
    print(f"\nResults saved to: {RESULTS_DIR}")
    print(f"Figures saved to: {RESULTS_DIR}")
    print(f"\nFiles created:")
    for f in sorted(RESULTS_DIR.glob("*")):
        print(f"  - {f.name}")
    for f in sorted(RESULTS_DIR.glob("*")):
        print(f"  - {f.name}")
    print(f"\nFinished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
