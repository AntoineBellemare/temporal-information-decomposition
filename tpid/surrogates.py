"""Null models for temporal PID.

Three nulls, each testing a different hypothesis:

* far-window floor  - sources taken from distant epochs: no dependence is possible, so whatever the
                      estimator returns is its bias under the same marginal smoothness.
* IAAFT / phase randomisation - preserves the power spectrum (hence the autocorrelation function)
                      and, for IAAFT, the amplitude distribution; destroys everything else.
                      Tests for structure beyond a linear-Gaussian process.
* AR(p) surrogate   - realisations of a fitted linear autoregressive model.
"""
import numpy as np
from scipy import signal as sps, linalg
from .core import acf, gaussian_triplet_mi, mmi_atoms


# ----------------------------------------------------------------------------- spectrum-preserving surrogates
def phase_randomize(x, rng=None):
    """Fourier surrogate: same amplitude spectrum, uniformly random phases."""
    rng = np.random.default_rng() if rng is None else rng
    x = np.asarray(x, float); n = len(x)
    F = np.fft.rfft(x - x.mean())
    ph = rng.uniform(0, 2 * np.pi, len(F)); ph[0] = 0.0
    if n % 2 == 0:
        ph[-1] = 0.0
    return np.fft.irfft(np.abs(F) * np.exp(1j * ph), n=n) + x.mean()


def iaaft(x, n_iter=100, rng=None, tol=1e-8):
    """Iterative amplitude-adjusted Fourier transform surrogate (Schreiber & Schmitz 1996).

    Returns a series with exactly the amplitude distribution of x and (approximately) its power spectrum.
    """
    rng = np.random.default_rng() if rng is None else rng
    x = np.asarray(x, float); n = len(x)
    amp = np.abs(np.fft.rfft(x)); xs = np.sort(x)
    y = rng.permutation(x); prev = np.inf
    for _ in range(n_iter):
        ph = np.angle(np.fft.rfft(y))
        y = np.fft.irfft(amp * np.exp(1j * ph), n=n)
        y = xs[np.argsort(np.argsort(y))]
        err = np.mean((np.abs(np.fft.rfft(y)) - amp) ** 2) / np.mean(amp ** 2)
        if abs(prev - err) < tol:
            break
        prev = err
    return y


def gaussianized_surrogate(x, rng=None):
    """Phase-randomised surrogate of the copula-normalised series.

    This is the matched null for copula-based estimators: it preserves the power spectrum, hence the
    CIRCULAR autocorrelation function, of copnorm(x). The Gaussian-copula tPID computed by this package
    uses the linear (biased) autocorrelation of re-ranked scores, so it is only approximately preserved:
    measured losses of total information were 0.8 % for an AR(2) oscillator, 23 % for a noisy sinusoid
    (N = 15,000) and a median of 0.8-2.5 % on 30-s EEG epochs. A direct comparison of KSG values between
    data and surrogates is therefore anti-conservative for highly predictable linear processes.
    Recommended statistic: D = (KSG estimate) - (Gaussian-copula estimate) on the same series, compared
    between the data and its surrogates.

    Note: IAAFT applied to a strongly non-Gaussian series preserves the *raw* linear autocorrelation but
    not the rank (copula) autocorrelation (tested on a cubed AR(2) process: copula total information
    fell from 2.85 to 1.46 bits at lags (1,2)), so IAAFT is not a valid null for copula-based estimates.
    """
    from .core import copnorm
    return phase_randomize(copnorm(np.asarray(x, float)), rng)


# ----------------------------------------------------------------------------- AR models
def fit_ar(x, p):
    """Yule-Walker AR(p) fit. Returns (coefs[1..p], innovation std) for the demeaned series."""
    x = np.asarray(x, float)
    r = acf(x, p)
    a = linalg.solve_toeplitz(r[:p], r[1:p + 1])
    sigma2 = np.var(x) * (1.0 - np.dot(a, r[1:p + 1]))
    return a, np.sqrt(max(sigma2, 0.0))


def select_ar_order(x, p_max=30, criterion="bic"):
    """AR order by BIC (default) or AIC using Yule-Walker innovation variances."""
    x = np.asarray(x, float); n = len(x); best, best_p = np.inf, 1
    for p in range(1, p_max + 1):
        _, s = fit_ar(x, p)
        if s <= 0:
            continue
        pen = p * (np.log(n) if criterion == "bic" else 2.0)
        ic = n * np.log(s ** 2) + pen
        if ic < best:
            best, best_p = ic, p
    return best_p


def ar_simulate(coefs, sigma, n, rng=None, burn=2000):
    """Simulate x_t = sum_k coefs[k-1] x_{t-k} + sigma * eps_t."""
    rng = np.random.default_rng() if rng is None else rng
    e = sigma * rng.standard_normal(n + burn)
    return sps.lfilter([1.0], np.r_[1.0, -np.asarray(coefs, float)], e)[burn:]


def ar_surrogate(x, p=None, rng=None, p_max=30):
    """One realisation of the AR(p) model fitted to x (order by BIC if p is None)."""
    p = select_ar_order(x, p_max) if p is None else p
    a, s = fit_ar(x, p)
    return ar_simulate(a, s, len(x), rng) + np.mean(x)


# ----------------------------------------------------------------------------- no-dependence floor
def far_window_floor(E, labels, min_sep=20, rng=None):
    """Gaussian tPID 'atoms' when no dependence is possible.

    E      : (n_epochs, n_samples) epochs, already copula-normalised, in temporal order
    labels : (n_epochs,) condition label per epoch (e.g. sleep stage)
    For each epoch t two other epochs of the same label, at least `min_sep` epochs away from t and
    from each other, serve as sample-aligned 'sources'. Returns a dict of arrays (NaN where no valid
    pair exists). A recording whose floor is far above ~1/N bits contains a component that is
    phase-locked to the sampling clock (a periodic artefact).
    """
    rng = np.random.default_rng() if rng is None else rng
    E = np.asarray(E, float); labels = np.asarray(labels); n = len(E)
    r1 = np.full(n, np.nan); r2 = np.full(n, np.nan); r12 = np.full(n, np.nan)
    for lab in np.unique(labels):
        idx = np.where(labels == lab)[0]
        for t in idx:
            far = idx[np.abs(idx - t) >= min_sep]
            if len(far) < 2:
                continue
            for _ in range(5):
                a, b = rng.choice(far, 2, replace=False)
                if abs(a - b) >= min_sep:
                    r1[t] = np.mean(E[a] * E[t]); r2[t] = np.mean(E[b] * E[t]); r12[t] = np.mean(E[a] * E[b])
                    break
    return mmi_atoms(*gaussian_triplet_mi(r1, r2, r12))


def surrogate_pvalue(observed, surrogate_values, tail="greater"):
    """Rank-based p-value (1 + #{surr >= obs}) / (1 + n_surr)."""
    s = np.asarray(surrogate_values, float); s = s[~np.isnan(s)]
    k = np.sum(s >= observed) if tail == "greater" else np.sum(s <= observed)
    return (1.0 + k) / (1.0 + len(s))
