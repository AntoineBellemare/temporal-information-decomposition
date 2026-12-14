"""Closed-form autocorrelation functions for reference processes (ground truth for tests and toys)."""
import numpy as np
from scipy import signal as sps


def ar_acf(coefs, max_lag, n_psi=50000):
    """Theoretical ACF (lags 0..max_lag) of a stable AR(p) process x_t = sum_k coefs[k-1] x_{t-k} + e_t."""
    imp = np.zeros(n_psi); imp[0] = 1.0
    psi = sps.lfilter([1.0], np.r_[1.0, -np.asarray(coefs, float)], imp)
    g = np.array([np.dot(psi[: n_psi - k], psi[k:]) for k in range(max_lag + 1)])
    return g / g[0]


def ar2_from_oscillation(period, r):
    """AR(2) coefficients with complex poles of modulus r (0<r<1) and oscillation period (samples)."""
    w = 2 * np.pi / period
    return np.array([2 * r * np.cos(w), -r ** 2])


def noisy_sine_acf(period, noise_var, max_lag, amplitude=1.0):
    """ACF of A sin(2 pi t / period + phase) + white noise (uniform random phase)."""
    k = np.arange(max_lag + 1)
    s2 = amplitude ** 2 / 2.0
    rho = (s2 / (s2 + noise_var)) * np.cos(2 * np.pi * k / period)
    rho[0] = 1.0
    return rho
