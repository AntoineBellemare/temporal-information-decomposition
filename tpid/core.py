"""Temporal partial information decomposition (tPID) of a single time series.

For a stationary process X and two lags 0 < l1 < l2 (in samples) the predictive information

    I(X_{t-l1}, X_{t-l2} ; X_t) = R + U1 + U2 + S

is split into redundancy R, information unique to the near lag (U1) and to the far lag (U2),
and synergy S. With the minimum-mutual-information (MMI) redundancy (Barrett 2015):

    R = min(I1, I2),  U1 = I1 - R,  U2 = I2 - R,  S = I12 - max(I1, I2),

where I1 = I(X_{t-l1};X_t), I2 = I(X_{t-l2};X_t), I12 = I(X_{t-l1},X_{t-l2};X_t).
All atoms are therefore Shannon observables. Two quantities do not depend on the PID at all:

    total  = I12                       (R + U1 + U2 + S)
    coinfo = I1 + I2 - I12             (R - S, the co-information / O-information of the triplet)

Gaussian case: with unit variances the triplet is fixed by three autocorrelation values,
r1 = rho(l1), r2 = rho(l2), r12 = rho(l2 - l1), so every atom is a closed-form function of
the autocorrelation function (equivalently of the power spectrum).

Units: bits. Lags: samples. Convention: source 1 is the near lag.
"""
import numpy as np
from scipy import stats, special

EPS = 1e-12
LN2 = np.log(2.0)


# ----------------------------------------------------------------------------- transforms
def copnorm(x, axis=-1):
    """Gaussian-copula (rank) normalisation along `axis` (Ince et al. 2017)."""
    x = np.asarray(x, float)
    r = stats.rankdata(x, axis=axis)
    return special.ndtri((r - 0.5) / x.shape[axis])


def acf(x, max_lag, demean=True):
    """Biased sample autocorrelation along the last axis, lags 0..max_lag (FFT based).

    The biased estimator (division by N at every lag) keeps the sequence positive semi-definite,
    so every lagged correlation matrix built from it is a valid correlation matrix.
    """
    x = np.asarray(x, float)
    if demean:
        x = x - x.mean(-1, keepdims=True)
    n = x.shape[-1]
    if max_lag >= n:
        raise ValueError("max_lag must be smaller than the series length")
    nfft = int(2 ** np.ceil(np.log2(2 * n)))
    F = np.fft.rfft(x, n=nfft, axis=-1)
    ac = np.fft.irfft(F.real ** 2 + F.imag ** 2, n=nfft, axis=-1)[..., :max_lag + 1]
    return ac / ac[..., :1]


def lagged_triplet(x, l1, l2):
    """Return (s1, s2, y) = (x[t-l1], x[t-l2], x[t]) for all valid t; requires 0 < l1 < l2."""
    if not (0 < l1 < l2):
        raise ValueError("need 0 < l1 < l2")
    x = np.asarray(x)
    return x[l2 - l1: len(x) - l1], x[: len(x) - l2], x[l2:]


def lag_pairs(lags):
    lags = sorted(int(l) for l in lags)
    return [(a, b) for i, a in enumerate(lags) for b in lags[i + 1:]]


# ----------------------------------------------------------------------------- Gaussian MI
def mi_from_r2(r2):
    """Mutual information (bits) of a bivariate Gaussian with squared correlation r2."""
    return -0.5 * np.log2(np.clip(1.0 - np.asarray(r2, float), EPS, 1.0))


def gaussian_triplet_mi(r1, r2, r12):
    """I1, I2, I12 (bits) for unit-variance Gaussians with corr(S1,T)=r1, corr(S2,T)=r2, corr(S1,S2)=r12."""
    r1, r2, r12 = (np.asarray(v, float) for v in (r1, r2, r12))
    i1, i2 = mi_from_r2(r1 ** 2), mi_from_r2(r2 ** 2)
    R2 = (r1 ** 2 + r2 ** 2 - 2 * r1 * r2 * r12) / np.clip(1 - r12 ** 2, EPS, None)
    i12 = mi_from_r2(np.clip(R2, 0.0, 1.0))
    return i1, i2, np.maximum(i12, np.maximum(i1, i2))


def mmi_atoms(i1, i2, i12):
    """MMI PID atoms and derived measures from the three mutual informations (any estimator)."""
    i1, i2, i12 = (np.asarray(v, float) for v in (i1, i2, i12))
    R = np.minimum(i1, i2)
    S = i12 - np.maximum(i1, i2)
    U1, U2 = i1 - R, i2 - R
    with np.errstate(invalid="ignore", divide="ignore"):
        s_frac = np.where(S + R > 0, S / (S + R), np.nan)
        fr = lambda a: np.where(i12 > 0, a / i12, np.nan)
        out = dict(I1=i1, I2=i2, total=i12, R=R, U1=U1, U2=U2, S=S,
                   coinfo=i1 + i2 - i12, S_frac=s_frac,
                   R_share=fr(R), U_share=fr(U1 + U2), S_share=fr(S))
    return out


def tpid_from_acf(rho, lags):
    """Gaussian MMI tPID for every lag pair from an autocorrelation array.

    rho : array (..., L+1) with rho[..., 0] = 1 and L >= max(lags)
    Returns dict with 'l1', 'l2' (n_pairs,) and atom arrays of shape (..., n_pairs).
    """
    rho = np.asarray(rho, float)
    pairs = lag_pairs(lags)
    l1 = np.array([p[0] for p in pairs]); l2 = np.array([p[1] for p in pairs])
    i1, i2, i12 = gaussian_triplet_mi(rho[..., l1], rho[..., l2], rho[..., l2 - l1])
    out = mmi_atoms(i1, i2, i12)
    out["l1"], out["l2"] = l1, l2
    return out


def tpid_gaussian(x, lags, copula=True):
    """Gaussian(-copula) MMI tPID of the series along the last axis of x, for all pairs of `lags`."""
    x = np.asarray(x, float)
    return tpid_from_acf(acf(copnorm(x) if copula else x, int(max(lags))), lags)


def to_frame(res, fs=None):
    """Tidy DataFrame from a tpid result computed on a single 1-D series."""
    import pandas as pd
    df = pd.DataFrame({k: np.asarray(v) for k, v in res.items()})
    if fs:
        df["l1_ms"], df["l2_ms"] = 1e3 * df.l1 / fs, 1e3 * df.l2 / fs
    cols = ["l1", "l2"] + [c for c in df.columns if c not in ("l1", "l2")]
    return df[cols]


# ----------------------------------------------------------------------------- multi-lag Shannon observables
def lag_corr_matrix(rho, lags):
    """Correlation matrix of (X_t, X_{t-l} for l in lags) from a 1-D autocorrelation array."""
    taus = np.array([0] + [int(l) for l in lags])
    return np.asarray(rho, float)[np.abs(taus[:, None] - taus[None, :])]


def _logdet2(C):
    s, ld = np.linalg.slogdet(C)
    return ld / LN2 if s > 0 else -np.inf


def gaussian_tc_dtc_oinfo(C):
    """Total correlation, dual total correlation and O-information (bits) of a Gaussian with covariance C."""
    C = np.asarray(C, float); n = C.shape[0]
    ld = _logdet2(C)
    tc = 0.5 * (np.sum(np.log2(np.diag(C))) - ld)
    ld_minus = [_logdet2(np.delete(np.delete(C, i, 0), i, 1)) for i in range(n)]
    dtc = 0.5 * (np.sum(ld_minus) - (n - 1) * ld)
    return tc, dtc, tc - dtc


def multilag_info(rho, lags):
    """PID-free measures for the present and k >= 2 lags: predictive information, TC, DTC, O-information.

    O-information > 0: redundancy-dominated; < 0: synergy-dominated (Rosas et al. 2019).
    For two lags the O-information equals the co-information I1 + I2 - I12 = R - S.
    """
    C = lag_corr_matrix(rho, lags)
    pred = 0.5 * (_logdet2(C[1:, 1:]) - _logdet2(C))      # I(X_t ; all lags), unit variances
    tc, dtc, oinfo = gaussian_tc_dtc_oinfo(C)
    return dict(pred_info=pred, tc=tc, dtc=dtc, oinfo=oinfo, n_lags=len(lags))


# ----------------------------------------------------------------------------- bias
def gaussian_mi_bias(n, dx=1, dy=1):
    """Expected plug-in Gaussian MI (bits) between independent variables from n i.i.d. samples.

    Analytic small-sample bias of the Gaussian entropy estimator (as used in gcmi, Ince et al. 2017).
    For autocorrelated samples replace n by an effective sample size (see `effective_n`).
    """
    psi = lambda d: np.sum(special.psi((n - np.arange(1, d + 1)) / 2.0)) / 2.0
    return (psi(dx) + psi(dy) - psi(dx + dy)) / LN2


def effective_n(rho_a, rho_b, n):
    """Bartlett effective sample size for the correlation of two autocorrelated series.

    rho_a, rho_b : autocorrelation arrays starting at lag 0.
    """
    m = min(len(rho_a), len(rho_b))
    k = np.arange(1, m)
    return n / (1.0 + 2.0 * np.sum((1 - k / n) * rho_a[1:m] * rho_b[1:m]))
