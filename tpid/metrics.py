"""Established time-series metrics against which temporal PID is positioned."""
import numpy as np
from scipy import signal as sps
from .core import acf, LN2
from .surrogates import fit_ar, select_ar_order

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "sigma": (11, 16), "beta": (16, 30), "gamma": (30, 45)}


def acf_timescale(rho, fs=1.0):
    """Autocorrelation timescales from an ACF array (lag 0 first).

    tau_e   : first lag (linearly interpolated) where the ACF drops below 1/e
    tau_int : sum of the ACF up to its first zero crossing (integrated timescale)
    Both in seconds if fs is given, else in samples.
    """
    rho = np.asarray(rho, float); thr = np.exp(-1.0)
    below = np.where(rho < thr)[0]
    if len(below) == 0:
        tau_e = np.nan
    else:
        k = below[0]
        tau_e = (k - 1) + (rho[k - 1] - thr) / (rho[k - 1] - rho[k]) if k > 0 else 0.0
    neg = np.where(rho <= 0)[0]
    stop = neg[0] if len(neg) else len(rho)
    return dict(tau_e=tau_e / fs, tau_int=(0.5 + np.sum(rho[1:stop])) / fs)


def lzc(x):
    """Normalised Lempel-Ziv complexity (LZ76) of the median-binarised series."""
    import antropy
    x = np.asarray(x, float)
    return float(antropy.lziv_complexity((x > np.median(x)).astype(int), normalize=True))


def welch_psd(x, fs, nperseg=None):
    nperseg = int(4 * fs) if nperseg is None else nperseg
    return sps.welch(x, fs=fs, nperseg=min(nperseg, len(x)), noverlap=min(nperseg, len(x)) // 2)


def band_powers(x, fs, bands=BANDS, total=(0.5, 45.0)):
    """Relative band power (fraction of power in `total`) and log10 absolute power per band."""
    f, p = welch_psd(x, fs); df = f[1] - f[0]
    tot = p[(f >= total[0]) & (f <= total[1])].sum() * df
    out = {}
    for name, (lo, hi) in bands.items():
        bp = p[(f >= lo) & (f < hi)].sum() * df
        out[f"rel_{name}"] = bp / tot; out[f"logpow_{name}"] = np.log10(bp)
    return out


def spectral_exponent(x, fs, f_range=(1.0, 45.0), max_n_peaks=6):
    """Aperiodic exponent, offset and fit R^2 from specparam (fixed aperiodic mode)."""
    from specparam import SpectralModel
    f, p = welch_psd(x, fs)
    fm = SpectralModel(aperiodic_mode="fixed", max_n_peaks=max_n_peaks, peak_width_limits=(1.0, 12.0), verbose=False)
    try:
        fm.fit(f, p, list(f_range))
        return dict(exponent=float(fm.get_params("aperiodic", "exponent")),
                    offset=float(fm.get_params("aperiodic", "offset")),
                    ap_r2=float(fm.get_metrics("gof", "rsquared")))
    except Exception:
        return dict(exponent=np.nan, offset=np.nan, ap_r2=np.nan)


def gaussian_predictive_info(x, p=None, p_max=40):
    """Linear-Gaussian predictive information and entropy rate from an AR(p) fit.

    pred_info    : I(X_t ; X_{t-1..t-p}) = -0.5 log2(sigma_innov^2 / sigma_x^2)   (bits)
    entropy_rate : differential entropy rate of the unit-variance process, 0.5 log2(2 pi e sigma_innov^2 / sigma_x^2)
    pred_info is an upper bound on the Gaussian total information of any lag pair with l2 <= p, and
    entropy_rate = 0.5 log2(2 pi e) - pred_info: the two carry the same information.
    """
    x = np.asarray(x, float)
    p = select_ar_order(x, p_max) if p is None else p
    _, s = fit_ar(x, p)
    ratio = max(s ** 2 / np.var(x), 1e-300)
    pred = -0.5 * np.log2(ratio)
    return dict(ar_order=p, pred_info=pred, entropy_rate=0.5 * np.log2(2 * np.pi * np.e) - pred)
