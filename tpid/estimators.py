"""Model-free estimators for temporal PID: KSG nearest-neighbour and binned plug-in.

Both return the three mutual informations (bits); atoms follow from `tpid.core.mmi_atoms`.
"""
import numpy as np
from scipy import special
from scipy.spatial import cKDTree
from .core import lagged_triplet, mmi_atoms, copnorm, LN2


def _2d(a):
    a = np.asarray(a, float)
    return a[:, None] if a.ndim == 1 else a


def ksg_mi(x, y, k=4, rng=None, jitter=1e-10):
    """Kraskov-Stoegbauer-Grassberger MI estimator, algorithm 1 (bits), max-norm.

    x : (n,) or (n, dx);  y : (n,) or (n, dy). Inputs should be on comparable scales
    (z-scored or copula-normalised). No Theiler correction: for strongly autocorrelated series
    subsample the rows (see `ksg_tpid(max_samples=...)`) to limit serial dependence.
    Estimates can be slightly negative for independent variables.
    """
    rng = np.random.default_rng() if rng is None else rng
    x, y = _2d(x), _2d(y); n = len(x)
    x = x + jitter * rng.standard_normal(x.shape); y = y + jitter * rng.standard_normal(y.shape)
    z = np.hstack([x, y])
    eps = cKDTree(z).query(z, k=k + 1, p=np.inf)[0][:, -1]
    r = np.nextafter(eps, 0)
    nx = cKDTree(x).query_ball_point(x, r, p=np.inf, return_length=True) - 1
    ny = cKDTree(y).query_ball_point(y, r, p=np.inf, return_length=True) - 1
    mi = special.digamma(k) + special.digamma(n) - np.mean(special.digamma(nx + 1) + special.digamma(ny + 1))
    return mi / LN2


def ksg_tpid(x, l1, l2, k=4, transform="copnorm", max_samples=None, rng=None):
    """MMI tPID with KSG mutual informations for one lag pair of a 1-D series."""
    rng = np.random.default_rng() if rng is None else rng
    x = np.asarray(x, float)
    x = copnorm(x) if transform == "copnorm" else (x - x.mean()) / x.std()
    s1, s2, y = lagged_triplet(x, l1, l2)
    if max_samples is not None and len(y) > max_samples:
        idx = np.sort(rng.choice(len(y), max_samples, replace=False))
        s1, s2, y = s1[idx], s2[idx], y[idx]
    i1 = ksg_mi(s1, y, k, rng); i2 = ksg_mi(s2, y, k, rng)
    i12 = ksg_mi(np.column_stack([s1, s2]), y, k, rng)
    return mmi_atoms(i1, i2, i12)


# ----------------------------------------------------------------------------- discrete / binned
def discretize(x, n_bins):
    """Equal-occupancy (quantile) binning to integers 0..n_bins-1."""
    x = np.asarray(x, float)
    r = np.argsort(np.argsort(x, kind="stable"), kind="stable")
    return (r * n_bins // len(x)).astype(np.int64)


def _entropy(counts, correction="none"):
    c = counts[counts > 0].astype(float); n = c.sum()
    h = -np.sum((c / n) * np.log2(c / n))
    if correction == "mm":                      # Miller-Madow
        h += (len(c) - 1) / (2.0 * n * LN2)
    return h


def discrete_mi(a, b, na, nb, correction="none"):
    """Plug-in MI (bits) between integer arrays a in [0,na) and b in [0,nb)."""
    ha = _entropy(np.bincount(a, minlength=na), correction)
    hb = _entropy(np.bincount(b, minlength=nb), correction)
    hab = _entropy(np.bincount(a * nb + b, minlength=na * nb), correction)
    return ha + hb - hab


def discrete_tpid(sym, l1, l2, n_sym=None, correction="none"):
    """MMI tPID of an integer-valued symbol sequence (plug-in, optional Miller-Madow correction)."""
    sym = np.asarray(sym).astype(np.int64)
    n_sym = int(sym.max()) + 1 if n_sym is None else n_sym
    s1, s2, y = lagged_triplet(sym, l1, l2)
    i1 = discrete_mi(s1, y, n_sym, n_sym, correction)
    i2 = discrete_mi(s2, y, n_sym, n_sym, correction)
    i12 = discrete_mi(s1 * n_sym + s2, y, n_sym * n_sym, n_sym, correction)
    return mmi_atoms(i1, i2, i12)


def binned_tpid(x, l1, l2, n_bins=4, correction="mm"):
    """MMI tPID of a continuous series after quantile binning (legacy comparator)."""
    return discrete_tpid(discretize(x, n_bins), l1, l2, n_bins, correction)


def plugin_bias_iid(n, n_bins):
    """First-order plug-in bias (bits) of I1 (or I2) and I12 for n i.i.d. samples and n_bins symbols."""
    b_pair = (n_bins - 1) ** 2 / (2.0 * n * LN2)
    b_joint = (n_bins ** 2 - 1) * (n_bins - 1) / (2.0 * n * LN2)
    return dict(I1=b_pair, I12=b_joint, R=b_pair, S=b_joint - b_pair)
