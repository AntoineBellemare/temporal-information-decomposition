"""NuMIT: null-model normalisation of PID atoms (Liardi et al. 2025, PLoS Comput Biol 21(11): e1013629).

Python re-implementation of the authors' MATLAB procedure for Gaussian systems with two sources and
one target under the MMI redundancy (Gaussian_from_MI.m, Null_model_Gauss.m, CompQuantile.m in
https://github.com/alberto-liardi/NuMIT):

    Sigma_s ~ Wishart(I_2, 3),  A ~ N(0,1)^{1x2},  T = A S + noise,
    noise variance set so that I(S;T) equals the observed total mutual information.

The normalised atom is the quantile of the observed atom within the distribution of that atom across
null systems with the same total information.

For one target the null atoms depend on each draw only through q_i = corr(S_i, A S)^2, because
corr(S_i,T)^2 = q_i * (1 - 2^(-2 MI)). The quantiles of R and S therefore follow from the empirical
distributions of min(q1,q2) and max(q1,q2), which makes the normalisation exact per observation and
cheap for large arrays. The null ignores the stationarity constraint of the temporal setting.
"""
import numpy as np
from scipy import stats


class GaussianNuMIT:
    def __init__(self, n_null=20000, seed=0):
        rng = np.random.default_rng(seed)
        W = stats.wishart(df=3, scale=np.eye(2)).rvs(size=n_null, random_state=rng)      # (n,2,2)
        A = rng.standard_normal((n_null, 2))
        c = np.einsum("nij,nj->ni", W, A)                       # cov(S_i, A S)
        v = np.einsum("ni,ni->n", A, c)                         # var(A S)
        q = c ** 2 / (np.stack([W[:, 0, 0], W[:, 1, 1]], 1) * v[:, None])
        self.q = np.clip(q, 0.0, 1.0)
        self.qmin = np.sort(self.q.min(1)); self.qmax = np.sort(self.q.max(1)); self.n = n_null

    @staticmethod
    def _kappa(total):
        return 1.0 - 2.0 ** (-2.0 * np.asarray(total, float))

    def null_atoms(self, total):
        """Null distribution of (R, U, S) for a scalar total MI (bits). U = U1 + U2."""
        k = self._kappa(total)
        i = -0.5 * np.log2(1.0 - self.q * k)
        return i.min(1), np.abs(i[:, 0] - i[:, 1]), total - i.max(1)

    def quantile_R(self, R, total):
        """Quantile of observed redundancy among null systems with the same total MI (vectorised)."""
        R, total = np.broadcast_arrays(np.asarray(R, float), np.asarray(total, float))
        thr = (1.0 - 2.0 ** (-2.0 * R)) / np.maximum(self._kappa(total), 1e-300)
        out = np.searchsorted(self.qmin, thr, side="left") / self.n       # P(qmin < thr)
        return np.where(np.isfinite(thr), out, np.nan)

    def quantile_S(self, S, total):
        """Quantile of observed synergy among null systems with the same total MI (vectorised)."""
        S, total = np.broadcast_arrays(np.asarray(S, float), np.asarray(total, float))
        thr = (1.0 - 2.0 ** (-2.0 * (total - S))) / np.maximum(self._kappa(total), 1e-300)
        out = 1.0 - np.searchsorted(self.qmax, thr, side="right") / self.n  # P(qmax > thr)
        return np.where(np.isfinite(thr), out, np.nan)

    def quantile_U(self, U, total):
        """Quantile of observed total unique information (scalar inputs; direct Monte Carlo)."""
        _, u, _ = self.null_atoms(float(total))
        return (np.sum(u < U - 1e-8) + 0.5 * np.sum(np.abs(u - U) < 1e-8)) / self.n
