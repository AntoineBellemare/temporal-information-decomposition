"""Unit tests for tpid against analytic ground truth. Run: pytest tpid/tests -q"""
import numpy as np, pytest
import tpid
from tpid import theory

LAGS = [1, 2, 3, 5, 8, 13]


def test_ar1_has_no_synergy_and_no_far_unique():
    for phi in (0.5, 0.9, 0.99):
        rho = phi ** np.arange(20)
        res = tpid.tpid_from_acf(rho, LAGS)
        assert np.allclose(res["S"], 0, atol=1e-9) and np.allclose(res["U2"], 0, atol=1e-9)
        assert np.allclose(res["R"], -0.5 * np.log2(1 - phi ** (2 * res["l2"])), atol=1e-9)
        assert np.allclose(res["total"], -0.5 * np.log2(1 - phi ** (2 * res["l1"])), atol=1e-9)


def test_atoms_sum_and_coinfo_identity():
    rho = theory.ar_acf(theory.ar2_from_oscillation(20, 0.95), 20)
    res = tpid.tpid_from_acf(rho, LAGS)
    assert np.allclose(res["R"] + res["U1"] + res["U2"] + res["S"], res["total"])
    assert np.allclose(res["coinfo"], res["R"] - res["S"])
    for j, (l1, l2) in enumerate(tpid.lag_pairs(LAGS)):
        m = tpid.multilag_info(rho, [l1, l2])
        assert abs(m["oinfo"] - res["coinfo"][j]) < 1e-9
        assert abs(m["pred_info"] - res["total"][j]) < 1e-9
    assert tpid.multilag_info(rho, LAGS)["pred_info"] >= res["total"].max() - 1e-9


def test_ar2_simulation_matches_closed_form():
    a = theory.ar2_from_oscillation(20, 0.95); rng = np.random.default_rng(1)
    x = tpid.ar_simulate(a, 1.0, 400000, rng)
    est = tpid.tpid_gaussian(x, LAGS, copula=True); ref = tpid.tpid_from_acf(theory.ar_acf(a, 20), LAGS)
    for k in ("R", "S", "U1", "U2", "total"):
        assert np.max(np.abs(est[k] - ref[k])) < 0.03, k
    ahat, s = tpid.fit_ar(x, 2)
    assert np.allclose(ahat, a, atol=0.01) and abs(s - 1.0) < 0.01
    assert tpid.select_ar_order(x[:20000], 10) == 2


def test_ksg_matches_gaussian_and_is_zero_for_independence():
    a = theory.ar2_from_oscillation(12, 0.8); rng = np.random.default_rng(2)
    x = tpid.ar_simulate(a, 1.0, 60000, rng)
    ref = tpid.tpid_from_acf(theory.ar_acf(a, 10), [2, 5])
    est = tpid.ksg_tpid(x, 2, 5, k=4, max_samples=8000, rng=rng)
    for k in ("I1", "I2", "total", "S", "R"):
        assert abs(float(est[k]) - float(ref[k][0])) < 0.05, (k, est[k], ref[k])
    assert abs(tpid.ksg_mi(rng.standard_normal(5000), rng.standard_normal(5000), rng=rng)) < 0.02


def test_noisy_xor_is_pure_synergy():
    rng = np.random.default_rng(3); n = 300000; p = 0.25
    x = np.zeros(n, int); x[:2] = rng.integers(0, 2, 2); flips = rng.random(n) < p
    for t in range(2, n):
        x[t] = x[t - 1] ^ x[t - 2] ^ flips[t]
    res = tpid.discrete_tpid(x, 1, 2)
    h = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    assert abs(res["S"] - (1 - h)) < 0.01 and res["R"] < 0.005 and res["U1"] + res["U2"] < 0.005


def test_bias_formulas():
    rng = np.random.default_rng(4); n = 100
    sims = []
    for _ in range(4000):
        z = rng.standard_normal((3, n)); c = np.corrcoef(z)
        sims.append(tpid.gaussian_triplet_mi(c[0, 2], c[1, 2], c[0, 1]))
    sims = np.mean(sims, 0)
    assert abs(sims[0] - tpid.gaussian_mi_bias(n, 1, 1)) / tpid.gaussian_mi_bias(n, 1, 1) < 0.1
    assert abs(sims[2] - tpid.gaussian_mi_bias(n, 2, 1)) / tpid.gaussian_mi_bias(n, 2, 1) < 0.1
    nb, ns = 4, 2000; b = tpid.plugin_bias_iid(ns, nb); acc = []
    for _ in range(300):
        s = rng.integers(0, nb, ns + 2); acc.append([tpid.discrete_tpid(s, 1, 2, nb)[k] for k in ("I1", "total")])
    acc = np.mean(acc, 0)
    assert abs(acc[0] - b["I1"]) / b["I1"] < 0.15 and abs(acc[1] - b["I12"]) / b["I12"] < 0.15


def test_iaaft_preserves_distribution_spectrum_and_gaussian_tpid():
    a = theory.ar2_from_oscillation(20, 0.95); rng = np.random.default_rng(5)
    x = tpid.ar_simulate(a, 1.0, 8192, rng) ** 3          # static nonlinearity
    y = tpid.iaaft(x, rng=rng)
    assert np.allclose(np.sort(x), np.sort(y))
    ax, ay = np.abs(np.fft.rfft(x)), np.abs(np.fft.rfft(y))
    assert np.mean((ax - ay) ** 2) / np.mean(ax ** 2) < 1e-2
    # IAAFT preserves the raw (linear) tPID of a non-Gaussian series ...
    rx, ry = tpid.tpid_gaussian(x, LAGS, copula=False), tpid.tpid_gaussian(y, LAGS, copula=False)
    assert np.max(np.abs(rx["total"] - ry["total"])) < 0.15
    # ... but not its copula tPID; the copula-domain surrogate does.
    cx = tpid.tpid_gaussian(x, LAGS)["total"]
    cg = np.mean([tpid.tpid_gaussian(tpid.gaussianized_surrogate(x, np.random.default_rng(s)), LAGS)["total"] for s in range(5)], 0)
    assert np.max(np.abs(cx - cg)) < 0.1
    assert cx[0] - tpid.tpid_gaussian(y, LAGS)["total"][0] > 0.5
    z = tpid.phase_randomize(x, rng)
    assert np.allclose(np.abs(np.fft.rfft(z - z.mean()))[1:], np.abs(np.fft.rfft(x - x.mean()))[1:], rtol=1e-6, atol=1e-6)


def test_numit_fast_quantiles_match_direct_monte_carlo():
    nm = tpid.GaussianNuMIT(n_null=20000, seed=0); rng = np.random.default_rng(6)
    for total in (0.01, 0.3, 2.0, 5.0):
        R0, U0, S0 = nm.null_atoms(total)
        assert np.allclose(R0 + U0 + S0, total)
        for _ in range(5):
            j = rng.integers(nm.n)
            for val, null, fn in ((R0[j], R0, nm.quantile_R), (S0[j], S0, nm.quantile_S)):
                direct = (np.sum(null < val - 1e-12) + 0.5 * np.sum(np.abs(null - val) <= 1e-12)) / nm.n
                assert abs(float(fn(val, total)) - direct) < 2e-3
    assert abs(float(nm.quantile_S(np.median(nm.null_atoms(1.0)[2]), 1.0)) - 0.5) < 0.01


def test_far_window_floor_equals_analytic_bias_for_white_noise():
    rng = np.random.default_rng(7); n = 512
    E = tpid.copnorm(rng.standard_normal((600, n)))
    fl = tpid.far_window_floor(E, np.zeros(600, int), min_sep=20, rng=rng)
    assert abs(np.nanmean(fl["total"]) - tpid.gaussian_mi_bias(n, 2, 1)) / tpid.gaussian_mi_bias(n, 2, 1) < 0.15


def test_metrics_run_and_predictive_info_bounds_pair_totals():
    a = theory.ar2_from_oscillation(20, 0.95); rng = np.random.default_rng(8); fs = 256.0
    x = tpid.ar_simulate(a, 1.0, 7680, rng)
    g = tpid.metrics.gaussian_predictive_info(x)
    res = tpid.tpid_gaussian(x, [1, 2], copula=False)
    assert g["pred_info"] >= float(res["total"][0]) - 0.05
    assert 0 < tpid.metrics.lzc(x) < 1.5
    ts = tpid.metrics.acf_timescale(tpid.acf(x, 200), fs)
    assert ts["tau_e"] > 0 and ts["tau_int"] > 0
    bp = tpid.metrics.band_powers(x, fs); assert 0 < bp["rel_alpha"] <= 1
    se = tpid.metrics.spectral_exponent(x, fs); assert np.isfinite(se["exponent"])
