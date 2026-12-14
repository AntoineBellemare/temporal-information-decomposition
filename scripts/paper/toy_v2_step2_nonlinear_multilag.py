"""Toy v2, step 2c: (i) nonlinear check - KSG atoms on the data against KSG atoms on gaussianized surrogates;
(ii) multi-lag Shannon observables that need no PID (predictive information, O-information) for 2-6 lags.

Outputs (results/paper_v2/toy/):
  step2_nonlinear_check.csv        per process x lag pair x quantity: data mean, surrogate mean/SD, z, fraction of
                                   realisations in which the data exceed all surrogates
  step2_nonlinear_check_raw.csv    per realisation values
  step2_multilag.csv               predictive information, TC, DTC, O-information for lags 1..k (k = 2..6) and selected lag sets
"""
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy_v2_common as C
import tpid
from tpid import theory

N, N_REAL, N_SURR, N_JOBS = 5000, 10, 39, 6
PAIRS = [(1, 2), (1, 3), (2, 3), (2, 4), (5, 10)]
QS = ["I1", "I2", "total", "R", "S", "coinfo"]
NAMES = ["iid", "ar1_0.9", "ar2_osc", "ar2_cubed", "sine", "logistic", "henon", "logistic_noise", "henon_noise", "xgv"]


def nl_task(name, real, seed_seq):
    rng = np.random.default_rng(seed_seq)
    x = C.PROCESSES[name][1](N, rng)
    rows = []
    series = [("data", x)] + [(f"surr{i}", tpid.gaussianized_surrogate(x, rng)) for i in range(N_SURR)]
    for lab, s in series:
        g = tpid.tpid_gaussian(s, sorted({l for p in PAIRS for l in p}))
        gi = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(g["l1"], g["l2"]))}
        for l1, l2 in PAIRS:
            a = tpid.ksg_tpid(s, l1, l2, k=4, rng=rng)
            rows.append(dict(process=name, realisation=real, series=lab, l1=l1, l2=l2, **{q: float(a[q]) for q in QS},
                             gc_total=float(g["total"][gi[(l1, l2)]]), gc_S=float(g["S"][gi[(l1, l2)]])))
    return pd.DataFrame(rows)


def multilag_est_task(name, seed_seq):
    """Estimated multi-lag measures for non-Gaussian continuous processes."""
    rng = np.random.default_rng(seed_seq); rows = []
    x = C.PROCESSES[name][1](1_000_000, rng)
    rho = tpid.acf(tpid.copnorm(x[:200000]), 20)
    sym = (x > np.median(x)).astype(np.int64)
    xs = tpid.copnorm(x[:10000])
    for lags in LAGSETS:
        g = tpid.multilag_info(rho, lags)
        rows.append(dict(process=name, lags=str(tuple(lags)), method="Gaussian copula (N=200000)", **g))
        b = C.plugin_multilag(sym, lags, 2)
        rows.append(dict(process=name, lags=str(tuple(lags)), method="median-binarised plug-in (N=1000000)", **b))
        L = max(lags); n = len(xs) - L
        S = np.column_stack([xs[L - l: L - l + n] for l in lags])
        rows.append(dict(process=name, lags=str(tuple(lags)), method="KSG k=4 (N=10000), predictive information only",
                         pred_info=float(tpid.ksg_mi(S, xs[L:], 4, rng)), n_lags=len(lags)))
    return pd.DataFrame(rows)


LAGSETS = [list(range(1, k + 1)) for k in range(2, 7)] + [[1, 3], [1, 2, 5, 6], [5, 6], [5, 10], [5, 10, 15]]

if __name__ == "__main__":
    t0 = time.time(); ss = np.random.SeedSequence(20261112); s_nl, s_ml = ss.spawn(2)
    if '--multilag-only' not in sys.argv:
        rawf = os.path.join(C.OUT, "step2_nonlinear_check_raw.csv")
        if '--aggregate-only' in sys.argv:
            raw = pd.read_csv(rawf)
        else:
            tasks = [(nm, r, s) for nm, sq in zip(NAMES, s_nl.spawn(len(NAMES))) for r, s in enumerate(sq.spawn(N_REAL))]
            raw = pd.concat(C.pmap("toy_v2_step2_nonlinear_multilag", "nl_task", tasks, N_JOBS, "nl"), ignore_index=True)
            raw.to_csv(rawf, index=False)
        # Difference statistics: KSG minus Gaussian-copula estimate on the SAME series. Phase-randomised surrogates do not reproduce
        # the Gaussian-copula tPID of the data exactly (wrap-around of the circular ACF, re-normalisation), which biases a direct
        # comparison of KSG values for highly predictable linear processes; the difference cancels that mismatch.
        raw["total_minus_gc"] = raw["total"] - raw["gc_total"]; raw["S_minus_gc"] = raw["S"] - raw["gc_S"]
        rec = []
        for (name, l1, l2), g in raw.groupby(["process", "l1", "l2"], sort=False):
            for q in QS + ["total_minus_gc", "S_minus_gc", "gc_total", "gc_S"]:
                d = g[g.series == "data"].set_index("realisation")[q]
                s = g[g.series != "data"].groupby("realisation")[q]
                z = (d - s.mean()) / s.std(ddof=1)
                rec.append(dict(process=name, l1=l1, l2=l2, quantity=q, data_mean=d.mean(), data_sd=d.std(ddof=1),
                                surrogate_mean=s.mean().mean(), surrogate_sd_within=s.std(ddof=1).mean(), z_mean=z.mean(), z_min=z.min(), z_max=z.max(),
                                frac_real_data_above_all_surr=(d > s.max()).mean(), frac_real_data_below_all_surr=(d < s.min()).mean(),
                                n_realisations=len(d), n_surrogates=N_SURR, n_samples=N))
        pd.DataFrame(rec).to_csv(os.path.join(C.OUT, "step2_nonlinear_check.csv"), index=False)
        print("nonlinear done", round(time.time() - t0)); sys.stdout.flush()
        if '--aggregate-only' in sys.argv:
            sys.exit(0)

    # ---------------- multi-lag
    rows = []
    gauss = {"ar1_0.9": 0.9 ** np.arange(0, 21.0), "ar2_osc": theory.ar_acf(C.AR2_OSC, 20),
             "powerlaw_beta1": C.powerlaw_acf(1.0, 0.002, 20), "sine (Gaussian ACF model)": theory.noisy_sine_acf(20, 0.04, 20)}
    for name, rho in gauss.items():
        for lags in LAGSETS:
            rows.append(dict(process=name, lags=str(tuple(lags)), method="Gaussian closed form", **tpid.multilag_info(rho, lags)))
    disc = {"copy": (lambda p: 0.95 if p[0] else 0.05, 1), "xor": (lambda p: 0.95 if (p[0] ^ p[1]) else 0.05, 2), "hier": (C.hier_p1, 6)}
    for name, (f, order) in disc.items():
        pb = C.block_pmf(f, order, 16)
        for lags in LAGSETS:
            rows.append(dict(process=name, lags=str(tuple(lags)), method="exact pmf", **C.exact_discrete_multilag(pb, lags)))
    est = C.pmap("toy_v2_step2_nonlinear_multilag", "multilag_est_task",
                 [(nm, s) for nm, s in zip(["logistic", "henon", "logistic_noise", "henon_noise", "xgv", "sine"], s_ml.spawn(6))], 6, "ml")
    out = pd.concat([pd.DataFrame(rows)] + est, ignore_index=True)
    out.to_csv(os.path.join(C.OUT, "step2_multilag.csv"), index=False)
    print("done", round(time.time() - t0), "s")
