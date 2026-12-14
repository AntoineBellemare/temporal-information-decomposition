"""Toy v2, step 4 (check): is the Gaussian tPID of a gaussianized surrogate identical to that of the copula-normalised data?

Three ways of computing the Gaussian total information and synergy at lags (1,2) on the copula-normalised data xc and on
tpid.gaussianized_surrogate(x): (a) as tpid.tpid_gaussian does it (re-normalise ranks, linear biased ACF), (b) no re-normalisation,
linear biased ACF, (c) no re-normalisation, circular ACF (the quantity that phase randomisation preserves exactly).
Output: results/paper_v2/toy/step4_surrogate_identity_check.csv
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy_v2_common as C
import tpid


def circ_acf(v, K):
    F = np.fft.rfft(v - v.mean()); ac = np.fft.irfft(np.abs(F) ** 2, n=len(v))[:K + 1]
    return ac / ac[0]


if __name__ == "__main__":
    rows = []
    names = ["ar1_0.9", "ar2_osc", "ar2_cubed", "sine", "logistic", "henon", "logistic_noise", "henon_noise", "xgv"]
    for name, sq in zip(names, np.random.SeedSequence(20261115).spawn(len(names))):
        for rep, s in enumerate(sq.spawn(20)):
            rng = np.random.default_rng(s); x = C.PROCESSES[name][1](15000, rng)
            xc = tpid.copnorm(x); su = tpid.gaussianized_surrogate(x, rng)
            for lab, f in (("a_copula_linear", lambda v: tpid.acf(tpid.copnorm(v), 2)), ("b_raw_linear", lambda v: tpid.acf(v, 2)), ("c_raw_circular", lambda v: circ_acf(v, 2))):
                gd, gs = tpid.tpid_from_acf(f(xc), [1, 2]), tpid.tpid_from_acf(f(su), [1, 2])
                rows.append(dict(process=name, rep=rep, method=lab, total_data=float(gd["total"][0]), total_surr=float(gs["total"][0]),
                                 S_data=float(gd["S"][0]), S_surr=float(gs["S"][0])))
    raw = pd.DataFrame(rows); raw["d_total"] = raw.total_data - raw.total_surr; raw["d_S"] = raw.S_data - raw.S_surr
    g = raw.groupby(["process", "method"], sort=False).agg(mean_total_data=("total_data", "mean"), mean_d_total=("d_total", "mean"), sd_d_total=("d_total", lambda v: v.std(ddof=1)),
                                                             max_abs_d_total=("d_total", lambda v: np.abs(v).max()), mean_d_S=("d_S", "mean"),
                                                             max_abs_d_S=("d_S", lambda v: np.abs(v).max()), n_rep=("rep", "count")).reset_index()
    g["rel_mean_d_total_pct"] = 100 * g.mean_d_total / g.mean_total_data.where(g.mean_total_data > 1e-3)
    g["n_samples"] = 15000
    g.to_csv(os.path.join(C.OUT, "step4_surrogate_identity_check.csv"), index=False)
    print(g.round(5).to_string())
