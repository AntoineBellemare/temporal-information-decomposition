"""Toy v2, step 2a: lag-pair maps of temporal-PID atoms for the toy suite with three estimators.

For each process: N_REP independent realisations of N samples; estimators: Gaussian copula (closed form from
the rank ACF), KSG (k=4, copula-normalised inputs), binned plug-in with 4 quantile bins (binary processes:
plug-in on the symbols) without and with Miller-Madow correction. Ground truth where it exists: exact pmf
(binary chains), Gaussian closed form (i.i.d., AR), Monte-Carlo-integrated mixture MI (noisy sinusoid),
numerical integration (XOR-gated variance process).

Output: results/paper_v2/toy/step2_suite_maps.csv (tidy: process, estimator, l1, l2, mean_*/sd_* per quantity)
"""
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy_v2_common as C
import tpid

N, N_REP, N_JOBS = 10000, 20, 6
LAGS_BIN = list(range(1, 9))
LAGS_CONT = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]
Q = ["I1", "I2", "total", "R", "U1", "U2", "S", "coinfo"]
SUITE = ["iid", "copy", "xor", "hier", "ar1_0.5", "ar1_0.9", "ar1_0.99", "ar2_osc", "sine",
         "logistic", "henon", "logistic_noise", "henon_noise", "xgv"]


def one_rep(name, seed_seq):
    rng = np.random.default_rng(seed_seq)
    kind, gen, _ = C.PROCESSES[name]
    x = gen(N, rng)
    lags = LAGS_BIN if kind == "binary" else LAGS_CONT
    pairs = tpid.lag_pairs(lags)
    rows = []
    g = tpid.tpid_gaussian(x, lags)
    for i, (l1, l2) in enumerate(pairs):
        rows.append(dict(estimator="gaussian_copula", l1=l1, l2=l2, **{q: float(g[q][i]) for q in Q}))
    for l1, l2 in pairs:
        if kind == "binary":
            for corr, lab in (("none", "plugin"), ("mm", "plugin_mm")):
                a = tpid.discrete_tpid(x, l1, l2, 2, correction=corr)
                rows.append(dict(estimator=lab, l1=l1, l2=l2, **{q: float(a[q]) for q in Q}))
        else:
            for corr, lab in (("none", "binned4"), ("mm", "binned4_mm")):
                a = tpid.binned_tpid(x, l1, l2, 4, correction=corr)
                rows.append(dict(estimator=lab, l1=l1, l2=l2, **{q: float(a[q]) for q in Q}))
            a = tpid.ksg_tpid(x, l1, l2, k=4, rng=rng)
            rows.append(dict(estimator="ksg", l1=l1, l2=l2, **{q: float(a[q]) for q in Q}))
    df = pd.DataFrame(rows); df["process"] = name
    return df


def truth(name):
    kind = C.PROCESSES[name][0]
    lags = LAGS_BIN if kind == "binary" else LAGS_CONT
    pairs = tpid.lag_pairs(lags)
    rho = C.gaussian_truth_acf(name, max(lags))
    if rho is not None:
        df = C.gaussian_atoms_from_acf(rho, lags)[["l1", "l2"] + Q]; df["truth_kind"] = "Gaussian closed form"
    elif name in ("copy", "xor", "hier"):
        f, order = {"copy": (lambda p: 0.95 if p[0] else 0.05, 1), "xor": (lambda p: 0.95 if (p[0] ^ p[1]) else 0.05, 2),
                    "hier": (C.hier_p1, 6)}[name]
        pb = C.block_pmf(f, order, max(lags) + 1)
        df = pd.DataFrame([dict(l1=a, l2=b, **{q: C.exact_discrete_atoms(pb, a, b)[q] for q in Q}) for a, b in pairs]); df["truth_kind"] = "exact pmf"
    elif name == "sine":
        rec = []
        for a, b in pairs:
            t = C.sine_truth(C.SINE_T, C.SINE_SD, a, b, n_mc=100000, seed=a * 100 + b)
            at = tpid.mmi_atoms(t["I1"], t["I2"], max(t["I12"], t["I1"], t["I2"]))
            rec.append(dict(l1=a, l2=b, **{q: float(at[q]) for q in Q}, mc_se_total=t["I12_se"]))
        df = pd.DataFrame(rec); df["truth_kind"] = "exact mixture density, Monte-Carlo integration (n=100000)"
    elif name == "xgv":
        tr = C.xgv_truth()
        rec = []
        for a, b in pairs:
            i12 = tr.get((a, b), 0.0); at = tpid.mmi_atoms(0.0, 0.0, i12)
            rec.append(dict(l1=a, l2=b, **{q: float(at[q]) for q in Q}))
        df = pd.DataFrame(rec); df["truth_kind"] = "numerical integration"
    else:
        return None
    df["process"] = name
    return df


if __name__ == "__main__":
    t0 = time.time()
    ss = np.random.SeedSequence(20261110)
    tasks = [(name, s) for name, sq in zip(SUITE, ss.spawn(len(SUITE))) for s in sq.spawn(N_REP)]
    res = C.pmap('toy_v2_step2_suite', 'one_rep', tasks, N_JOBS, 'suite')
    raw = pd.concat(res, ignore_index=True)
    agg = raw.groupby(["process", "estimator", "l1", "l2"])[Q].agg(["mean", "std"])
    agg.columns = [f"{'mean' if s == 'mean' else 'sd'}_{q}" for q, s in agg.columns]
    agg = agg.reset_index(); agg["n_rep"] = N_REP; agg["n_samples"] = N
    tr = [t for t in (truth(n) for n in SUITE) if t is not None]
    T = pd.concat(tr, ignore_index=True).rename(columns={q: f"mean_{q}" for q in Q}); T["estimator"] = "truth"
    out = pd.concat([agg, T], ignore_index=True)
    out["description"] = out.process.map({k: v[2] for k, v in C.PROCESSES.items()})
    out.to_csv(os.path.join(C.OUT, "step2_suite_maps.csv"), index=False)
    print("done", round(time.time() - t0), "s", len(out))
