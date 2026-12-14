"""Toy v2, step 2b: estimator benchmark (bias, SD, RMSE) against analytic truth, the v1 sleep configuration
in controlled form, the resolution dependence of binned estimates, and KSG on deterministic maps.

Outputs (results/paper_v2/toy/):
  step2_benchmark_long.csv        bias / SD / RMSE of I1, I2, total, R, S per process x N x estimator (lags (1,2))
  step2_benchmark_asymptote.csv   large-N (4e6) value of the binned estimators (discretisation bias)
  step2_v1config_null.csv         independent sources and target, 6 bins, N = 256 and 7680: observed vs predicted bias
  step2_binned_resolution.csv     binned S, R, total at lags (1,2) versus number of bins, N = 4e6
  step2_ksg_deterministic.csv     KSG estimates versus N for noise-free logistic and Henon maps
"""
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy_v2_common as C
import tpid
from tpid import theory

N_JOBS = 6
NS = [250, 500, 1000, 2000, 4000, 8000, 16000]
N_REP = 100
QS = ["I1", "I2", "total", "R", "S"]
PROCS = {f"ar1_{p}": [p] for p in (0.0, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99)}
PROCS.update({"ar2_mild": [0.5, 0.3], "ar2_osc": list(C.AR2_OSC)})


def sim(coefs, n, rng):
    return rng.standard_normal(n) if (len(coefs) == 1 and coefs[0] == 0.0) else C.gen_ar(coefs, n, rng)


def all_estimators(x, rng, bins=(4, 8)):
    out = []
    g = tpid.tpid_gaussian(x, [1, 2]); out.append(("gaussian_copula", {q: float(g[q][0]) for q in QS}))
    a = tpid.ksg_tpid(x, 1, 2, k=4, rng=rng); out.append(("ksg", {q: float(a[q]) for q in QS}))
    for b in bins:
        for corr, lab in (("none", f"binned{b}"), ("mm", f"binned{b}_mm")):
            a = tpid.binned_tpid(x, 1, 2, b, correction=corr); out.append((lab, {q: float(a[q]) for q in QS}))
    return out


def bench_task(name, n, seed_seq):
    rng = np.random.default_rng(seed_seq)
    rows = []
    for _ in range(N_REP):
        x = sim(PROCS[name], n, rng)
        for est, vals in all_estimators(x, rng):
            rows.append(dict(process=name, n_samples=n, estimator=est, **vals))
    return pd.DataFrame(rows)


def asym_task(name, seed_seq):
    rng = np.random.default_rng(seed_seq); x = sim(PROCS[name], 4_000_000, rng); rows = []
    for b in (4, 8):
        a = tpid.binned_tpid(x, 1, 2, b, correction="none")
        rows.append(dict(process=name, estimator=f"binned{b}", n_samples=len(x), **{q: float(a[q]) for q in QS}))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ v1 configuration: sources independent of the target
def v1_null_task(phi, n, n_rep, seed_seq):
    rng = np.random.default_rng(seed_seq); rows = []
    for _ in range(n_rep):
        s1, s2, y = (sim([phi], n, rng) for _ in range(3))
        d1, d2, dy = (tpid.discretize(v, 6) for v in (s1, s2, y))
        for corr, lab in (("none", "binned6"), ("mm", "binned6_mm")):
            i1 = tpid.discrete_mi(d1, dy, 6, 6, corr); i2 = tpid.discrete_mi(d2, dy, 6, 6, corr)
            i12 = tpid.discrete_mi(d1 * 6 + d2, dy, 36, 6, corr)
            a = tpid.mmi_atoms(i1, i2, i12); rows.append(dict(phi=phi, n_samples=n, estimator=lab, **{q: float(a[q]) for q in QS}))
        c1, c2, cy = (tpid.copnorm(v) for v in (s1, s2, y))
        Cm = np.corrcoef(np.vstack([c1, c2, cy]))
        a = tpid.mmi_atoms(*tpid.gaussian_triplet_mi(Cm[0, 2], Cm[1, 2], Cm[0, 1]))
        rows.append(dict(phi=phi, n_samples=n, estimator="gaussian_copula", **{q: float(a[q]) for q in QS}))
        i1 = tpid.ksg_mi(c1, cy, 4, rng); i2 = tpid.ksg_mi(c2, cy, 4, rng); i12 = tpid.ksg_mi(np.column_stack([c1, c2]), cy, 4, rng)
        a = tpid.mmi_atoms(i1, i2, i12); rows.append(dict(phi=phi, n_samples=n, estimator="ksg", **{q: float(a[q]) for q in QS}))
    return pd.DataFrame(rows)


def resolution_task(name, seed_seq):
    rng = np.random.default_rng(seed_seq); x = C.PROCESSES[name][1](4_000_000, rng); rows = []
    for b in (2, 4, 8, 16, 32, 64):
        for corr in ("none", "mm"):
            a = tpid.binned_tpid(x, 1, 2, b, correction=corr)
            rows.append(dict(process=name, n_bins=b, correction=corr, n_samples=len(x), **{q: float(a[q]) for q in QS}))
    return pd.DataFrame(rows)


def ksg_det_task(name, n, seed_seq):
    rng = np.random.default_rng(seed_seq); x = C.PROCESSES[name][1](n, rng)
    a = tpid.ksg_tpid(x, 1, 2, k=4, rng=rng)
    return dict(process=name, n_samples=n, **{q: float(a[q]) for q in QS})


if __name__ == "__main__":
    t0 = time.time(); ss = np.random.SeedSequence(20261111)
    s_bench, s_asym, s_null, s_res, s_det = ss.spawn(5)
    # A. sample size x autocorrelation
    tasks = [(name, n) for name in PROCS for n in NS]
    res = C.pmap('toy_v2_step2_benchmark', 'bench_task', [(nm, n, s) for (nm, n), s in zip(tasks, s_bench.spawn(len(tasks)))], N_JOBS, 'bench')
    raw = pd.concat(res, ignore_index=True)
    truth = {}
    for name, coefs in PROCS.items():
        rho = np.r_[1.0, 0.0, 0.0] if coefs == [0.0] else theory.ar_acf(coefs, 2)
        g = C.gaussian_atoms_from_acf(rho, [1, 2]).iloc[0]; truth[name] = {q: float(g[q]) for q in QS}
    long = raw.melt(id_vars=["process", "n_samples", "estimator"], value_vars=QS, var_name="quantity", value_name="value")
    agg = long.groupby(["process", "n_samples", "estimator", "quantity"]).value.agg(mean="mean", sd=lambda v: v.std(ddof=1), n_rep="count").reset_index()
    agg["truth"] = [truth[p][q] for p, q in zip(agg.process, agg.quantity)]
    agg["bias"] = agg["mean"] - agg["truth"]; agg["rmse"] = np.sqrt(agg.bias ** 2 + agg.sd ** 2)
    agg["lag1_autocorr"] = agg.process.map({k: (0.0 if v == [0.0] else float(theory.ar_acf(v, 1)[1])) for k, v in PROCS.items()})
    agg.to_csv(os.path.join(C.OUT, "step2_benchmark_long.csv"), index=False)
    print("A done", round(time.time() - t0)); sys.stdout.flush()
    res = C.pmap('toy_v2_step2_benchmark', 'asym_task', [(nm, s) for nm, s in zip(PROCS, s_asym.spawn(len(PROCS)))], 3, 'asym')
    asy = pd.concat(res, ignore_index=True)
    for q in QS:
        asy[f"truth_{q}"] = [truth[p][q] for p in asy.process]
    asy.to_csv(os.path.join(C.OUT, "step2_benchmark_asymptote.csv"), index=False)
    # B. v1 configuration
    cfg = [(phi, n) for phi in (0.0, 0.5, 0.9, 0.99, 0.999) for n in (256, 7680)]
    res = C.pmap('toy_v2_step2_benchmark', 'v1_null_task', [(phi, n, 200, s) for (phi, n), s in zip(cfg, s_null.spawn(len(cfg)))], N_JOBS, 'v1null')
    raw = pd.concat(res, ignore_index=True)
    long = raw.melt(id_vars=["phi", "n_samples", "estimator"], value_vars=QS, var_name="quantity", value_name="value")
    agg = long.groupby(["phi", "n_samples", "estimator", "quantity"]).value.agg(mean="mean", sd=lambda v: v.std(ddof=1), n_rep="count").reset_index()
    pred = []
    for _, r in agg.iterrows():
        rho = r.phi ** np.arange(0, int(r.n_samples), dtype=float)
        neff = float(tpid.effective_n(rho, rho, int(r.n_samples))) if r.phi > 0 else float(r.n_samples)
        p_eff = p_iid = np.nan
        if r.estimator == "binned6":
            p_eff = tpid.plugin_bias_iid(neff, 6)[{"I1": "I1", "I2": "I1", "total": "I12", "R": "R", "S": "S"}[r.quantity]]
            p_iid = tpid.plugin_bias_iid(r.n_samples, 6)[{"I1": "I1", "I2": "I1", "total": "I12", "R": "R", "S": "S"}[r.quantity]]
        elif r.estimator == "gaussian_copula":
            def gb(n_):
                if n_ <= 4:
                    return np.nan
                b1, b12 = tpid.gaussian_mi_bias(n_, 1, 1), tpid.gaussian_mi_bias(n_, 2, 1)
                return {"I1": b1, "I2": b1, "total": b12, "R": b1, "S": b12 - b1}[r.quantity]
            p_eff, p_iid = gb(neff), gb(r.n_samples)
        pred.append((neff, p_eff, p_iid))
    agg["n_eff_bartlett"], agg["predicted_bias_neff"], agg["predicted_bias_iid"] = zip(*pred)
    agg["truth"] = 0.0
    agg.to_csv(os.path.join(C.OUT, "step2_v1config_null.csv"), index=False)
    print("B done", round(time.time() - t0)); sys.stdout.flush()
    # C. binned resolution
    names = ["logistic", "henon", "logistic_noise", "henon_noise", "ar1_0.9", "ar2_osc"]
    res = C.pmap('toy_v2_step2_benchmark', 'resolution_task', [(nm, s) for nm, s in zip(names, s_res.spawn(len(names)))], 3, 'res')
    rs = pd.concat(res, ignore_index=True)
    for nm in ("ar1_0.9", "ar2_osc"):
        g = C.gaussian_atoms_from_acf(C.gaussian_truth_acf(nm, 2), [1, 2]).iloc[0]
        for q in QS:
            rs.loc[rs.process == nm, f"truth_{q}"] = float(g[q])
    rs.to_csv(os.path.join(C.OUT, "step2_binned_resolution.csv"), index=False)
    # D. KSG on deterministic maps
    cfg = [(nm, n) for nm in ("logistic", "henon", "logistic_noise", "henon_noise") for n in (1000, 4000, 16000, 64000) for _ in range(10)]
    res = C.pmap('toy_v2_step2_benchmark', 'ksg_det_task', [(nm, n, s) for (nm, n), s in zip(cfg, s_det.spawn(len(cfg)))], N_JOBS, 'ksgdet')
    kd = pd.DataFrame(res)
    kd = kd.groupby(["process", "n_samples"])[QS].agg(["mean", "std"]); kd.columns = [f"{'mean' if s == 'mean' else 'sd'}_{q}" for q, s in kd.columns]
    kd = kd.reset_index(); kd["n_rep"] = 10
    kd.to_csv(os.path.join(C.OUT, "step2_ksg_deterministic.csv"), index=False)
    print("done", round(time.time() - t0), "s")
