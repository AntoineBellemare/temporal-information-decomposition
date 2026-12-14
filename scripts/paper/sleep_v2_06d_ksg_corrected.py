"""Step 3 correction: excess of KSG over the Gaussian-copula value, data versus surrogates.

Why: the control run (sleep_v2_06c) shows that tpid.gaussianized_surrogate does NOT leave the Gaussian-copula tPID
exactly unchanged (the surrogate's total is 1-2.5 % lower in the median) and that the plain surrogate test is
anti-conservative on stationary Gaussian pseudo-data at short lags. The AR(p) surrogates miss the long-lag
autocorrelation. Both problems are removed to first order by comparing, for every series, the NON-GAUSSIAN part
      D(series) = KSG(series) - GaussianCopula(series)
between the data and its surrogates:   corrected excess = D(data) - mean D(surrogates).
The surrogates are regenerated bit-identically from the seeds used in sleep_v2_06 / 06c (no KSG needed here); their
Gaussian-copula atoms are computed on the full epoch.
Outputs: ksg_corrected_per_epoch.csv, ksg_corrected_controls_per_epoch.csv, ksg_corrected_subject_stage.csv,
         ksg_corrected_group_tests.csv, ksg_corrected_controls_summary.csv, ksg_excess_vs_nonstationarity.csv
"""
import os, sys, warnings, numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleep_v2_common as C
import sleep_v2_06_ksg_surrogates as K6
import sleep_v2_06c_ksg_controls as K6c
import tpid

MEAS = ["total", "R", "S"]


def gc(y):
    r = tpid.tpid_gaussian(y, sorted({l for p in K6.PAIRS for l in p}))
    idx = [int(np.where((r["l1"] == a) & (r["l2"] == b))[0][0]) for a, b in K6.PAIRS]
    return {k: r[k][idx] for k in MEAS}


def mean_gc(series):
    g = [gc(y) for y in series]
    return {k: np.mean([o[k] for o in g], 0) for k in MEAS}


def regenerate_main(x, meta):
    """Same random streams as sleep_v2_06_ksg_surrogates.one_epoch."""
    g = tpid.copnorm(x)
    rng_s = np.random.default_rng([meta["sub_i"], meta["epoch"], 1]); rng_a = np.random.default_rng([meta["sub_i"], meta["epoch"], 2])
    gs = [tpid.gaussianized_surrogate(x, rng_s) for _ in range(K6.N_SURR)]
    p = tpid.select_ar_order(g, K6.P_MAX); a, s = tpid.fit_ar(g, p)
    ar = [tpid.ar_simulate(a, s, len(g), rng_a) for _ in range(K6.N_SURR)]
    d, mg, ma = gc(x), mean_gc(gs), mean_gc(ar)
    return [dict(subject=meta["subject"], stage=meta["stage"], epoch=meta["epoch"], l1=l1, l2=l2,
                 **{f"gcfull_{k}": d[k][j] for k in MEAS}, **{f"gs_gcmean_{k}": mg[k][j] for k in MEAS}, **{f"ar_gcmean_{k}": ma[k][j] for k in MEAS})
            for j, (l1, l2) in enumerate(K6.PAIRS)]


def regenerate_control(x, meta):
    """Same random stream as sleep_v2_06c_ksg_controls.one_epoch."""
    rng = np.random.default_rng([meta["sub_i"], meta["epoch"], 9])
    env, cv = K6c.envelope(x)
    y0 = tpid.gaussianized_surrogate(x, rng); rows = []
    for kind, y in (("stationary", y0), ("envelope", y0 * env)):
        surr = [tpid.gaussianized_surrogate(y, rng) for _ in range(K6.N_SURR)]
        d, m = gc(y), mean_gc(surr)
        rows += [dict(subject=meta["subject"], stage=meta["stage"], epoch=meta["epoch"], kind=kind, l1=l1, l2=l2,
                      **{f"gc_data_{k}": d[k][j] for k in MEAS}, **{f"gc_surr_mean_{k}": m[k][j] for k in MEAS}) for j, (l1, l2) in enumerate(K6.PAIRS)]
    return rows


def run():
    main, ctrl = [], []
    for sub in C.SUBJECTS:
        sel, i0 = K6.select_epochs(sub)
        x, ev = C.load_recording(sub, channels=[K6.CH])
        E = [x[0, i0[m["epoch"]]:i0[m["epoch"]] + C.W].copy() for m in sel]
        for e, m in zip(E, sel):
            main += regenerate_main(e, m)
        for st in C.STAGE_ORDER:
            for e, m in [(e, m) for e, m in zip(E, sel) if m["stage"] == st][:K6c.N_CTRL]:
                ctrl += regenerate_control(e, m)
    return pd.DataFrame(main), pd.DataFrame(ctrl)


def wil(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return stats.wilcoxon(v)[1] if len(v) >= 6 and np.any(v != 0) else np.nan


def analyse(main, ctrl):
    key = ["subject", "stage", "epoch", "l1", "l2"]
    K = pd.read_csv(os.path.join(C.OUT, "ksg_surrogates_per_epoch.csv")).merge(main, on=key)
    nsi = pd.read_csv(os.path.join(C.OUT, "ksg_nonstationarity_index.csv"))[["subject", "epoch", "env_cv"]]
    K = K.merge(nsi, on=["subject", "epoch"])
    for nul in ("gs", "ar"):
        for k in MEAS:
            K[f"{nul}_{k}_corr_excess"] = (K[f"ksg_{k}"] - K[f"gcfull_{k}"]) - (K[f"{nul}_{k}_mean"] - K[f"{nul}_gcmean_{k}"])
            K[f"{nul}_{k}_corr_z"] = K[f"{nul}_{k}_corr_excess"] / K[f"{nul}_{k}_sd"]
            K[f"{nul}_{k}_gc_rel_diff"] = K[f"{nul}_gcmean_{k}"] / K[f"gcfull_{k}"] - 1
    CT = pd.read_csv(os.path.join(C.OUT, "ksg_controls_per_epoch.csv")).merge(ctrl, on=["subject", "stage", "epoch", "kind", "l1", "l2"])
    for k in MEAS:
        CT[f"{k}_raw_excess"] = CT[f"{k}_data"] - CT[f"{k}_surr_mean"]
        CT[f"{k}_corr_excess"] = (CT[f"{k}_data"] - CT[f"gc_data_{k}"]) - (CT[f"{k}_surr_mean"] - CT[f"gc_surr_mean_{k}"])
        CT[f"{k}_corr_z"] = CT[f"{k}_corr_excess"] / CT[f"{k}_surr_sd"]
        CT[f"{k}_gc_rel_diff"] = CT[f"gc_surr_mean_{k}"] / CT[f"gc_data_{k}"] - 1
    # subject x stage means
    rows = []
    for (sub, stage, l1, l2), g in K.groupby(["subject", "stage", "l1", "l2"]):
        for nul in ("gs", "ar"):
            for k in MEAS:
                rows.append(dict(subject=sub, stage=stage, l1=l1, l2=l2, null=nul, measure=k, n_epochs=len(g), ksg_data_mean=g[f"ksg_{k}"].mean(),
                                 gc_data_mean=g[f"gcfull_{k}"].mean(), raw_excess_mean=(g[f"ksg_{k}"] - g[f"{nul}_{k}_mean"]).mean(),
                                 corr_excess_mean=g[f"{nul}_{k}_corr_excess"].mean(), corr_z_mean=g[f"{nul}_{k}_corr_z"].replace([np.inf, -np.inf], np.nan).mean(),
                                 gc_rel_diff_median=g[f"{nul}_{k}_gc_rel_diff"].median()))
    ss = pd.DataFrame(rows)
    allst = ss.groupby(["subject", "l1", "l2", "null", "measure"])[["ksg_data_mean", "gc_data_mean", "raw_excess_mean", "corr_excess_mean", "corr_z_mean", "gc_rel_diff_median"]].mean().reset_index()
    allst["stage"] = "all_stages"; allst["n_epochs"] = ss.groupby(["subject", "l1", "l2", "null", "measure"]).n_epochs.sum().values
    out = []
    for (stage, l1, l2, nul, k), g in pd.concat([ss, allst]).groupby(["stage", "l1", "l2", "null", "measure"]):
        v = g.corr_excess_mean.values
        out.append(dict(stage=stage, l1=l1, l2=l2, l1_ms=1e3 * l1 / C.FS, l2_ms=1e3 * l2 / C.FS, null=nul, measure=k, n_subjects=len(v), n_epochs_total=int(g.n_epochs.sum()),
                        gc_data_median=g.gc_data_mean.median(), raw_excess_median=g.raw_excess_mean.median(), corr_excess_median=np.median(v),
                        corr_excess_min=v.min(), corr_excess_max=v.max(), n_subjects_pos=int((v > 0).sum()),
                        corr_excess_rel_to_gc_median=np.median(v / g.gc_data_mean.values), corr_z_median=g.corr_z_mean.median(),
                        surr_gc_rel_diff_median=g.gc_rel_diff_median.median(), p_wilcoxon=wil(v)))
    G = pd.DataFrame(out); G["q"] = np.nan
    for _, idx in G.groupby(["null", G.stage == "all_stages"]).groups.items():
        p = G.loc[idx, "p_wilcoxon"]; ok = p.notna(); G.loc[p.index[ok], "q"] = multipletests(p[ok], method="fdr_bh")[1]
    # controls: per kind x pair, subject means then across subjects
    cs = []
    for (kind, l1, l2), g in CT.groupby(["kind", "l1", "l2"]):
        r = dict(kind=kind, l1=l1, l2=l2, n_epochs=len(g), n_subjects=g.subject.nunique(), frac_p_le_05_plain_test=(g.total_p_greater <= 0.05).mean())
        for k in MEAS:
            sm = g.groupby("subject")[[f"{k}_raw_excess", f"{k}_corr_excess", f"gc_data_{k}"]].mean()
            r[f"{k}_raw_excess_median"] = sm[f"{k}_raw_excess"].median(); r[f"{k}_corr_excess_median"] = sm[f"{k}_corr_excess"].median()
            r[f"{k}_corr_excess_rel_to_gc_median"] = (sm[f"{k}_corr_excess"] / sm[f"gc_data_{k}"]).median()
            r[f"{k}_corr_excess_n_pos"] = int((sm[f"{k}_corr_excess"] > 0).sum()); r[f"{k}_corr_excess_p"] = wil(sm[f"{k}_corr_excess"].values)
            r[f"{k}_corr_z_median"] = g[f"{k}_corr_z"].replace([np.inf, -np.inf], np.nan).median(); r[f"{k}_surr_gc_rel_diff_median"] = g[f"{k}_gc_rel_diff"].median()
        cs.append(r)
    # real-data corrected excess on the SAME control epochs, for a like-for-like comparison with the envelope control
    same = K.merge(CT[CT.kind == "envelope"][["subject", "epoch", "l1", "l2"]], on=["subject", "epoch", "l1", "l2"])
    for (l1, l2), g in same.groupby(["l1", "l2"]):
        r = dict(kind="real_data_same_epochs", l1=l1, l2=l2, n_epochs=len(g), n_subjects=g.subject.nunique(), frac_p_le_05_plain_test=((1 + g.gs_total_n_ge) / (1 + g.gs_total_n_surr) <= 0.05).mean())
        for k in MEAS:
            sm = g.groupby("subject")[[f"gs_{k}_corr_excess", f"gcfull_{k}"]].mean(); raw = (g[f"ksg_{k}"] - g[f"gs_{k}_mean"]).groupby(g.subject).mean()
            r[f"{k}_raw_excess_median"] = raw.median(); r[f"{k}_corr_excess_median"] = sm[f"gs_{k}_corr_excess"].median()
            r[f"{k}_corr_excess_rel_to_gc_median"] = (sm[f"gs_{k}_corr_excess"] / sm[f"gcfull_{k}"]).median()
            r[f"{k}_corr_excess_n_pos"] = int((sm[f"gs_{k}_corr_excess"] > 0).sum()); r[f"{k}_corr_excess_p"] = wil(sm[f"gs_{k}_corr_excess"].values)
            r[f"{k}_corr_z_median"] = g[f"gs_{k}_corr_z"].replace([np.inf, -np.inf], np.nan).median(); r[f"{k}_surr_gc_rel_diff_median"] = g[f"gs_{k}_gc_rel_diff"].median()
        cs.append(r)
    # relation of the per-epoch corrected excess to amplitude nonstationarity (within subject)
    ns = []
    for (l1, l2), g in K.groupby(["l1", "l2"]):
        rho = g.groupby("subject").apply(lambda s: stats.spearmanr(s.gs_total_corr_excess, s.env_cv)[0])
        ns.append(dict(l1=l1, l2=l2, n_subjects=int(rho.notna().sum()), n_epochs=len(g), rho_median=rho.median(), rho_min=rho.min(), rho_max=rho.max(),
                       n_pos=int((rho > 0).sum()), p_wilcoxon=wil(rho.values)))
    return K, CT, ss, G, pd.DataFrame(cs), pd.DataFrame(ns)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main, ctrl = run()
    K, CT, ss, G, cs, ns = analyse(main, ctrl)
    K.to_csv(os.path.join(C.OUT, "ksg_corrected_per_epoch.csv"), index=False); CT.to_csv(os.path.join(C.OUT, "ksg_corrected_controls_per_epoch.csv"), index=False)
    ss.to_csv(os.path.join(C.OUT, "ksg_corrected_subject_stage.csv"), index=False); G.to_csv(os.path.join(C.OUT, "ksg_corrected_group_tests.csv"), index=False)
    cs.to_csv(os.path.join(C.OUT, "ksg_corrected_controls_summary.csv"), index=False); ns.to_csv(os.path.join(C.OUT, "ksg_excess_vs_nonstationarity.csv"), index=False)
