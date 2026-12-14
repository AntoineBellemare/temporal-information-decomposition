"""Refinement A1-A3: is the stage-related signal more than the rank autocorrelation function?

For every epoch of the KSG subsample and lag pair, the model-free estimate is split exactly into
    KSG(data) = ACF part + excess,
    ACF part  = mean KSG(surrogates) + [GaussianCopula(data) - mean GaussianCopula(surrogates)]
              = what KSG returns for a stationary Gaussian process with the epoch's rank autocorrelation
                (it includes the estimator's own bias, which is the same for data and surrogates),
    excess    = [KSG(data) - GaussianCopula(data)] - mean[KSG(surr) - GaussianCopula(surr)]   (the corrected statistic).
A1  stage differences of the excess (subject x stage means; Friedman, pairwise Wilcoxon, BH-FDR) and, for every stage
    contrast of the KSG atoms, the share carried by the ACF part and by the excess.
A2  the same on the extended sample (Step-3 epochs + epochs added by sleep_v2_12_ksg_extended.py).
A3  share of the excess reproduced by Gaussian surrogates that carry the epoch's amplitude envelope at 2, 0.5 and
    0.25 s resolution, per stage (sleep_v2_13_ksg_envelope.py).
Lag pair (1,2) samples is excluded everywhere: the statistic is not calibrated there.
Outputs (results/paper_v2/sleep/refinement/): ksgA_subject_stage.csv, ksgA_excess_stage_tests.csv,
  ksgA_contrast_decomposition.csv, ksgA_excess_by_stage.csv, ksgA_envelope_share.csv
"""
import os, sys, itertools, warnings, numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleep_v2_common as C

REF = os.path.join(C.OUT, "refinement")
MEAS = ["total", "R", "S"]
CONTRASTS = list(itertools.combinations(C.STAGE_ORDER, 2))
KEYC = [("N3", "Wake"), ("N2", "Wake"), ("REM", "Wake"), ("N2", "N3")]


def wil(d):
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    if len(d) < 6 or np.all(d == 0):
        return np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(stats.wilcoxon(d)[1])


def rank_biserial(d):
    d = np.asarray(d, float); d = d[np.isfinite(d) & (d != 0)]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d)); return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def bh(p):
    p = np.asarray(p, float); q = np.full(len(p), np.nan); ok = np.isfinite(p)
    if ok.sum():
        q[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return q


def load_epochs():
    a = pd.read_csv(os.path.join(C.OUT, "ksg_corrected_per_epoch.csv")); a["sample"] = "original"
    f = os.path.join(REF, "ksg_extended_per_epoch.csv")
    b = pd.read_csv(f) if os.path.exists(f) else a.iloc[:0].copy(); b["sample"] = "added"
    cols = ["subject", "stage", "epoch", "l1", "l2", "env_cv", "sample"] + [f"{p}_{k}" for k in MEAS for p in ("ksg", "gcfull", "gs_gcmean")] + \
           [f"gs_{k}_{s}" for k in MEAS for s in ("mean", "sd")]
    K = pd.concat([a[cols], b[cols]], ignore_index=True); K = K[K.l1 > 1].copy()
    for k in MEAS:
        K[f"excess_{k}"] = (K[f"ksg_{k}"] - K[f"gcfull_{k}"]) - (K[f"gs_{k}_mean"] - K[f"gs_gcmean_{k}"])
        K[f"acf_{k}"] = K[f"ksg_{k}"] - K[f"excess_{k}"]
    return K


def subject_stage(K):
    rows = []
    for sample, Ks in (("original", K[K["sample"] == "original"]), ("extended", K)):
        g = Ks.groupby(["subject", "stage", "l1", "l2"])
        m = g[[f"{p}_{k}" for k in MEAS for p in ("ksg", "gcfull", "acf", "excess")] + ["env_cv"]].mean().reset_index()
        m["n_epochs"] = g.size().values; m["sample"] = sample; rows.append(m)
    return pd.concat(rows, ignore_index=True)


def stage_tests(ss):
    """Friedman and pairwise Wilcoxon on the subject x stage means of the excess (and of the ACF part, for reference)."""
    rows = []
    for (sample, l1, l2), g in ss.groupby(["sample", "l1", "l2"]):
        for k in MEAS:
            for part in ("excess", "acf", "ksg", "gcfull"):
                w = g.pivot(index="subject", columns="stage", values=f"{part}_{k}").reindex(columns=C.STAGE_ORDER); comp = w.dropna()
                chi2, p = stats.friedmanchisquare(*[comp[s].values for s in C.STAGE_ORDER]) if len(comp) >= 6 else (np.nan, np.nan)
                rows.append(dict(sample=sample, l1=l1, l2=l2, measure=k, part=part, test="friedman", contrast="all", n=len(comp), stat=chi2, p=p,
                                 kendall_W=chi2 / (len(comp) * 4) if len(comp) else np.nan, **{f"median_{s}": w[s].median() for s in C.STAGE_ORDER}))
                for a, b in CONTRASTS:
                    d = (w[a] - w[b]).dropna().values
                    rows.append(dict(sample=sample, l1=l1, l2=l2, measure=k, part=part, test="wilcoxon", contrast=f"{a}-{b}", n=len(d), p=wil(d),
                                     median_diff=np.median(d) if len(d) else np.nan, n_pos=int((d > 0).sum()), rank_biserial=rank_biserial(d)))
    T = pd.DataFrame(rows); T["q"] = np.nan
    for _, idx in T.groupby(["sample", "part", "test"]).groups.items():
        T.loc[idx, "q"] = bh(T.loc[idx, "p"].values)
    T["l1_ms"] = 1e3 * T.l1 / C.FS; T["l2_ms"] = 1e3 * T.l2 / C.FS
    return T


def decomposition(ss):
    """Share of every stage contrast of the KSG atoms carried by the ACF part and by the excess."""
    rows = []
    for (sample, l1, l2), g in ss.groupby(["sample", "l1", "l2"]):
        for k in MEAS:
            W = {part: g.pivot(index="subject", columns="stage", values=f"{part}_{k}") for part in ("ksg", "acf", "excess", "gcfull")}
            for a, b in CONTRASTS:
                if a not in W["ksg"] or b not in W["ksg"]:
                    continue
                d = {part: (W[part][a] - W[part][b]).dropna() for part in W}; n = len(d["ksg"])
                if n < 6:
                    continue
                rows.append(dict(sample=sample, l1=l1, l2=l2, l1_ms=1e3 * l1 / C.FS, l2_ms=1e3 * l2 / C.FS, measure=k, contrast=f"{a}-{b}", n=n,
                                 d_ksg_median=d["ksg"].median(), d_acf_median=d["acf"].median(), d_excess_median=d["excess"].median(), d_gc_median=d["gcfull"].median(),
                                 d_ksg_mean=d["ksg"].mean(), d_acf_mean=d["acf"].mean(), d_excess_mean=d["excess"].mean(),
                                 share_acf=d["acf"].mean() / d["ksg"].mean(), share_excess=d["excess"].mean() / d["ksg"].mean(),
                                 share_acf_subject_median=(d["acf"] / d["ksg"]).median(),
                                 p_ksg=wil(d["ksg"].values), p_acf=wil(d["acf"].values), p_excess=wil(d["excess"].values),
                                 rb_ksg=rank_biserial(d["ksg"].values), rb_excess=rank_biserial(d["excess"].values)))
    D = pd.DataFrame(rows)
    for c in ("p_ksg", "p_acf", "p_excess"):
        D[c.replace("p_", "q_")] = np.nan
        for _, idx in D.groupby("sample").groups.items():
            D.loc[idx, c.replace("p_", "q_")] = bh(D.loc[idx, c].values)
    return D


def excess_by_stage(ss):
    """Per stage: median over subjects of the subject means, relative size, test against 0."""
    rows = []
    for (sample, stage, l1, l2), g in ss.groupby(["sample", "stage", "l1", "l2"]):
        for k in MEAS:
            v = g[f"excess_{k}"].values
            rows.append(dict(sample=sample, stage=stage, l1=l1, l2=l2, measure=k, n_subjects=len(v), n_epochs=int(g.n_epochs.sum()),
                             excess_median=np.median(v), excess_min=v.min(), excess_max=v.max(), n_pos=int((v > 0).sum()), p=wil(v),
                             gc_median=g[f"gcfull_{k}"].median(), excess_over_gc=np.median(v / g[f"gcfull_{k}"].values),
                             excess_over_ksg=np.median(v / g[f"ksg_{k}"].values)))
    return pd.DataFrame(rows)


def envelope_share(K, n_boot=2000, seed=0):
    old = pd.read_csv(os.path.join(C.OUT, "ksg_corrected_controls_per_epoch.csv"))
    old = old[old.l1 > 1][["subject", "stage", "epoch", "kind", "l1", "l2"] + [f"{k}_corr_excess" for k in MEAS]].replace({"kind": {"envelope": "env_2s"}})
    f = os.path.join(REF, "ksg_envelope_controls_per_epoch.csv")
    new = pd.read_csv(f); new = new[new.l1 > 1][old.columns]
    ctl = pd.concat([old, new], ignore_index=True)
    eeg = K[K["sample"] == "original"].merge(ctl[["subject", "epoch"]].drop_duplicates(), on=["subject", "epoch"])
    eeg = eeg.rename(columns={f"excess_{k}": f"{k}_corr_excess" for k in MEAS})[old.columns.drop("kind")]; eeg["kind"] = "eeg"
    A = pd.concat([ctl, eeg], ignore_index=True)
    # subject x stage x kind means over epochs and over the five calibrated lag pairs
    sm = A.groupby(["subject", "stage", "kind"])[[f"{k}_corr_excess" for k in MEAS]].mean().reset_index()
    n_ep = A.groupby(["subject", "stage", "kind"]).epoch.nunique().rename("n_epochs").reset_index(); sm = sm.merge(n_ep)
    alls = A.groupby(["subject", "kind"])[[f"{k}_corr_excess" for k in MEAS]].mean().reset_index(); alls["stage"] = "all_stages"
    alls = alls.merge(A.groupby(["subject", "kind"]).epoch.nunique().rename("n_epochs").reset_index())
    sm = pd.concat([sm, alls], ignore_index=True)
    rng = np.random.default_rng(seed); rows = []
    for stage, g in sm.groupby("stage"):
        for k in MEAS:
            w = g.pivot(index="subject", columns="kind", values=f"{k}_corr_excess")
            for kind in [c for c in w.columns if c != "eeg"]:
                x = w[[kind, "eeg"]].dropna(); n = len(x)
                share = x[kind].mean() / x["eeg"].mean()
                bs = [x.iloc[rng.integers(0, n, n)] for _ in range(n_boot)]
                bsr = np.array([b[kind].mean() / b["eeg"].mean() for b in bs])
                rows.append(dict(stage=stage, measure=k, kind=kind, n_subjects=n, n_epochs=int(g[g.kind == kind].n_epochs.sum()),
                                 control_excess_median=x[kind].median(), eeg_excess_median=x["eeg"].median(), control_excess_mean=x[kind].mean(),
                                 eeg_excess_mean=x["eeg"].mean(), share=share, share_ci_lo=np.percentile(bsr, 2.5), share_ci_hi=np.percentile(bsr, 97.5),
                                 n_control_pos=int((x[kind] > 0).sum()), p_control=wil(x[kind].values), p_eeg_minus_control=wil((x["eeg"] - x[kind]).values),
                                 n_eeg_gt_control=int((x["eeg"] > x[kind]).sum())))
    return pd.DataFrame(rows), A


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    K = load_epochs(); ss = subject_stage(K)
    ss.to_csv(os.path.join(REF, "ksgA_subject_stage.csv"), index=False)
    stage_tests(ss).to_csv(os.path.join(REF, "ksgA_excess_stage_tests.csv"), index=False)
    decomposition(ss).to_csv(os.path.join(REF, "ksgA_contrast_decomposition.csv"), index=False)
    excess_by_stage(ss).to_csv(os.path.join(REF, "ksgA_excess_by_stage.csv"), index=False)
    sh, A = envelope_share(K); sh.to_csv(os.path.join(REF, "ksgA_envelope_share.csv"), index=False)
    A.to_csv(os.path.join(REF, "ksgA_envelope_per_epoch.csv"), index=False)
