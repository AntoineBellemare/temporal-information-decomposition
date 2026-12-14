"""Step 4 (Pedro S5): where does the v1 "double dissociation" between S/(S+R) and delta power come from?

Part A - v1 design (functions imported from v1_bias_audit.py): 30-s windows, 6-quantile binning, plug-in MMI PID,
  sources = whole windows shifted by (1,2), (2,6), (4,10) windows (30 s .. 5 min), C3, whole night, no screening
  (as in v1). For every target window in Wake and N3: S/(S+R) of the observed triplet AND of the far-window
  no-dependence null (sources = two same-stage windows >= 10 min away), and the delta-band power fraction
  (0.5-4 Hz / 0.5-45 Hz, Welch) of the target window. Within-stage Spearman correlations between S/(S+R) and
  delta fraction, pooled over windows (as v1 did) and per subject.
Part B - v2 design: within-stage Spearman correlation between the Gaussian-copula S/(S+R) of each primary lag pair
  and delta fraction, per subject (stages with >= 20 kept C3 epochs), tested across subjects (Wilcoxon, BH-FDR over
  28 lag pairs x 5 stages). The same with S/(S+R) computed from the RAW autocorrelation function of the epoch
  (i.e. from its power spectrum, no rank transform): the spectrum-predicted ratio.
Outputs (results/paper_v2/sleep/): s5_v1_windows.csv, s5_v1_correlations.csv, s5_v2_within_stage_per_subject.csv,
  s5_v2_within_stage_summary.csv
"""
import os, sys, warnings, numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleep_v2_common as C
import sleep_v2_03_summarise as P3
import v1_bias_audit as V1
import tpid
from tpid import metrics as M

LAGPAIRS_V1 = [(1, 2), (2, 6), (4, 10)]
FAR = 20
CH = "PSG_C3"


def sp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return np.nan
    return stats.spearmanr(a[ok], b[ok])[0]


# ------------------------------------------------------------------ Part A: v1 design
def v1_subject(sub, rng):
    x, fs, st = V1.load(sub, hours=24.0)
    W = int(30 * fs); nW = len(x) // W
    D = np.stack([V1.disc(x[i * W:(i + 1) * W]) for i in range(nW)])
    delta = np.array([M.band_powers(x[i * W:(i + 1) * W], fs)["rel_delta"] for i in range(nW)])
    a0 = np.arange(nW) * 30; a1 = np.minimum(len(st) - 1, (np.arange(nW) + 1) * 30 - 1)
    stw = np.where(st[a0] == st[a1], st[a0], -1)
    c = C.CHANNELS.index(CH); T = np.load(os.path.join(C.OUT, "per_epoch", f"{sub}_tpid.npz"))
    kept = np.zeros(nW, bool); kept[(T["i0"] // W)[T["reason"][:, c] == 0]] = True
    rows = []
    for k in (0, 3):
        idx = np.where(stw == k)[0]
        if len(idx) < 20: continue
        for t in idx:
            far = idx[np.abs(idx - t) >= FAR]
            for (l1, l2) in LAGPAIRS_V1:
                if t - l2 >= 0 and stw[t - l1] == k and stw[t - l2] == k:
                    R, S = V1.mmi(D[t - l1], D[t - l2], D[t])
                    rows.append(dict(subject=sub, stage=C.STAGES[k], window=int(t), kind="observed", l1=l1, l2=l2, R=R, S=S, delta_frac=delta[t],
                                     kept_v2=bool(kept[t] and kept[t - l1] and kept[t - l2])))
                if len(far) >= 2:
                    for _ in range(5):
                        a_, b_ = rng.choice(far, 2, replace=False)
                        if abs(a_ - b_) >= FAR:
                            R, S = V1.mmi(D[a_], D[b_], D[t])
                            rows.append(dict(subject=sub, stage=C.STAGES[k], window=int(t), kind="far_window", l1=l1, l2=l2, R=R, S=S, delta_frac=delta[t],
                                             kept_v2=bool(kept[t] and kept[a_] and kept[b_])))
                            break
    return pd.DataFrame(rows)


def v1_correlations(df):
    df = df.copy(); df["S_frac"] = df.S / (df.S + df.R)
    rows = []
    for subset, d0 in (("all_windows", df), ("kept_by_v2_screen", df[df.kept_v2])):
        # one value per target window: mean over the lag pairs (the v1 figure pooled lag pairs), and each lag pair
        for lp, d1 in [("mean_over_pairs", d0.groupby(["subject", "stage", "kind", "window"])[["R", "S", "S_frac", "delta_frac"]].mean().reset_index())] + \
                      [(f"{a}-{b}", d0[(d0.l1 == a) & (d0.l2 == b)]) for a, b in LAGPAIRS_V1]:
            for (stage, kind), g in d1.groupby(["stage", "kind"]):
                per = g.groupby("subject").apply(lambda s: pd.Series(dict(rho=sp(s.S_frac, s.delta_frac), rho_R=sp(s.R, s.delta_frac),
                                                                              rho_S=sp(s.S, s.delta_frac), n=len(s)))).dropna(subset=["rho"])
                per = per[per.n >= 20]
                v = per.rho.values
                rows.append(dict(subset=subset, lag_pair=lp, stage=stage, kind=kind, n_windows=len(g), rho_pooled_windows=sp(g.S_frac, g.delta_frac),
                                 rho_pooled_R=sp(g.R, g.delta_frac), rho_pooled_S=sp(g.S, g.delta_frac),
                                 n_subjects=len(v), rho_subject_median=np.median(v) if len(v) else np.nan,
                                 rho_subject_min=v.min() if len(v) else np.nan, rho_subject_max=v.max() if len(v) else np.nan,
                                 n_subjects_negative=int((v < 0).sum()),
                                 p_wilcoxon=stats.wilcoxon(v)[1] if len(v) >= 6 else np.nan,
                                 rho_R_subject_median=per.rho_R.median(), rho_S_subject_median=per.rho_S.median()))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Part B: v2 design
def v2_within_stage():
    c = C.CHANNELS.index(CH); rows = []
    for sub in C.SUBJECTS:
        d = P3.load_tpid(sub); m = np.load(os.path.join(C.OUT, "per_epoch", f"{sub}_metrics.npz"))
        keep = d["reason"][:, c] == 0; prim = np.where(d["l2"] <= 128)[0]
        x, ev = C.load_recording(sub, channels=[CH])
        E = C.epochs_array(x[0], d["i0"][keep])
        raw = tpid.tpid_from_acf(tpid.acf(E, 128), C.LAGS_PRIMARY)            # spectrum-predicted (no rank transform)
        sf_c = d["S_frac"][keep, c][:, prim]; sf_r = raw["S_frac"]; delta = m["rel_delta"][keep, c].astype(float); st = d["stage"][keep]
        tot_c = d["total"][keep, c][:, prim]
        for k, nm in C.STAGES.items():
            ms = st == k
            if ms.sum() < 20: continue
            for j, (l1, l2) in enumerate(zip(raw["l1"], raw["l2"])):
                rows.append(dict(subject=sub, stage=nm, n_epochs=int(ms.sum()), l1=int(l1), l2=int(l2),
                                 rho_copula=sp(sf_c[ms, j], delta[ms]), rho_spectrum=sp(sf_r[ms, j], delta[ms]),
                                 rho_copula_vs_spectrum=sp(sf_c[ms, j], sf_r[ms, j]), rho_total_delta=sp(tot_c[ms, j], delta[ms])))
    per = pd.DataFrame(rows); out = []
    for (stage, l1, l2), g in per.groupby(["stage", "l1", "l2"]):
        r = dict(stage=stage, l1=l1, l2=l2, l1_ms=1e3 * l1 / C.FS, l2_ms=1e3 * l2 / C.FS)
        for q in ("rho_copula", "rho_spectrum", "rho_copula_vs_spectrum", "rho_total_delta"):
            v = g[q].dropna().values
            r[f"{q}_n_subjects"] = len(v); r[f"{q}_median"] = np.median(v) if len(v) else np.nan
            r[f"{q}_min"] = v.min() if len(v) else np.nan; r[f"{q}_max"] = v.max() if len(v) else np.nan
            r[f"{q}_n_pos"] = int((v > 0).sum())
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r[f"{q}_p"] = stats.wilcoxon(v)[1] if len(v) >= 6 and np.any(v != 0) else np.nan
        out.append(r)
    out = pd.DataFrame(out)
    for q in ("rho_copula", "rho_spectrum"):
        ok = out[f"{q}_p"].notna(); out[f"{q}_q"] = np.nan
        out.loc[ok, f"{q}_q"] = multipletests(out.loc[ok, f"{q}_p"], method="fdr_bh")[1]
    return per, out


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    v1 = pd.concat([v1_subject(sub, np.random.default_rng(50 + i)) for i, sub in enumerate(C.SUBJECTS)])
    v1.to_csv(os.path.join(C.OUT, "s5_v1_windows.csv"), index=False)
    v1_correlations(v1).to_csv(os.path.join(C.OUT, "s5_v1_correlations.csv"), index=False)
    per, summ = v2_within_stage()
    per.to_csv(os.path.join(C.OUT, "s5_v2_within_stage_per_subject.csv"), index=False)
    summ.to_csv(os.path.join(C.OUT, "s5_v2_within_stage_summary.csv"), index=False)
