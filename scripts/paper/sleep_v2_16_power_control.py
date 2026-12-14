"""Refinement C: do stage differences of the tPID measures survive control for power?  (C3, kept epochs)

C2  Residualisation. Targets: total, R, S, S/(S+R), co-information/total at the 15 lag pairs where R and S are above
    5x the no-dependence floor. Covariate sets:
      abs    log10 absolute broadband power (0.5-45 Hz) of the filtered epoch              (pure amplitude control)
      power  abs + relative power in delta, theta, alpha, sigma, beta, gamma + aperiodic exponent  (amplitude + spectral shape)
    Cross-fitted predictions: the model (linear regression; histogram gradient boosting) is trained on the epochs of
    the other nine subjects, all stages pooled, and applied to the held-out subject; residual = observed - predicted.
    Stage contrasts of the subject x stage means of the residuals: Wilcoxon signed-rank, BH-FDR across
    15 lag pairs x 5 measures x 10 contrasts within each variant. "raw" = the same tests on the unadjusted values.
C3  Power-matched comparison. Within subject, the epochs of two stages are matched on relative delta power and
    log10 absolute broadband power by coarsened exact matching (bins of 0.05 and 0.1; coarser 0.1 and 0.2 as a
    sensitivity analysis). Matched contrast = sum_b w_b (mean_A,b - mean_B,b) / sum_b w_b, w_b = min(n_A,b, n_B,b);
    subjects with at least 10 matched epochs enter the Wilcoxon test (contrasts with at least 6 such subjects).
C4  Closed-form simulation: a fixed process observed with additive white noise, rho_obs(k) = rho(k) SNR / (1 + SNR).
Outputs (results/paper_v2/sleep/refinement/): power_resid_fit.csv, power_resid_stage_tests.csv, power_resid_summary.csv,
  power_matched_subject.csv, power_matched_tests.csv, power_matched_feasibility.csv, power_snr_simulation.csv
"""
import os, sys, itertools, warnings, numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleep_v2_common as C
import sleep_v2_03_summarise as P3
import tpid

REF = os.path.join(C.OUT, "refinement")
CH = "PSG_C3"
MEASURES = ["total", "R", "S", "S_frac", "coinfo_norm"]
REL = ["rel_delta", "rel_theta", "rel_alpha", "rel_sigma", "rel_beta", "rel_gamma"]
COVSETS = {"abs": ["logpow_total"], "power": ["logpow_total"] + REL + ["exponent"]}
CONTRASTS = list(itertools.combinations(C.STAGE_ORDER, 2))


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


def load():
    """Kept C3 epochs of all subjects: targets at the 15 interpretable lag pairs and the power covariates."""
    ip = pd.read_csv(os.path.join(C.OUT, "interpretable_lag_pairs_C3.csv")); ip = ip[(ip.grid == "primary") & ip.interp_balance]
    pairs = [(int(a), int(b)) for a, b in ip[["l1", "l2"]].values]; c = C.CHANNELS.index(CH); parts = []
    for sub in C.SUBJECTS:
        d = P3.load_tpid(sub); m = np.load(os.path.join(C.OUT, "per_epoch", f"{sub}_metrics.npz")); keep = d["reason"][:, c] == 0
        idx = [int(np.where((d["l1"] == a) & (d["l2"] == b))[0][0]) for a, b in pairs]
        df = pd.DataFrame({"subject": sub, "stage": [C.STAGES[s] for s in d["stage"][keep]]})
        for k in REL + ["exponent"]:
            df[k] = m[k][keep, c].astype(float)
        df["logpow_total"] = m["logpow_delta"][keep, c].astype(float) - np.log10(m["rel_delta"][keep, c].astype(float))   # log10 V^2, 0.5-45 Hz
        for meas in MEASURES:
            for j, (a, b) in zip(idx, pairs):
                df[f"{meas}|{a}|{b}"] = d[meas][keep, c][:, j].astype(float)
        parts.append(df)
    return pd.concat(parts, ignore_index=True), pairs


def _model(kind):
    if kind == "linear":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression())
    return make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingRegressor(max_iter=200, random_state=0))


def _crossfit(X, y, groups, kind):
    pred = np.full(len(y), np.nan)
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("ignore")
        for sub in C.SUBJECTS:
            te = groups == sub; tr = (~te) & np.isfinite(y)
            pred[te] = _model(kind).fit(X[tr], y[tr]).predict(X[te])
    return pred


def residualise(D, pairs, n_jobs=6):
    targets = [f"{m}|{a}|{b}" for m in MEASURES for a, b in pairs]
    jobs = [(t, cs, kind) for t in targets for cs in COVSETS for kind in ("linear", "hgb")]
    # serial: process and thread pools cannot create pipes in the sandbox used for these runs
    preds = [_crossfit(D[COVSETS[cs]].values, D[t].values, D.subject.values, kind) for t, cs, kind in jobs]
    res = {"raw": D[targets].copy()}; fit = []
    for (t, cs, kind), p in zip(jobs, preds):
        v = f"{cs}_{kind}"; res.setdefault(v, pd.DataFrame(index=D.index))[t] = D[t].values - p
        y = D[t].values; ok = np.isfinite(y) & np.isfinite(p)
        # R2 within subject: 1 - SSE / SST with each subject's own mean
        sse = sst = 0.0
        for sub in C.SUBJECTS:
            ms = ok & (D.subject.values == sub); sse += np.sum((y[ms] - p[ms]) ** 2); sst += np.sum((y[ms] - y[ms].mean()) ** 2)
        m, a, b = t.split("|")
        fit.append(dict(measure=m, l1=int(a), l2=int(b), covariates=cs, model=kind, n_epochs=int(ok.sum()), r2_within_subject=1 - sse / sst,
                        spearman=stats.spearmanr(y[ok], p[ok])[0]))
    return res, pd.DataFrame(fit)


def stage_tests(D, res):
    rows = []
    for variant, R in res.items():
        R = R.copy(); R["subject"] = D.subject.values; R["stage"] = D.stage.values
        cnt = R.groupby(["subject", "stage"]).size(); sm = R.groupby(["subject", "stage"]).mean(numeric_only=True)[cnt >= 5].reset_index()
        for t in [c for c in R.columns if "|" in c]:
            m, a, b = t.split("|"); w = sm.pivot(index="subject", columns="stage", values=t).reindex(columns=C.STAGE_ORDER)
            for s1, s2 in CONTRASTS:
                d = (w[s1] - w[s2]).dropna().values
                rows.append(dict(variant=variant, measure=m, l1=int(a), l2=int(b), contrast=f"{s1}-{s2}", n=len(d), median_diff=np.median(d),
                                 mean_diff=d.mean(), n_pos=int((d > 0).sum()), rank_biserial=rank_biserial(d), p=wil(d)))
    T = pd.DataFrame(rows); T["q"] = np.nan
    for _, idx in T.groupby("variant").groups.items():
        T.loc[idx, "q"] = bh(T.loc[idx, "p"].values)
    return T


def summarise(T):
    raw = T[T.variant == "raw"].set_index(["measure", "l1", "l2", "contrast"]); rows = []
    for variant, g in T.groupby("variant"):
        g = g.set_index(["measure", "l1", "l2", "contrast"]); j = raw.join(g, lsuffix="_raw", rsuffix="_adj")
        for scope, jj in [("all_contrasts", j)] + [(c, j.xs(c, level="contrast", drop_level=False)) for c in ("Wake-N3", "Wake-N2", "Wake-REM", "N2-N3", "N3-REM")]:
            for m, x in jj.groupby(level="measure"):
                sig = x.q_raw < 0.05; same = np.sign(x.rank_biserial_raw) == np.sign(x.rank_biserial_adj)
                ratio = (x.median_diff_adj / x.median_diff_raw)[sig]
                rows.append(dict(variant=variant, scope=scope, measure=m, n_tests=len(x), n_sig_raw=int(sig.sum()), n_sig_adj=int((x.q_adj < 0.05).sum()),
                                 n_raw_sig_still_sig_same_sign=int((sig & (x.q_adj < 0.05) & same).sum()),
                                 n_raw_sig_now_sig_opposite_sign=int((sig & (x.q_adj < 0.05) & ~same).sum()),
                                 median_abs_rb_raw=float(x.rank_biserial_raw.abs().median()), median_abs_rb_adj=float(x.rank_biserial_adj.abs().median()),
                                 median_abs_diff_raw=float(x.median_diff_raw.abs().median()), median_abs_diff_adj=float(x.median_diff_adj.abs().median()),
                                 median_remaining_fraction_of_raw_sig=float(ratio.median()) if sig.any() else np.nan,
                                 r_effect_sizes=float(np.corrcoef(x.rank_biserial_raw, x.rank_biserial_adj)[0, 1]) if len(x) > 2 else np.nan))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ C3 matching
def matched(D, pairs, w_delta=0.05, w_pow=0.1, min_matched=10):
    targets = [f"{m}|{a}|{b}" for m in MEASURES for a, b in pairs]
    D = D.copy(); D["b1"] = np.floor(D.rel_delta / w_delta).astype(int); D["b2"] = np.floor(D.logpow_total / w_pow).astype(int)
    rows = []
    for sub, g in D.groupby("subject"):
        for s1, s2 in CONTRASTS:
            A, B = g[g.stage == s1], g[g.stage == s2]
            if len(A) < 5 or len(B) < 5:
                continue
            ca = A.groupby(["b1", "b2"]).size(); cb = B.groupby(["b1", "b2"]).size(); common = ca.index.intersection(cb.index)
            w = np.minimum(ca.loc[common], cb.loc[common]) if len(common) else pd.Series(dtype=float)
            r = dict(subject=sub, contrast=f"{s1}-{s2}", n_A=len(A), n_B=len(B), n_matched=int(w.sum()) if len(w) else 0, n_bins=len(common),
                     bins=f"{w_delta:g}/{w_pow:g}")
            if len(w) and w.sum() > 0:
                ma = A.groupby(["b1", "b2"])[targets + ["rel_delta", "logpow_total"]].mean().loc[common]
                mb = B.groupby(["b1", "b2"])[targets + ["rel_delta", "logpow_total"]].mean().loc[common]
                diff = (ma - mb).mul(w, axis=0).sum() / w.sum()
                r.update({f"d_{t}": diff[t] for t in targets}); r["d_rel_delta_matched"] = diff["rel_delta"]; r["d_logpow_matched"] = diff["logpow_total"]
                r["d_rel_delta_unmatched"] = A.rel_delta.mean() - B.rel_delta.mean(); r["d_logpow_unmatched"] = A.logpow_total.mean() - B.logpow_total.mean()
                r.update({f"u_{t}": A[t].mean() - B[t].mean() for t in targets})
            rows.append(r)
    S = pd.DataFrame(rows); tests = []
    feas = S.groupby("contrast").apply(lambda g: pd.Series(dict(bins=g.bins.iloc[0], n_subjects_both_stages=len(g), n_subjects_matched_ge_min=int((g.n_matched >= min_matched).sum()),
                                                               matched_epochs_total=int(g.n_matched.sum()), matched_epochs_median=float(g.n_matched.median()),
                                                               d_rel_delta_unmatched=g.d_rel_delta_unmatched.median(), d_rel_delta_matched=g.d_rel_delta_matched.median(),
                                                               d_logpow_unmatched=g.d_logpow_unmatched.median(), d_logpow_matched=g.d_logpow_matched.median()))).reset_index()
    for c, g in S.groupby("contrast"):
        g = g[g.n_matched >= min_matched]
        if len(g) < 6:
            continue
        for t in targets:
            m, a, b = t.split("|"); d = g[f"d_{t}"].values; u = g[f"u_{t}"].values
            tests.append(dict(bins=f"{w_delta:g}/{w_pow:g}", contrast=c, measure=m, l1=int(a), l2=int(b), n=len(d), matched_epochs_total=int(g.n_matched.sum()),
                              median_diff_matched=np.median(d), n_pos_matched=int((d > 0).sum()), rb_matched=rank_biserial(d), p_matched=wil(d),
                              median_diff_unmatched_same_subjects=np.median(u), rb_unmatched_same_subjects=rank_biserial(u), p_unmatched_same_subjects=wil(u)))
    Tt = pd.DataFrame(tests)
    if len(Tt):
        Tt["q_matched"] = bh(Tt.p_matched.values); Tt["q_unmatched_same_subjects"] = bh(Tt.p_unmatched_same_subjects.values)
    return S, Tt, feas


# ------------------------------------------------------------------ C4 simulation
def snr_simulation():
    K = 128; fs = C.FS
    osc = tpid.theory.ar_acf(tpid.theory.ar2_from_oscillation(period=fs / 10.0, r=0.97), K)               # 10 Hz AR(2) oscillator
    f = np.fft.rfftfreq(1 << 16, 1 / fs); psd = np.where((f >= 0.5) & (f <= 60), np.maximum(f, 1e-9) ** -2.0, 0.0)   # 1/f^2 background, 0.5-60 Hz
    bg = np.fft.irfft(psd)[:K + 1]; bg = bg / bg[0]
    procs = {"AR(2) oscillator, 10 Hz": osc, "oscillator (30 % of variance) + 1/f^2 background": 0.3 * osc + 0.7 * bg}
    pairs = [(2, 8), (4, 16), (8, 32), (16, 64)]; lags = sorted({l for p in pairs for l in p}); rows = []
    for name, rho in procs.items():
        for snr_db in np.arange(-10, 31, 2.0):
            snr = 10 ** (snr_db / 10); r = rho.copy(); r[1:] *= snr / (1 + snr)
            a = tpid.tpid_from_acf(r, lags)
            for a_, b_ in pairs:
                j = int(np.where((a["l1"] == a_) & (a["l2"] == b_))[0][0])
                rows.append(dict(process=name, snr_db=snr_db, noise_to_signal=1 / snr, l1=a_, l2=b_, l1_ms=1e3 * a_ / fs, l2_ms=1e3 * b_ / fs,
                                 total=a["total"][j], R=a["R"][j], U1=a["U1"][j], S=a["S"][j], S_frac=a["S_frac"][j], coinfo_norm=a["coinfo"][j] / a["total"][j]))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    warnings.filterwarnings("ignore"); os.makedirs(REF, exist_ok=True)
    D, pairs = load()
    res, fit = residualise(D, pairs); fit.to_csv(os.path.join(REF, "power_resid_fit.csv"), index=False)
    T = stage_tests(D, res); T.to_csv(os.path.join(REF, "power_resid_stage_tests.csv"), index=False)
    summarise(T).to_csv(os.path.join(REF, "power_resid_summary.csv"), index=False)
    S1, T1, F1 = matched(D, pairs, 0.05, 0.1); S2, T2, F2 = matched(D, pairs, 0.1, 0.2)
    pd.concat([S1, S2]).to_csv(os.path.join(REF, "power_matched_subject.csv"), index=False)
    pd.concat([T1, T2]).to_csv(os.path.join(REF, "power_matched_tests.csv"), index=False)
    pd.concat([F1, F2]).to_csv(os.path.join(REF, "power_matched_feasibility.csv"), index=False)
    snr_simulation().to_csv(os.path.join(REF, "power_snr_simulation.csv"), index=False)
