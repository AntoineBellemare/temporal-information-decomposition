"""Refinement B: what does the structure over lags tell us?  (kept epochs; cached copula ACF, lags 0..512)

B1  Dense lag-pair maps: every pair of lags 1..128 samples (8,128 pairs), closed-form Gaussian-copula MMI atoms,
    subject x stage means of total, R, S, S/(S+R), co-information/total; the no-dependence floor (per subject x
    stage, from sleep_v2_02_compute.py) masks cells whose median-over-subjects signal-to-floor ratio is below 5.
    Landmarks: lag of the first zero crossing of the copula ACF per epoch; far lag of the S/(S+R) band; lag of the
    minimum of single-lag information; local maxima of the mean ACF (oscillatory side lobes).
B2  Information partial autocorrelation: Delta_k = I(X_t; X_(t-k) | X_(t-1), ..., X_(t-k+1)) = -1/2 log2(1 - phi_kk^2),
    phi_kk from the Durbin-Levinson recursion on each epoch's copula ACF, k = 1..128. Its cumulative sum is the
    Gaussian predictive information of k contiguous lags. Floor: phi_kk of a process with no dependence beyond lag
    k - 1 has variance 1/N, so E[Delta_k] = 1/(2 N ln 2) bits (checked on white noise). Memory depth = number of
    lags needed to reach 90, 95, 99 % of the floor-corrected predictive information at k = 128.
Outputs (results/paper_v2/sleep/refinement/): lag_dense_maps_<ch>.npz, lag_landmarks_subject_stage.csv,
  lag_landmark_stats.csv, lag_acf_mean_subject_stage.csv, pacf_profiles_subject_stage.csv, pacf_memory_depth.csv,
  pacf_band_information.csv, pacf_stage_stats.csv, pacf_reference_profiles.csv, pacf_tpid_relation.csv
"""
import os, sys, itertools, warnings, numpy as np, pandas as pd
from scipy import stats, signal as sps
from statsmodels.stats.multitest import multipletests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleep_v2_common as C
import tpid

REF = os.path.join(C.OUT, "refinement")
K = 128
LAGS = list(range(1, K + 1))
CONTRASTS = list(itertools.combinations(C.STAGE_ORDER, 2))
BANDS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 128)]
FLOOR_K = 1.0 / (2.0 * C.W * np.log(2.0))            # bits per lag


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


def load(sub, ch):
    c = C.CHANNELS.index("PSG_" + ch)
    A = np.load(os.path.join(C.OUT, "cache", f"{sub}_passA.npz")); T = np.load(os.path.join(C.OUT, "per_epoch", f"{sub}_tpid.npz"))
    keep = T["reason"][:, c] == 0
    fl = {a: T[f"floor_{a}_scr"][keep, c].astype(float) for a in ("total", "R", "S")}
    return A["rho"][keep, c].astype(float), T["stage"][keep], fl, dict(S12=T["S"][keep, c, 0].astype(float), I1=T["I1"][keep, c, 0].astype(float),
                                                                         I2=T["I2"][keep, c, 0].astype(float), ml8=T["ml8_pred_info"][keep, c].astype(float))


# ------------------------------------------------------------------ B1 dense maps and landmarks
def dense_atoms(rho, chunk=250):
    """Mean over epochs of the dense-map measures (8,128 pairs); processed in chunks to bound memory."""
    acc = None; n = 0; cnt = None
    for i in range(0, len(rho), chunk):
        r = tpid.tpid_from_acf(rho[i:i + chunk, :K + 1], LAGS)
        with np.errstate(invalid="ignore", divide="ignore"):
            d = dict(total=r["total"], R=r["R"], S=r["S"], S_frac=r["S_frac"], coinfo_norm=np.where(r["total"] > 0, r["coinfo"] / r["total"], np.nan))
        if acc is None:
            acc = {k: np.nansum(v, 0) for k, v in d.items()}; cnt = {k: np.isfinite(v).sum(0) for k, v in d.items()}
        else:
            for k, v in d.items():
                acc[k] += np.nansum(v, 0); cnt[k] += np.isfinite(v).sum(0)
    return {k: acc[k] / np.maximum(cnt[k], 1) for k in acc}, r["l1"], r["l2"]


def first_zero_crossing(rho):
    neg = rho[:, 1:] <= 0
    k = np.where(neg.any(1), neg.argmax(1) + 1, np.nan)
    return k


def acf_peak(rho_mean, lo=10, hi=64, prominence=0.01):
    """First local maximum of the mean ACF between lo and hi samples (an oscillatory side lobe): lag and prominence."""
    pk, pr = sps.find_peaks(rho_mean[:hi + 8], prominence=prominence)
    ok = (pk >= lo) & (pk <= hi)
    return (int(pk[ok][0]), float(pr["prominences"][ok][0])) if ok.any() else (np.nan, 0.0)


def run_channel(ch):
    maps = {k: np.full((len(C.SUBJECTS), 5, K * (K - 1) // 2), np.nan, np.float32) for k in ("total", "R", "S", "S_frac", "coinfo_norm")}
    floors = {a: np.full((len(C.SUBJECTS), 5), np.nan) for a in ("total", "R", "S")}; nep = np.zeros((len(C.SUBJECTS), 5), int)
    land, acfm, prof, rel = [], [], [], []
    for si, sub in enumerate(C.SUBJECTS):
        rho, st, fl, ex = load(sub, ch)
        zc = first_zero_crossing(rho)
        pac = pacf_batch(rho, K); delta = -0.5 * np.log2(1.0 - pac ** 2)
        info1 = -0.5 * np.log2(np.clip(1 - rho[:, 1:K + 1] ** 2, 1e-12, 1))
        for ki, (code, nm) in enumerate(C.STAGES.items()):
            m = st == code
            if m.sum() < 5:
                continue
            nep[si, ki] = m.sum()
            d, l1, l2 = dense_atoms(rho[m])
            for k in maps: maps[k][si, ki] = d[k]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for a in floors: floors[a][si, ki] = np.nanmean(fl[a][m])
            rm = rho[m].mean(0); i1 = info1[m].mean(0)
            # far-lag profile of S/(S+R): mean over near lags 4..16 samples (16-62 ms), far lags 24..128
            sf = d["S_frac"]; prof_far = np.array([sf[(l2 == b) & (l1 >= 4) & (l1 <= 16)].mean() for b in range(24, K + 1)])
            pk_lag, pk_prom = acf_peak(rm)
            land.append(dict(channel=ch, subject=sub, stage=nm, n_epochs=int(m.sum()), zc_median=np.nanmedian(zc[m]), zc_mean=np.nanmean(zc[m]),
                             zc_frac_within_128=float(np.mean(zc[m] <= K)), zc_frac_none_512=float(np.mean(np.isnan(zc[m]))),
                             zc_of_mean_acf=float(np.argmax(rm[1:] <= 0) + 1) if (rm[1:] <= 0).any() else np.nan,
                             sfrac_band_far_lag=float(24 + np.argmax(prof_far)), sfrac_band_value=float(prof_far.max()),
                             info_min_lag=float(8 + np.argmin(i1[7:])), info_min_value=float(i1[7:].min()),
                             acf_peak_lag=pk_lag, acf_peak_prominence=pk_prom))
            acfm += [dict(channel=ch, subject=sub, stage=nm, lag=k, rho_mean=rm[k], info1_mean=(i1[k - 1] if 1 <= k <= K else np.nan)) for k in range(0, 257)]
            dm = delta[m].mean(0)
            prof += [dict(channel=ch, subject=sub, stage=nm, n_epochs=int(m.sum()), k=k + 1, delta_mean=dm[k], delta_median=np.median(delta[m][:, k]),
                          phi_mean=pac[m][:, k].mean()) for k in range(K)]
            # relation to the two-lag atoms and to the octave-grid predictive information
            i1ge = ex["I1"][m] >= ex["I2"][m]
            rel.append(dict(channel=ch, subject=sub, stage=nm, n_epochs=int(m.sum()), frac_I1_ge_I2=float(i1ge.mean()),
                            max_abs_S12_minus_delta2=float(np.max(np.abs(ex["S12"][m][i1ge] - delta[m][i1ge, 1]))) if i1ge.any() else np.nan,
                            pi128_mean=float(delta[m].sum(1).mean()), pi8_contiguous_mean=float(delta[m][:, :8].sum(1).mean()),
                            pi_octave8_mean=float(np.nanmean(ex["ml8"][m])), octave_over_pi128=float(np.nanmean(ex["ml8"][m]) / delta[m].sum(1).mean())))
    np.savez_compressed(os.path.join(REF, f"lag_dense_maps_{ch}.npz"), l1=l1, l2=l2, subjects=np.array(C.SUBJECTS), stages=np.array(C.STAGE_ORDER),
                        n_epochs=nep, **{f"floor_{a}": v for a, v in floors.items()}, **maps)
    return pd.DataFrame(land), pd.DataFrame(acfm), pd.DataFrame(prof), pd.DataFrame(rel)


def masked_group_maps(ch, min_ratio=5.0):
    """Median over subjects of the subject x stage means, and the interpretability mask per stage."""
    d = np.load(os.path.join(REF, f"lag_dense_maps_{ch}.npz")); out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ok = {a: np.nanmedian(d[a] / d[f"floor_{a}"][:, :, None], 0) >= min_ratio for a in ("total", "R", "S")}
        for k in ("total", "R", "S", "S_frac", "coinfo_norm"):
            out[k] = np.nanmedian(d[k], 0)
    out["mask_total"], out["mask_R"], out["mask_S"] = ok["total"], ok["R"], ok["S"]; out["mask_balance"] = ok["R"] & ok["S"]
    out["l1"], out["l2"] = d["l1"], d["l2"]
    return out


# ------------------------------------------------------------------ B2 information partial autocorrelation
def pacf_batch(rho, K):
    """Durbin-Levinson partial autocorrelations phi_kk, k = 1..K, for every row of rho (lag 0 first)."""
    n = rho.shape[0]; phi = np.zeros((n, K + 1)); pac = np.zeros((n, K)); v = np.ones(n)
    for k in range(1, K + 1):
        a = rho[:, k].copy() if k == 1 else (rho[:, k] - np.einsum("ij,ij->i", phi[:, 1:k], rho[:, k - 1:0:-1])) / v
        a = np.clip(a, -0.999999, 0.999999)
        new = phi.copy(); new[:, k] = a
        if k > 1:
            new[:, 1:k] = phi[:, 1:k] - a[:, None] * phi[:, k - 1:0:-1]
        v = v * (1 - a ** 2); pac[:, k - 1] = a; phi = new
    return pac


def memory_tables(prof):
    rows, bands = [], []
    for (ch, sub, st), g in prof.groupby(["channel", "subject", "stage"]):
        g = g.sort_values("k"); d = g.delta_mean.values - FLOOR_K; cum = np.cumsum(d); tot = cum[-1]
        r = dict(channel=ch, subject=sub, stage=st, n_epochs=int(g.n_epochs.iloc[0]), pi128_raw=float(g.delta_mean.sum()), pi128_floor_corrected=float(tot),
                 delta_1=float(g.delta_mean.values[0]), tail_mean_delta_k97_128=float(g.delta_mean.values[96:].mean()))
        for q in (0.90, 0.95, 0.99):
            r[f"k{int(100 * q)}"] = int(np.argmax(cum >= q * tot) + 1); r[f"k{int(100 * q)}_ms"] = 1e3 * r[f"k{int(100 * q)}"] / C.FS
        rows.append(r)
        for lo, hi in BANDS:
            b = d[lo - 1:hi].sum()
            bands.append(dict(channel=ch, subject=sub, stage=st, k_lo=lo, k_hi=hi, lag_lo_ms=1e3 * lo / C.FS, lag_hi_ms=1e3 * hi / C.FS, info_bits=float(b), share=float(b / tot)))
    return pd.DataFrame(rows), pd.DataFrame(bands)


def stage_stats(df, value_cols, keys):
    rows = []
    for kk, g in df.groupby(keys):
        kk = kk if isinstance(kk, tuple) else (kk,)
        for v in value_cols:
            w = g.pivot(index="subject", columns="stage", values=v).reindex(columns=C.STAGE_ORDER); comp = w.dropna()
            chi2, p = stats.friedmanchisquare(*[comp[s].values for s in C.STAGE_ORDER]) if len(comp) >= 6 else (np.nan, np.nan)
            rows.append(dict(zip(keys, kk), variable=v, test="friedman", contrast="all", n=len(comp), stat=chi2, p=p,
                             **{f"median_{s}": w[s].median() for s in C.STAGE_ORDER}))
            for a, b in CONTRASTS:
                d = (w[a] - w[b]).dropna().values
                rows.append(dict(zip(keys, kk), variable=v, test="wilcoxon", contrast=f"{a}-{b}", n=len(d), p=wil(d), median_diff=np.median(d) if len(d) else np.nan,
                                 n_pos=int((d > 0).sum()), rank_biserial=rank_biserial(d)))
    T = pd.DataFrame(rows); T["q"] = np.nan
    for _, idx in T.groupby([keys[0], "test"]).groups.items():
        T.loc[idx, "q"] = bh(T.loc[idx, "p"].values)
    return T


def reference_profiles(n_epochs=400, seed=1):
    """Delta_k of (i) white Gaussian noise without filtering (empirical floor) and (ii) white noise through the pipeline."""
    rng = np.random.default_rng(seed)
    wn = rng.standard_normal((n_epochs, C.W))
    x = C.preprocess(rng.standard_normal((n_epochs + 20) * C.W)); fw = x[10 * C.W:(n_epochs + 10) * C.W].reshape(n_epochs, C.W)
    out = []
    for name, E in (("white_noise_unfiltered", wn), ("white_noise_through_pipeline", fw)):
        rho = tpid.acf(tpid.copnorm(E), K); d = -0.5 * np.log2(1 - pacf_batch(rho, K) ** 2)
        out += [dict(process=name, n_epochs=n_epochs, k=k + 1, lag_ms=1e3 * (k + 1) / C.FS, delta_mean=d[:, k].mean(), delta_sd=d[:, k].std(),
                     analytic_floor=FLOOR_K) for k in range(K)]
    return pd.DataFrame(out)


if __name__ == "__main__":
    warnings.filterwarnings("ignore"); os.makedirs(REF, exist_ok=True)
    L, A, P, R = [], [], [], []
    for ch in ("C3", "F3", "O1"):
        l, a, p, r = run_channel(ch); L.append(l); A.append(a); P.append(p); R.append(r)
    L, A, P, R = (pd.concat(x, ignore_index=True) for x in (L, A, P, R))
    L.to_csv(os.path.join(REF, "lag_landmarks_subject_stage.csv"), index=False); A.to_csv(os.path.join(REF, "lag_acf_mean_subject_stage.csv"), index=False)
    P.to_csv(os.path.join(REF, "pacf_profiles_subject_stage.csv"), index=False); R.to_csv(os.path.join(REF, "pacf_tpid_relation.csv"), index=False)
    stage_stats(L, ["zc_median", "sfrac_band_far_lag", "info_min_lag", "acf_peak_prominence"], ["channel"]).to_csv(os.path.join(REF, "lag_landmark_stats.csv"), index=False)
    M, B = memory_tables(P)
    M.to_csv(os.path.join(REF, "pacf_memory_depth.csv"), index=False); B.to_csv(os.path.join(REF, "pacf_band_information.csv"), index=False)
    s1 = stage_stats(M, ["pi128_floor_corrected", "k90", "k95", "k99", "delta_1"], ["channel"]); s1["k_lo"] = 0; s1["k_hi"] = 0
    s2 = stage_stats(B, ["info_bits", "share"], ["channel", "k_lo", "k_hi"])
    pd.concat([s1, s2], ignore_index=True).to_csv(os.path.join(REF, "pacf_stage_stats.csv"), index=False)
    reference_profiles().to_csv(os.path.join(REF, "pacf_reference_profiles.csv"), index=False)
