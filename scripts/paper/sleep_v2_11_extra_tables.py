"""Secondary tables of the v2 sleep analysis that are derived from the main outputs.

  artefact_persistent_lines.csv        persistent narrow-line bands per subject x channel
  filter_whitenoise_share.csv          filter-created information as a share of the EEG atoms (C3, median over subjects)
  filter_band_sensitivity_ratios.csv   atoms under other pass-bands relative to 0.5-60 Hz (C3, median over subjects)
  filter_band_stage_contrast.csv       N3 - Wake contrast of S/(S+R) and total under each pass-band
  signal_to_floor_C3.csv, interpretable_lag_pairs_C3.csv   min over stages of the median-over-subjects signal-to-floor ratio;
                                       a lag pair is called interpretable for an atom when this ratio is >= 5
  stage_stats_significant_counts_C3.csv   FDR-significant stage contrasts, all primary pairs and interpretable pairs only
  control_lags_summary.csv             the same counts for the negative-control lags (1 s, 2 s)
  invariance_sim_family_ranges.csv, invariance_sim_gain_by_pair.csv   ranges of the simulation outcomes
  multilag_stage_stats.csv             stage effects of the 8-lag predictive information and O-information
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleep_v2_common as C
import sleep_v2_04_stage_stats as P4

OUT = C.OUT
rd = lambda f: pd.read_csv(os.path.join(OUT, f))
wr = lambda d, f, **k: d.to_csv(os.path.join(OUT, f), **k)


def artefact_lines():
    rows = []
    for s in C.SUBJECTS:
        b = np.load(os.path.join(OUT, "cache", f"{s}_passA2.npz")); f = b["freqs"]
        for c, ch in enumerate(C.CHANNELS):
            pers = b["persistent"][c]
            if pers.any():
                d = np.diff(np.r_[0, pers.astype(int), 0]); st_ = np.where(d == 1)[0]; en = np.where(d == -1)[0] - 1
                for i, j in zip(st_, en):
                    rows.append(dict(subject=s, channel=ch[4:], f_lo=float(f[i]), f_hi=float(f[j]), max_occurrence=float(b["occurrence"][c][i:j + 1].max()),
                                     n_epochs_pl_gt_1pct=int((b["pl_frac"][:, c] > 0.01).sum()), n_epochs=len(b["pl_frac"])))
    return pd.DataFrame(rows)


def filter_tables():
    BS = rd("filter_band_sensitivity.csv"); wn = rd("filter_whitenoise_tpid.csv")
    prim = BS[BS.band == "0.5-60 (primary)"].set_index(["subject", "stage", "l1", "l2"]); rows = []
    for band in ["0.5-45", "0.5-100", "1-60"]:
        b = BS[BS.band == band].set_index(["subject", "stage", "l1", "l2"])
        for q in ["total", "R", "S", "S_frac"]:
            g = (b[q] / prim[q]).rename("ratio").reset_index().groupby(["l1", "l2", "stage"]).ratio.median().reset_index()
            g["band"] = band; g["measure"] = q; rows.append(g)
    e = prim.reset_index().groupby(["l1", "l2", "stage"])[["total", "R", "S"]].median().reset_index()
    e = e.merge(wn[["l1", "l2", "wn_total_mean", "wn_R_mean", "wn_S_mean"]], on=["l1", "l2"])
    for q in ["total", "R", "S"]:
        e[f"wn_share_{q}"] = e[f"wn_{q}_mean"] / e[q]
    rows2 = []
    for band, g in BS[BS.l2 <= 128].groupby("band"):
        for (l1, l2), gp in g.groupby(["l1", "l2"]):
            for m in ["S_frac", "total"]:
                w = gp.pivot(index="subject", columns="stage", values=m)[["Wake", "N3"]].dropna(); d = (w.N3 - w.Wake).values
                p, W = P4.wilcoxon_p(d)
                rows2.append(dict(band=band, l1=l1, l2=l2, measure=m, n=len(d), median_diff_N3_minus_Wake=np.median(d), n_pos=int((d > 0).sum()),
                                  rank_biserial=P4.rank_biserial(d), p=p))
    return pd.concat(rows), e, pd.DataFrame(rows2)


def floor_tables(channel="C3"):
    S = rd("tpid_stage_summary.csv"); S = S[S.channel == channel]
    g = S.groupby(["l1", "l2", "stage"])[["sfr_total", "sfr_R", "sfr_S"]].median().reset_index().groupby(["l1", "l2"])[["sfr_total", "sfr_R", "sfr_S"]].min().reset_index()
    sf = g.copy(); sf["grid"] = np.where(sf.l2 <= 128, "primary", "control")
    for a in ["total", "R", "S"]:
        sf[f"interp_{a}"] = sf[f"sfr_{a}"] >= 5
    sf["interp_balance"] = sf.interp_R & sf.interp_S; sf["l1_ms"] = 1e3 * sf.l1 / C.FS; sf["l2_ms"] = 1e3 * sf.l2 / C.FS
    return g, sf


def significance_tables(sf, channel="C3"):
    PW = rd("stage_stats_pairwise.csv")
    p = PW[(PW.channel == channel) & (PW.variant == "screened") & (PW.grid == "primary")].merge(sf[["l1", "l2", "interp_total", "interp_R", "interp_S", "interp_balance"]], on=["l1", "l2"])
    which = {"total": "interp_total", "R": "interp_R", "U1": "interp_total", "U2": "interp_R", "S": "interp_S", "S_frac": "interp_balance", "S_frac_rom": "interp_balance",
             "coinfo": "interp_balance", "coinfo_norm": "interp_balance", "R_share": "interp_R", "U_share": "interp_total", "S_share": "interp_S", "numit_R": "interp_R", "numit_S": "interp_S"}
    rows = []
    for m in P4.MEASURES:
        g = p[p.measure == m]; gi = g[g[which[m]]]
        rows.append(dict(measure=m, n_tests=len(g), n_sig=int((g.q < 0.05).sum()), n_pairs_interpretable=int(gi[["l1", "l2"]].drop_duplicates().shape[0]),
                         n_tests_interpretable=len(gi), n_sig_interpretable=int((gi.q < 0.05).sum()),
                         n_sig_WakeN3_interp=int((gi[gi.contrast == "Wake-N3"].q < 0.05).sum()), n_WakeN3_interp=int((gi.contrast == "Wake-N3").sum())))
    ctl = PW[(PW.channel == channel) & (PW.variant == "screened") & (PW.grid == "control")]; rows2 = []
    for (l1, l2), g in ctl.groupby(["l1", "l2"]):
        s = sf[(sf.l1 == l1) & (sf.l2 == l2)].iloc[0]
        r = dict(l1=l1, l2=l2, l1_ms=1e3 * l1 / C.FS, l2_ms=1e3 * l2 / C.FS, sfr_total_min=s.sfr_total, sfr_R_min=s.sfr_R, sfr_S_min=s.sfr_S)
        for m in ["total", "R", "S", "S_frac", "coinfo_norm"]:
            r[f"{m}_n_sig_of_10"] = int((g[g.measure == m].q < 0.05).sum())
        rows2.append(r)
    return pd.DataFrame(rows), pd.DataFrame(rows2)


def invariance_tables():
    I = rd("invariance_sim_summary.csv")
    g = I.groupby("family").agg(n_base=("n_base_epochs", "first"), tot_med_abs_max=("rel_total_median_abs", "max"), tot_max_abs=("rel_total_max_abs", "max"),
                                tot_p05_min=("rel_total_p05", "min"), tot_p95_max=("rel_total_p95", "max"), R_med_abs_max=("rel_R_median_abs", "max"),
                                S_med_abs_max=("rel_S_median_abs", "max"), S_p05_min=("rel_S_p05", "min"), S_p95_max=("rel_S_p95", "max"),
                                dSf_p05_min=("d_S_frac_p05", "min"), dSf_p95_max=("d_S_frac_p95", "max"), dSf_max_abs=("d_S_frac_max_abs", "max"))
    x = I[I.family.str.startswith("iii")].groupby(["l1", "l2"]).agg(tot_med_abs_min=("rel_total_median_abs", "min"), tot_med_abs_max=("rel_total_median_abs", "max"),
            tot_p95_max=("rel_total_p95", "max"), tot_p05_min=("rel_total_p05", "min"), S_med_abs_min=("rel_S_median_abs", "min"),
            S_med_abs_max=("rel_S_median_abs", "max"), dSf_med_abs_max=("d_S_frac_median_abs", "max"))
    return g, x


def multilag_stats():
    """Stage effects of the 8-lag predictive information and O-information (per channel, uncorrected)."""
    from scipy import stats as sst
    ML = rd("multilag_stage_summary.csv"); rows = []
    for ch, g in ML.groupby("channel"):
        for m in ["pred_info_mean", "oinfo_mean", "oinfo_norm_mean"]:
            w = g.pivot(index="subject", columns="stage", values=m)[C.STAGE_ORDER]; comp = w.dropna()
            chi2, pv = sst.friedmanchisquare(*[comp[s].values for s in C.STAGE_ORDER])
            d = (w.N3 - w.Wake).dropna().values; pw_, W_ = P4.wilcoxon_p(d)
            rows.append(dict(channel=ch, measure=m.replace("_mean", ""), n_friedman=len(comp), chi2=chi2, p_friedman=pv, kendall_W=chi2 / (len(comp) * 4),
                             **{f"median_{s}": w[s].median() for s in C.STAGE_ORDER}, n_N3_Wake=len(d), median_diff_N3_minus_Wake=np.median(d),
                             n_pos=int((d > 0).sum()), rank_biserial=P4.rank_biserial(d), p_wilcoxon=pw_))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    wr(artefact_lines(), "artefact_persistent_lines.csv", index=False)
    r, e, bc = filter_tables()
    wr(r, "filter_band_sensitivity_ratios.csv", index=False); wr(e, "filter_whitenoise_share.csv", index=False); wr(bc, "filter_band_stage_contrast.csv", index=False)
    g, sf = floor_tables(); wr(g, "signal_to_floor_C3.csv", index=False); wr(sf, "interpretable_lag_pairs_C3.csv", index=False)
    a, b = significance_tables(sf); wr(a, "stage_stats_significant_counts_C3.csv", index=False); wr(b, "control_lags_summary.csv", index=False)
    g, x = invariance_tables(); wr(g, "invariance_sim_family_ranges.csv"); wr(x, "invariance_sim_gain_by_pair.csv")
    wr(multilag_stats(), "multilag_stage_stats.csv", index=False)
