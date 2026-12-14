"""Step 2 (continued): Pedro S2 (all atoms rise with total information), S3 (normalised measures), topography,
screening sensitivity, control lags. Reads per-epoch files and the stage statistics.

Outputs (results/paper_v2/sleep/):
  s2_total_vs_complexity.csv     within-subject Spearman correlations (C3 kept epochs) of total information with LZc,
                                 AR entropy rate and 8-lag predictive information; pooled over stages and within stage
  s2_total_vs_complexity_summary.csv   the same summarised across subjects
  s2_atoms_vs_total.csv / _summary.csv within-subject Spearman of R, U1, U2, S with total; log-log slope of the
                                 stage means of each atom against the stage means of total
  s3_normalisation_agreement.csv direction and significance of every stage contrast for the normalised measures
  stage_stats_topography.csv     per channel: agreement of stage effects with C3
  stage_stats_screening_sensitivity.csv   C3 screened vs unscreened
"""
import os, sys, warnings, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleep_v2_common as C
import sleep_v2_03_summarise as P3

CH = "PSG_C3"
SYN_SIGN = {"S_frac": +1, "S_frac_rom": +1, "S_share": +1, "numit_S": +1, "coinfo_norm": -1, "R_share": -1, "numit_R": -1}


def load_c3(sub, ch=CH):
    c = C.CHANNELS.index(ch)
    d = P3.load_tpid(sub); m = np.load(os.path.join(C.OUT, "per_epoch", f"{sub}_metrics.npz"))
    keep = d["reason"][:, c] == 0
    out = {k: d[k][keep, c] for k in ("total", "R", "U1", "U2", "S", "S_frac", "coinfo_norm", "numit_R", "numit_S", "ml8_pred_info", "ml8_oinfo")}
    out.update({k: m[k][keep, c] for k in m["keys"]})
    out["stage"] = d["stage"][keep]; out["l1"], out["l2"] = d["l1"], d["l2"]
    return out


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return np.nan
    return stats.spearmanr(a[ok], b[ok])[0]


def within_stage(a, b, stage):
    r = [spearman(a[stage == k], b[stage == k]) for k in C.STAGES]
    r = np.array([v for v in r if np.isfinite(v)])
    return np.tanh(np.mean(np.arctanh(np.clip(r, -0.999, 0.999)))) if len(r) else np.nan


def s2():
    rows, rows2 = [], []
    for sub in C.SUBJECTS:
        d = load_c3(sub); st = d["stage"]
        for y in ("lzc", "entropy_rate"):
            rows.append(dict(subject=sub, x="ml8_pred_info", y=y, l1=0, l2=0, n_epochs=len(st),
                             rho_pooled=spearman(d["ml8_pred_info"], d[y]), rho_within_stage=within_stage(d["ml8_pred_info"], d[y], st)))
        for j, (l1, l2) in enumerate(zip(d["l1"], d["l2"])):
            if l2 > 128: continue
            for y in ("lzc", "entropy_rate", "ml8_pred_info"):
                rows.append(dict(subject=sub, x="total", y=y, l1=int(l1), l2=int(l2), n_epochs=len(st),
                                 rho_pooled=spearman(d["total"][:, j], d[y]), rho_within_stage=within_stage(d["total"][:, j], d[y], st)))
            # atoms against total
            sm = {k: np.array([np.nanmean(d[k][st == s, j]) if (st == s).sum() >= 5 else np.nan for s in C.STAGES]) for k in ("total", "R", "U1", "U2", "S")}
            for a in ("R", "U1", "U2", "S"):
                ok = np.isfinite(sm[a]) & (sm[a] > 0) & (sm["total"] > 0)
                slope = np.polyfit(np.log(sm["total"][ok]), np.log(sm[a][ok]), 1)[0] if ok.sum() >= 3 else np.nan
                rows2.append(dict(subject=sub, atom=a, l1=int(l1), l2=int(l2), n_epochs=len(st), n_stages=int(ok.sum()),
                                  rho_pooled=spearman(d[a][:, j], d["total"][:, j]), rho_within_stage=within_stage(d[a][:, j], d["total"][:, j], st),
                                  loglog_slope_across_stages=slope))
    A, B = pd.DataFrame(rows), pd.DataFrame(rows2)

    def summ(df, keys, cols):
        out = []
        for k, g in df.groupby(keys):
            r = dict(zip(keys, k)); r["n_subjects"] = int(g[cols[0]].notna().sum())
            for c in cols:
                v = g[c].dropna().values
                r[f"{c}_n"] = len(v)
                if len(v) == 0:
                    continue
                r[f"{c}_median"] = np.median(v); r[f"{c}_min"] = v.min(); r[f"{c}_max"] = v.max()
                r[f"{c}_n_pos"] = int((v > 0).sum())
                r[f"{c}_p_wilcoxon"] = stats.wilcoxon(v)[1] if len(v) >= 6 and np.any(v != 0) else np.nan
            out.append(r)
        return pd.DataFrame(out)
    return A, summ(A, ["x", "y", "l1", "l2"], ["rho_pooled", "rho_within_stage"]), B, summ(B, ["atom", "l1", "l2"], ["rho_pooled", "rho_within_stage", "loglog_slope_across_stages"])


def s3(pw, channel="C3", variant="screened"):
    p = pw[(pw.channel == channel) & (pw.variant == variant) & (pw.grid == "primary") & pw.measure.isin(SYN_SIGN)]
    rows = []
    for (c, l1, l2), g in p.groupby(["contrast", "l1", "l2"]):
        r = dict(contrast=c, l1=l1, l2=l2, l1_ms=1e3 * l1 / C.FS, l2_ms=1e3 * l2 / C.FS, n=int(g.n.max()))
        dirs = []
        for m, sgn in SYN_SIGN.items():
            x = g[g.measure == m].iloc[0]
            r[f"{m}_rb"] = x.rank_biserial; r[f"{m}_q"] = x.q
            d = int(np.sign(x.rank_biserial) * sgn) if x.q < 0.05 else 0     # +1: first stage more synergy-dominated
            r[f"{m}_syn_dir"] = d; dirs.append(d)
        nz = [d for d in dirs if d != 0]
        r["n_sig"] = len(nz); r["agree"] = "none_sig" if not nz else ("agree" if len(set(nz)) == 1 else "conflict")
        r["direction"] = 0 if not nz or len(set(nz)) > 1 else nz[0]
        rows.append(r)
    return pd.DataFrame(rows)


def s3_pairwise(s3df):
    """For every pair of normalised measures: among tests where both are significant (q < 0.05), how often do they
    give the same synergy-dominance direction?"""
    ms = list(SYN_SIGN); rows = []
    for i, a in enumerate(ms):
        for b in ms[i + 1:]:
            da, db = s3df[f"{a}_syn_dir"], s3df[f"{b}_syn_dir"]; both = (da != 0) & (db != 0)
            rows.append(dict(measure_a=a, measure_b=b, n_tests=len(s3df), n_sig_a=int((da != 0).sum()), n_sig_b=int((db != 0).sum()),
                             n_both_sig=int(both.sum()), n_same_direction=int((da[both] == db[both]).sum()),
                             frac_same_direction=float((da[both] == db[both]).mean()) if both.any() else np.nan,
                             r_effect_sizes=float(np.corrcoef(SYN_SIGN[a] * s3df[f"{a}_rb"], SYN_SIGN[b] * s3df[f"{b}_rb"])[0, 1])))
    return pd.DataFrame(rows)


def topography(pw, measures=("total", "R", "S", "U1", "S_frac", "coinfo_norm", "numit_S", "numit_R")):
    p = pw[(pw.variant == "screened") & (pw.grid == "primary")]
    ref = p[p.channel == "C3"].set_index(["measure", "contrast", "l1", "l2"])
    rows = []
    for ch, g in p.groupby("channel"):
        g = g.set_index(["measure", "contrast", "l1", "l2"])
        for m in measures:
            a, b = ref.loc[m], g.loc[m]
            j = a.join(b, lsuffix="_c3", rsuffix="_ch")
            sig_c3 = j.q_c3 < 0.05
            rows.append(dict(channel=ch, measure=m, n_tests=len(j), n_sig=int((j.q_ch < 0.05).sum()), n_sig_c3=int(sig_c3.sum()),
                             n_c3_sig_replicated=int((sig_c3 & (j.q_ch < 0.05) & (np.sign(j.rank_biserial_c3) == np.sign(j.rank_biserial_ch))).sum()),
                             n_c3_sig_opposite_sig=int((sig_c3 & (j.q_ch < 0.05) & (np.sign(j.rank_biserial_c3) != np.sign(j.rank_biserial_ch))).sum()),
                             frac_same_sign_among_c3_sig=float((np.sign(j.rank_biserial_c3) == np.sign(j.rank_biserial_ch))[sig_c3].mean()) if sig_c3.any() else np.nan,
                             r_effect_sizes=float(np.corrcoef(j.rank_biserial_c3, j.rank_biserial_ch)[0, 1]),
                             n_subjects_min=int(j.n_ch.min()), n_subjects_max=int(j.n_ch.max())))
    return pd.DataFrame(rows)


def screening_sensitivity(pw, om):
    rows = []
    for ch in sorted(pw.channel.unique()):
        a = pw[(pw.channel == ch) & (pw.variant == "screened") & (pw.grid == "primary")].set_index(["measure", "contrast", "l1", "l2"])
        b = pw[(pw.channel == ch) & (pw.variant == "unscreened") & (pw.grid == "primary")].set_index(["measure", "contrast", "l1", "l2"])
        j = a.join(b, lsuffix="_scr", rsuffix="_uns")
        for m, g in j.groupby(level="measure"):
            s = g.q_scr < 0.05
            rows.append(dict(channel=ch, measure=m, n_tests=len(g), n_sig_screened=int(s.sum()), n_sig_unscreened=int((g.q_uns < 0.05).sum()),
                             n_sig_both_same_sign=int((s & (g.q_uns < 0.05) & (np.sign(g.rank_biserial_scr) == np.sign(g.rank_biserial_uns))).sum()),
                             n_sig_both_opposite_sign=int((s & (g.q_uns < 0.05) & (np.sign(g.rank_biserial_scr) != np.sign(g.rank_biserial_uns))).sum()),
                             r_effect_sizes=float(np.corrcoef(g.rank_biserial_scr.fillna(0), g.rank_biserial_uns.fillna(0))[0, 1]),
                             n_subjects_scr=f"{int(g.n_scr.min())}-{int(g.n_scr.max())}", n_subjects_uns=f"{int(g.n_uns.min())}-{int(g.n_uns.max())}"))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    pw = pd.read_csv(os.path.join(C.OUT, "stage_stats_pairwise.csv")); om = pd.read_csv(os.path.join(C.OUT, "stage_stats_omnibus.csv"))
    A, As, B, Bs = s2()
    A.to_csv(os.path.join(C.OUT, "s2_total_vs_complexity.csv"), index=False); As.to_csv(os.path.join(C.OUT, "s2_total_vs_complexity_summary.csv"), index=False)
    B.to_csv(os.path.join(C.OUT, "s2_atoms_vs_total.csv"), index=False); Bs.to_csv(os.path.join(C.OUT, "s2_atoms_vs_total_summary.csv"), index=False)
    s3df = s3(pw); s3df.to_csv(os.path.join(C.OUT, "s3_normalisation_agreement.csv"), index=False)
    s3_pairwise(s3df).to_csv(os.path.join(C.OUT, "s3_normalisation_pairwise_agreement.csv"), index=False)
    topography(pw).to_csv(os.path.join(C.OUT, "stage_stats_topography.csv"), index=False)
    screening_sensitivity(pw, om).to_csv(os.path.join(C.OUT, "stage_stats_screening_sensitivity.csv"), index=False)
