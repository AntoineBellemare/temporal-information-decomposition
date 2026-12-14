"""Recompute every number added to paper/main.tex in the refinement round (Sections 5.4, 5.5, 5.7, Methods) from the
result tables and compare with the text.

Each check is (text snippet that must occur in main.tex, value stated in the text, value recomputed here, source table).
Output: number_check_refinement.csv in paper/ (or in the folder named by TPID_OUT). Exit code 1 if any check fails.
The first 151 rows of paper/number_check.csv (first draft) were checked interactively against the summaries and tables
of the toy and sleep tracks; no script exists for them.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleep_v2_common as C
from sleep_v2_17_refinement_figures import dense_maps, RD, STG, MEAS

OUTD = os.environ.get("TPID_OUT") or os.path.join(C.REPO, "paper")
R_ = lambda f: pd.read_csv(os.path.join(RD, f))
ms = lambda k: 1000.0 * float(k) / C.FS
r = lambda v, n: round(float(v), n)


def main():
    tex = open(os.environ.get("TPID_TEX") or os.path.join(C.REPO, "paper", "main.tex"), encoding="utf-8").read()
    dense, mask, l1, _ = dense_maps("C3")
    md = R_("pacf_memory_depth.csv"); g = md[md.channel == "C3"].groupby("stage")
    pb = R_("pacf_band_information.csv"); bd = pb[pb.channel == "C3"]
    share = lambda lo, hi, st: float(bd[(bd.k_lo == lo) & (bd.k_hi == hi) & (bd.stage == st)].share.median())
    beyond31 = lambda st: sum(share(a, b, st) for a, b in ((9, 16), (17, 32), (33, 64), (65, 128)))
    tr = R_("pacf_tpid_relation.csv"); tr = tr[tr.channel == "C3"]; octv = lambda st: 100 * tr[tr.stage == st].octave_over_pi128.median()
    ll = R_("lag_landmarks_subject_stage.csv"); ll = ll[ll.channel == "C3"]; zc = lambda st: round(ms(ll[ll.stage == st].zc_median.median()), 0)
    lst = R_("lag_landmark_stats.csv"); lz = lst[(lst.channel == "C3") & (lst.variable == "zc_median") & (lst.test == "friedman")]
    N3m, Wm = dense("S_frac", "N3"), dense("S_frac", "Wake")
    eb = R_("ksgA_excess_by_stage.csv"); eb = eb[eb["sample"] == "extended"]; tot = eb[eb.measure == "total"]; Rr = eb[eb.measure == "R"]
    rng = lambda st: (r(tot[tot.stage == st].excess_median.min(), 3), r(tot[tot.stage == st].excess_median.max(), 3))
    ext = R_("ksg_extended_per_epoch.csv"); n_new = ext.drop_duplicates(["subject", "stage", "epoch"]).shape[0]
    stt = R_("ksgA_excess_stage_tests.csv"); stt = stt[(stt["sample"] == "extended") & (stt.l1 > 1) & (stt.measure == "total") & (stt.part == "excess")]
    frx, wlx = stt[stt.test == "friedman"], stt[stt.test == "wilcoxon"]
    cd = R_("ksgA_contrast_decomposition.csv"); cx = cd[cd["sample"] == "extended"]; sig = {m: cx[(cx.measure == m) & (cx.q_ksg < 0.05)] for m in ("total", "R", "S")}
    ratio = sig["total"].d_excess_median.abs() / sig["total"].d_ksg_median.abs()
    es = R_("ksgA_envelope_share.csv"); et = es[es.measure == "total"]; allst = et[et.stage == "all_stages"].set_index("kind")
    env = lambda st, k: 100 * float(et[(et.stage == st) & (et.kind == k)].share.iloc[0]); others = [s for s in STG if s != "N3"]
    fit = R_("power_resid_fit.csv"); fr2 = fit.groupby(["covariates", "model", "measure"]).r2_within_subject.median()
    S = R_("power_resid_summary.csv"); Sa = S[S.scope == "all_contrasts"].set_index(["variant", "measure"])
    M = R_("power_matched_tests.csv"); m23 = M[(M.bins == "0.05/0.1") & (M.contrast == "N2-N3")]
    mr = lambda m: 100 * float(np.median(m23[m23.measure == m].median_diff_matched / m23[m23.measure == m].median_diff_unmatched_same_subjects))
    nsig = lambda m: int((m23[m23.measure == m].q_matched < 0.05).sum())
    fz = R_("power_matched_feasibility.csv"); fz = fz[fz.bins == "0.05/0.1"].set_index("contrast")
    sn = R_("power_snr_simulation.csv"); ar = sn[(sn.process == sn.process.unique()[0]) & (sn.l1 == 4) & (sn.l2 == 16)].set_index("snr_db")
    kept = lambda v, m: int(Sa.loc[(v, m), "n_raw_sig_still_sig_same_sign"]); raw = lambda m: int(Sa.loc[("abs_hgb", m), "n_sig_raw"])
    T = "pacf_memory_depth.csv"; D = "lag_dense_maps_C3.npz"; E = "ksgA_excess_by_stage.csv"; V = "ksgA_envelope_share.csv"; P = "power_resid_summary.csv"
    F = "power_resid_fit.csv"; X = "power_matched_tests.csv"; K = "ksgA_contrast_decomposition.csv"; Z = "lag_landmarks_subject_stage.csv"; W = "power_snr_simulation.csv"
    checks = [
        ("8{,}128 pairs", 8128, len(l1), D),
        ("2.90 bits in wakefulness", 2.90, r(g.pi128_floor_corrected.median()["Wake"], 2), T), ("4.79 bits in N3", 4.79, r(g.pi128_floor_corrected.median()["N3"], 2), T),
        ("within 16 ms in wakefulness", 16, r(g.k90_ms.median()["Wake"], 0), T), ("8 ms in N3", 8, r(g.k90_ms.median()["N3"], 0), T),
        ("99\\,\\% within 125 ms", 125, r(g.k99_ms.median()["Wake"], 0), T), ("86 ms in N1", 86, r(g.k99_ms.median()["N1"], 0), T), ("39 ms in N2", 39, r(g.k99_ms.median()["N2"], 0), T),
        ("20 ms in N3", 20, r(g.k99_ms.median()["N3"], 0), T), ("31 ms in REM sleep (Friedman", 31, r(g.k99_ms.median()["REM"], 0), T),
        ("carried 53\\,\\%", 53, r(100 * share(1, 1, "Wake"), 0), "pacf_band_information.csv"), ("78\\,\\% in N3", 78, r(100 * share(1, 1, "N3"), 0), "pacf_band_information.csv"),
        ("about 2\\,\\% and 0.6\\,\\%", 2, r(100 * beyond31("Wake"), 0), "pacf_band_information.csv"), ("about 2\\,\\% and 0.6\\,\\%", 0.6, r(100 * beyond31("N3"), 1), "pacf_band_information.csv"),
        ("carried 82\\,\\% of the information", 82, r(octv("Wake"), 0), "pacf_tpid_relation.csv"), ("98\\,\\% in N3. The synergy", 98, r(octv("N3"), 0), "pacf_tpid_relation.csv"),
        ("from 0.21 at a far lag of 125 ms", 0.21, r(N3m[15, 31], 2), D), ("to 0.88 at 250 ms", 0.88, r(N3m[15, 63], 2), D), ("fell back to 0.20 at 500 ms", 0.20, r(N3m[15, 127], 2), D),
        ("between 0.26 and 0.55", 0.26, r(np.nanmin(Wm[15, 31:128]), 2), D), ("between 0.26 and 0.55", 0.55, r(np.nanmax(Wm[15, 31:128]), 2), D),
        ("145 ms in REM sleep", 145, zc("REM"), Z), ("166 ms in N1", 166, zc("N1"), Z), ("178 ms in wakefulness", 178, zc("Wake"), Z), ("191 ms in N2", 191, zc("N2"), Z), ("254 ms in N3", 254, zc("N3"), Z),
        ("Friedman $p = 0.006$", 0.006, r(lz.p.iloc[0], 3), "lag_landmark_stats.csv"),
        ("at 91\\,\\% of all lag pairs", 91, r(100 * mask("Wake").sum() / 8128, 0), D), ("at 55\\,\\% in N3", 55, r(100 * mask("N3").sum() / 8128, 0), D), ("57\\,\\% in REM sleep", 57, r(100 * mask("REM").sum() / 8128, 0), D),
        ("extended to 2{,}354 epochs", 2354, int(tot.groupby("stage").n_epochs.first().sum()), E), ("(1{,}455 epochs; phase", 1455, n_new, "ksg_extended_per_epoch.csv"),
        ("0.034 to 0.046 bits in REM", 0.034, rng("REM")[0], E), ("0.034 to 0.046 bits in REM", 0.046, rng("REM")[1], E), ("0.036 to 0.051 in N1", 0.036, rng("N1")[0], E), ("0.036 to 0.051 in N1", 0.051, rng("N1")[1], E),
        ("0.058 to 0.088 in wakefulness", 0.058, rng("Wake")[0], E), ("0.058 to 0.088 in wakefulness", 0.088, rng("Wake")[1], E), ("0.067 to 0.086 in N3", 0.067, rng("N3")[0], E), ("0.067 to 0.086 in N3", 0.086, rng("N3")[1], E),
        ("0.077 to 0.086 in N2", 0.077, rng("N2")[0], E), ("0.077 to 0.086 in N2", 0.086, rng("N2")[1], E),
        ("significant at 5 of 5 lag pairs", 5, int((frx.q < 0.05).sum()), "ksgA_excess_stage_tests.csv"), ("20 of 50 pairwise contrasts", 20, int((wlx.q < 0.05).sum()), "ksgA_excess_stage_tests.csv"), ("20 of 50 pairwise contrasts", 50, len(wlx), "ksgA_excess_stage_tests.csv"),
        ("among the 42 significant", 42, len(sig["total"]), K), ("median of 3.5\\,\\%", 3.5, r(100 * ratio.median(), 1), K), ("interquartile range 1.2 to 8.3", 1.2, r(100 * ratio.quantile(.25), 1), K), ("interquartile range 1.2 to 8.3", 8.3, r(100 * ratio.quantile(.75), 1), K),
        ("carried a median of 98\\,\\%", 98, r(100 * sig["total"].share_acf.median(), 0), K), ("(89\\,\\% for redundancy", 89, r(100 * sig["R"].share_acf.median(), 0), K), ("95\\,\\% for synergy)", 95, r(100 * sig["S"].share_acf.median(), 0), K),
        ("2 to 12\\,\\% of the Gaussian-copula total", 2, r(100 * tot[tot.l1 == 2].excess_over_gc.min(), 0), E), ("2 to 12\\,\\% of the Gaussian-copula total", 12, r(100 * tot[tot.l1 == 2].excess_over_gc.max(), 0), E),
        ("38 to 129\\,\\% at $(125,500)$", 38, r(100 * tot[tot.l1 == 32].excess_over_gc.min(), 0), E), ("38 to 129\\,\\% at $(125,500)$", 129, r(100 * tot[tot.l1 == 32].excess_over_gc.max(), 0), E),
        ("25\\,\\% (N3) to 73\\,\\% (wakefulness)", 25, r(100 * Rr[(Rr.l1 == 16) & (Rr.stage == "N3")].excess_over_ksg.iloc[0], 0), E), ("25\\,\\% (N3) to 73\\,\\% (wakefulness)", 73, r(100 * Rr[(Rr.l1 == 16) & (Rr.stage == "Wake")].excess_over_ksg.iloc[0], 0), E),
        ("reproduced 39\\,\\% of its excess", 39, r(100 * allst.loc["env_2s", "share"], 0), V), ("(368 epochs, all stages", 368, int(allst.loc["env_2s", "n_epochs"]), V),
        ("18 to 33\\,\\% in the stages other than N3", 18, r(min(env(s, "env_2s") for s in others), 0), V), ("18 to 33\\,\\% in the stages other than N3", 33, r(max(env(s, "env_2s") for s in others), 0), V), ("71\\,\\% in N3)", 71, r(env("N3", "env_2s"), 0), V),
        ("44 to 73\\,\\% at 0.5 s", 44, r(min(env(s, "env_0.5s") for s in others), 0), V), ("44 to 73\\,\\% at 0.5 s", 73, r(max(env(s, "env_0.5s") for s in others), 0), V),
        ("55 to 107\\,\\% at 0.25 s", 55, r(min(env(s, "env_0.25s") for s in others), 0), V), ("55 to 107\\,\\% at 0.25 s", 107, r(max(env(s, "env_0.25s") for s in others), 0), V),
        ("(134 and 178\\,\\%)", 134, r(env("N3", "env_0.5s"), 0), V), ("(134 and 178\\,\\%)", 178, r(env("N3", "env_0.25s"), 0), V),
        ("$R^2$ of 0.40 and 0.44", 0.40, r(fr2[("abs", "hgb", "total")], 2), F), ("$R^2$ of 0.40 and 0.44", 0.44, r(fr2[("abs", "hgb", "R")], 2), F), ("synergy of 0.06", 0.06, r(fr2[("abs", "hgb", "S")], 2), F),
        ("115 of 137", 115, kept("abs_hgb", "total"), P), ("115 of 137", 137, raw("total"), P), ("88 of 122", 88, kept("abs_hgb", "R"), P), ("88 of 122", 122, raw("R"), P), ("48 of 96", 48, kept("abs_hgb", "S"), P), ("48 of 96", 96, raw("S"), P),
        ("39 of 63", 39, kept("abs_hgb", "S_frac"), P), ("39 of 63", 63, raw("S_frac"), P), ("51 of 98", 51, kept("abs_hgb", "coinfo_norm"), P), ("51 of 98", 98, raw("coinfo_norm"), P),
        ("none of the 750 tests", 0, int(sum(Sa.loc[(v, m), "n_sig_adj"] for v in ("power_hgb", "power_linear") for m in MEAS)), P), ("none of the 750 tests", 750, int(sum(Sa.loc[("power_hgb", m), "n_tests"] for m in MEAS)), P),
        ("$R^2$ of 0.97, redundancy 0.93", 0.97, r(fr2[("power", "hgb", "total")], 2), F), ("$R^2$ of 0.97, redundancy 0.93", 0.93, r(fr2[("power", "hgb", "R")], 2), F),
        ("synergy 0.78, the synergy fraction 0.68", 0.78, r(fr2[("power", "hgb", "S")], 2), F), ("synergy 0.78, the synergy fraction 0.68", 0.68, r(fr2[("power", "hgb", "S_frac")], 2), F), ("co-information ratio 0.85", 0.85, r(fr2[("power", "hgb", "coinfo_norm")], 2), F),
        ("(9 participants, 280 matched epochs)", 280, int(fz.loc["N2-N3", "matched_epochs_total"]), "power_matched_feasibility.csv"), ("(9 participants, 280 matched epochs)", 9, int(fz.loc["N2-N3", "n_subjects_matched_ge_min"]), "power_matched_feasibility.csv"),
        ("median of 17\\,\\% of their unmatched size", 17, r(mr("total"), 0), X), ("12\\,\\% for redundancy, remained", 12, r(mr("R"), 0), X),
        ("at 13 and 10 of 15 lag pairs", 13, nsig("total"), X), ("at 13 and 10 of 15 lag pairs", 10, nsig("R"), X), ("at 3 of 15 for the synergy fraction", 3, nsig("S_frac"), X), ("at none for the co-information ratio", 0, nsig("coinfo_norm"), X),
        ("(no participant had ten matched epochs)", 0, int(fz.loc["Wake-N3", "n_subjects_matched_ge_min"] + fz.loc["N3-REM", "n_subjects_matched_ge_min"]), "power_matched_feasibility.csv"),
        ("rose from 0.09 at a signal-to-noise ratio of 30 dB", 0.09, r(ar.loc[30, "S_frac"], 2), W), ("to 0.31 at 0 dB", 0.31, r(ar.loc[0, "S_frac"], 2), W), ("0.46 at $-10$ dB", 0.46, r(ar.loc[-10, "S_frac"], 2), W),
        ("fell from 0.32 to 0.08 and 0.003 bits", 0.32, r(ar.loc[30, "total"], 2), W), ("fell from 0.32 to 0.08 and 0.003 bits", 0.08, r(ar.loc[0, "total"], 2), W), ("fell from 0.32 to 0.08 and 0.003 bits", 0.003, r(ar.loc[-10, "total"], 3), W),
    ]
    rows = [dict(claim=s, paper=st, computed=cv, source=src, in_tex=(s in tex), ok=(s in tex) and abs(float(st) - float(cv)) < 1e-9) for s, st, cv, src in checks]
    out = pd.DataFrame(rows); os.makedirs(OUTD, exist_ok=True); out.to_csv(os.path.join(OUTD, "number_check_refinement.csv"), index=False)
    print(f"{int(out.ok.sum())} of {len(out)} checks match")
    if not out.ok.all():
        print(out[~out.ok].to_string()); sys.exit(1)


if __name__ == "__main__":
    main()
