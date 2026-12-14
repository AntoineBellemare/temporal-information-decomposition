"""Figures 6-13 of the v2 sleep analysis (continuation of sleep_v2_10_figures.py; same conventions)."""
import os, sys, numpy as np, pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleep_v2_common as C
import sleep_v2_10_figures as F
from sleep_v2_10_figures import OUT, ATOM_COL, STAGE_COL, MS, ADJ, LAGS, BASE, SMALL, TICK, style, save, letter, grid_matrix, draw_grid

KSG_PAIRS = [(1, 2), (2, 8), (4, 16), (8, 32), (16, 64), (32, 128)]


def _lab(pairs):
    return [f"{MS[a]}, {MS[b]}" for a, b in pairs]


# ---------------------------------------------------------------------------------------------------- Fig 6
def fig06_sfrac_maps(channel="C3"):
    style()
    om = pd.read_csv(os.path.join(OUT, "stage_stats_omnibus.csv"))
    o = om[(om.channel == channel) & (om.variant == "screened") & (om.grid == "primary") & (om.measure == "S_frac")]
    fig, axs = plt.subplots(1, 5, figsize=(7.2, 2.1), gridspec_kw=dict(wspace=0.12))
    for ax, st in zip(axs, C.STAGE_ORDER):
        M = grid_matrix(o, f"median_{st}")
        im = draw_grid(ax, M, annot=M, fmt="{:.2f}", cmap="viridis", vmin=0, vmax=1, annot_size=TICK - 2)
        ax.set_title(st, color=STAGE_COL[st]); ax.set_xlabel("Far lag (ms)"); ax.tick_params(axis="x", labelrotation=60)
        if ax is not axs[0]: ax.set_yticklabels([])
    axs[0].set_ylabel("Near lag (ms)")
    cb = fig.colorbar(im, ax=axs, fraction=0.015, pad=0.015); cb.set_label("Synergy fraction S/(S+R)")
    return save(fig, "sleep_fig06_sfrac_maps")


# ---------------------------------------------------------------------------------------------------- Fig 7
def fig07_n3_vs_wake(channel="C3"):
    style()
    pw = pd.read_csv(os.path.join(OUT, "stage_stats_pairwise.csv"))
    p = pw[(pw.channel == channel) & (pw.variant == "screened") & (pw.grid == "primary") & (pw.contrast == "Wake-N3")]
    meas = [("S_frac", "Synergy fraction S/(S+R)"), ("coinfo_norm", "Co-information / total"), ("numit_S", "NuMIT, synergy S"), ("numit_R", "NuMIT, redundancy R")]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.3), gridspec_kw=dict(wspace=0.12))
    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    for ax, (m, nm), lt in zip(axs, meas, "abcd"):
        d = p[p.measure == m].copy(); d["eff"] = -d.rank_biserial; d["sig"] = d.q < 0.05          # N3 minus Wake
        im = draw_grid(ax, grid_matrix(d, "eff"), mark=np.nan_to_num(grid_matrix(d, "sig")).astype(bool), cmap="RdBu_r", norm=norm)
        ax.set_title(nm, fontsize=TICK + 0.5); ax.set_xlabel("Far lag (ms)"); ax.tick_params(axis="x", labelrotation=60); letter(ax, lt)
        if ax is not axs[0]: ax.set_yticklabels([])
    axs[0].set_ylabel("Near lag (ms)")
    cb = fig.colorbar(im, ax=axs, fraction=0.015, pad=0.015, ticks=[-1, 0, 1]); cb.set_label("N3 minus Wake\n(rank-biserial r)")
    return save(fig, "sleep_fig07_n3_vs_wake_normalised"), int(p.n.max())


# ---------------------------------------------------------------------------------------------------- Fig 8
def fig08_topography(measure="S_frac"):
    style()
    pw = pd.read_csv(os.path.join(OUT, "stage_stats_pairwise.csv"))
    p = pw[(pw.variant == "screened") & (pw.grid == "primary") & (pw.contrast == "Wake-N3") & (pw.measure == measure)]
    chs = ["F3", "F4", "C3", "C4", "O1", "O2"]
    fig, axs = plt.subplots(1, 6, figsize=(7.2, 1.9), gridspec_kw=dict(wspace=0.1))
    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1); ns = {}
    for ax, ch in zip(axs, chs):
        d = p[p.channel == ch].copy(); d["eff"] = -d.rank_biserial; d["sig"] = d.q < 0.05; ns[ch] = int(d.n.max())
        im = draw_grid(ax, grid_matrix(d, "eff"), mark=np.nan_to_num(grid_matrix(d, "sig")).astype(bool), cmap="RdBu_r", norm=norm)
        ax.set_title(f"{ch} (n = {ns[ch]})"); ax.set_xlabel("Far lag (ms)"); ax.tick_params(axis="x", labelrotation=90)
        if ax is not axs[0]: ax.set_yticklabels([])
    axs[0].set_ylabel("Near lag (ms)")
    cb = fig.colorbar(im, ax=axs, fraction=0.012, pad=0.012, ticks=[-1, 0, 1]); cb.set_label("S/(S+R), N3 minus Wake\n(rank-biserial r)")
    return save(fig, "sleep_fig08_topography"), ns


# ---------------------------------------------------------------------------------------------------- Fig 9
def fig09_ksg():
    style()
    G = pd.read_csv(os.path.join(OUT, "ksg_corrected_group_tests.csv")); ss = pd.read_csv(os.path.join(OUT, "ksg_corrected_subject_stage.csv"))
    cs = pd.read_csv(os.path.join(OUT, "ksg_corrected_controls_summary.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw=dict(wspace=0.35))
    x = np.arange(len(KSG_PAIRS)); ax = axs[0]
    a = ss[(ss.null == "gs")].groupby(["subject", "l1", "l2", "measure"]).corr_excess_mean.mean().reset_index()
    for k, (m, nm) in enumerate((("total", "total information"), ("R", "redundancy R"), ("S", "synergy S"))):
        off = (k - 1) * 0.22
        for j, (l1, l2) in enumerate(KSG_PAIRS):
            v = a[(a.measure == m) & (a.l1 == l1) & (a.l2 == l2)].corr_excess_mean.values
            ax.scatter(np.full(len(v), j + off), v, s=5, color=ATOM_COL[m], alpha=0.55, lw=0, label=nm if j == 0 else None)
            ax.plot([j + off - 0.08, j + off + 0.08], [np.median(v)] * 2, color=ATOM_COL[m], lw=1.6)
    ax.axhline(0, color="0.4", lw=0.6); ax.set_xticks(x); ax.set_xticklabels(_lab(KSG_PAIRS), rotation=45, ha="right")
    ax.set_xlabel("Lag pair (ms)"); ax.set_ylabel("Non-Gaussian excess, data minus\nsurrogates (bits)"); ax.set_title("KSG finds information beyond the rank ACF")
    ax.legend(loc="upper right", handletextpad=0.1); letter(ax, "a")
    ax = axs[1]
    for kind, nm, col, mk in (("real_data_same_epochs", "EEG", "#222222", "o"), ("envelope", "Gaussian surrogate x EEG amplitude envelope", "#8C6BB1", "s"),
                              ("stationary", "stationary Gaussian surrogate", "0.6", "^")):
        d = cs[cs.kind == kind].set_index(["l1", "l2"]).loc[KSG_PAIRS]
        ax.plot(x, d.total_corr_excess_median.values, marker=mk, ms=3.5, lw=1, color=col, label=nm)
    ax.axhline(0, color="0.4", lw=0.6); ax.set_xticks(x); ax.set_xticklabels(_lab(KSG_PAIRS), rotation=45, ha="right")
    ax.set_xlabel("Lag pair (ms)"); ax.set_ylabel("Non-Gaussian excess of total\ninformation (bits)"); ax.set_title("Amplitude nonstationarity explains part of it")
    ax.set_ylim(-0.02, 0.125); ax.legend(loc="upper left", borderaxespad=0.1); letter(ax, "b")
    for a_, y_ in zip(axs, (axs[0].get_ylim()[0] + 0.004, 0.078)):
        a_.axvspan(-0.45, 0.45, color="0.92", lw=0, zorder=0); a_.text(0, y_, "test not\ncalibrated", ha="center", va="bottom", fontsize=TICK, color="0.35")
    return save(fig, "sleep_fig09_ksg_excess")


# ---------------------------------------------------------------------------------------------------- Fig 10
def fig10_invariance(pair=(4, 16)):
    style()
    df = pd.read_csv(os.path.join(OUT, "invariance_sim_per_epoch.csv")); df = df[(df.l1 == pair[0]) & (df.l2 == pair[1])]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw=dict(wspace=0.35))
    ax = axs[0]
    fam = [("i_scale_offset", "scale,\noffset"), ("ii_monotone", "monotone\ntransform"), ("iii_gain_ramp", "gain\nramp"), ("iii_gain_step", "gain\nstep"), ("iii_gain_sine", "gain\nsinusoid")]
    for i, (f, nm) in enumerate(fam):
        for k, (q, col) in enumerate((("rel_total", ATOM_COL["total"]), ("rel_S", ATOM_COL["S"]))):
            v = 100 * np.abs(df[df.family == f][q].replace([np.inf, -np.inf], np.nan).dropna().values); v = np.clip(v, 1e-13, None)
            lo, med, hi = np.percentile(v, [5, 50, 95]); xx = i + (k - 0.5) * 0.3
            ax.plot([xx, xx], [lo, hi], color=col, lw=1.2); ax.plot(xx, med, marker="o", ms=4, color=col, label=("total information", "synergy S")[k] if i == 0 else None)
    ax.set_yscale("log"); ax.set_ylim(5e-14, 5e3); ax.set_yticks([1e-12, 1e-8, 1e-4, 1, 100]); ax.set_yticklabels(["$10^{-12}$", "$10^{-8}$", "$10^{-4}$", "1", "100"])
    ax.set_xticks(range(len(fam))); ax.set_xticklabels([n for _, n in fam]); ax.set_ylabel("|Change| relative to unmodified epoch (%)")
    ax.set_title("Invariance is exact for monotone transforms only"); ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.55)); letter(ax, "a")
    ax = axs[1]
    for f, nm, ls, mk in (("iv_drift_sine_before_highpass", "added before the\n0.5 Hz high-pass", "-", "o"), ("iv_drift_sine_no_highpass", "added after\nfiltering", "--", "s")):
        d = df[(df.family == f) & df.condition.str.contains("A=5 SD")]
        g = d.groupby("parameter").rel_total.apply(lambda s: pd.Series(np.percentile(np.clip(100 * np.abs(s), 1e-13, None), [5, 50, 95]), index=["lo", "med", "hi"])).unstack()
        ax.plot(g.index, g.med, marker=mk, ms=3.5, lw=1, ls=ls, color=ATOM_COL["total"], label=nm); ax.fill_between(g.index, g.lo, g.hi, color=ATOM_COL["total"], alpha=0.12, lw=0)
    ax.axvline(0.5, color="0.5", lw=0.6, ls=":"); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(5e-14, 5e4)
    ax.set_yticks([1e-12, 1e-8, 1e-4, 1, 100]); ax.set_yticklabels(["$10^{-12}$", "$10^{-8}$", "$10^{-4}$", "1", "100"])
    ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2]); ax.set_xticklabels(["0.02", "0.05", "0.1", "0.2", "0.5", "1", "2"])
    ax.set_xlabel("Frequency of additive drift (Hz), amplitude 5 SD"); ax.set_ylabel("|Change| of total information (%)")
    ax.set_title("Drift is removed by the high-pass, not by ranks"); ax.legend(loc="lower right"); letter(ax, "b")
    return save(fig, "sleep_fig10_invariance"), int(df.base.nunique())


# ---------------------------------------------------------------------------------------------------- Fig 11
def fig11_delta():
    style()
    w = pd.read_csv(os.path.join(OUT, "s5_v1_windows.csv")); w["S_frac"] = w.S / (w.S + w.R)
    from scipy import stats
    g = w.groupby(["subject", "stage", "kind", "window"])[["S_frac", "delta_frac"]].mean().reset_index()
    per = g.groupby(["subject", "stage", "kind"]).apply(lambda s: pd.Series(dict(rho=stats.spearmanr(s.S_frac, s.delta_frac)[0], n=len(s)))).reset_index()
    per = per[per.n >= 20]; per.to_csv(os.path.join(OUT, "s5_v1_per_subject_rho.csv"), index=False)
    v2 = pd.read_csv(os.path.join(OUT, "s5_v2_within_stage_summary.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1.25, 1, 1], wspace=0.4))
    ax = axs[0]; pos = {("Wake", "observed"): 0, ("Wake", "far_window"): 1, ("N3", "observed"): 2.6, ("N3", "far_window"): 3.6}
    for st in ("Wake", "N3"):
        wide = per[per.stage == st].pivot(index="subject", columns="kind", values="rho").dropna()
        for _, r in wide.iterrows():
            ax.plot([pos[(st, "observed")], pos[(st, "far_window")]], [r.observed, r.far_window], color="0.8", lw=0.5, zorder=1)
        for kind, mk, fc in (("observed", "o", STAGE_COL[st]), ("far_window", "o", "white")):
            ax.scatter(np.full(len(wide), pos[(st, kind)]), wide[kind], s=14, marker=mk, facecolor=fc, edgecolor=STAGE_COL[st], lw=0.8, zorder=2)
            ax.plot([pos[(st, kind)] - 0.25, pos[(st, kind)] + 0.25], [wide[kind].median()] * 2, color="k", lw=1.2, zorder=3)
    ax.axhline(0, color="0.4", lw=0.6); ax.set_xticks(list(pos.values())); ax.set_xticklabels(["Wake\nobserved", "Wake\nno-dep.\nnull", "N3\nobserved", "N3\nno-dep.\nnull"])
    ax.set_ylabel("Within-stage Spearman $\\rho$,\nS/(S+R) vs delta fraction"); ax.set_title("v1 design: the null gives the same pattern"); letter(ax, "a")
    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    for ax, st, lt in zip(axs[1:], ("Wake", "N3"), "bc"):
        d = v2[v2.stage == st].copy(); d["sig"] = d.rho_copula_q < 0.05
        im = draw_grid(ax, grid_matrix(d, "rho_copula_median"), mark=np.nan_to_num(grid_matrix(d, "sig")).astype(bool), cmap="RdBu_r", norm=norm)
        ax.set_title(f"v2 design, {st} (n = {int(d.rho_copula_n_subjects.max())})"); ax.set_xlabel("Far lag (ms)"); ax.tick_params(axis="x", labelrotation=60); letter(ax, lt)
    axs[1].set_ylabel("Near lag (ms)")
    cb = fig.colorbar(im, ax=axs[1:], fraction=0.03, pad=0.03, ticks=[-1, 0, 1]); cb.set_label("Median within-stage $\\rho$")
    return save(fig, "sleep_fig11_delta_dissociation"), per


# ---------------------------------------------------------------------------------------------------- Fig 12
def fig12_predictability(model="hgb"):
    style()
    r = pd.read_csv(os.path.join(OUT, "metrics_predict_tpid_r2_summary.csv")); r = r[r.model == model]
    meas = [("total", "Total information"), ("R", "Redundancy R"), ("S", "Synergy S"), ("S_frac", "S/(S+R)"), ("coinfo_norm", "Co-info. / total"), ("numit_S", "NuMIT quantile, S")]
    fig, axs = plt.subplots(1, 6, figsize=(7.2, 1.9), gridspec_kw=dict(wspace=0.1))
    for ax, (m, nm) in zip(axs, meas):
        M = np.clip(grid_matrix(r[r.target == m], "r2_median"), 0, 1); A = grid_matrix(r[r.target == m], "r2_median")
        im = draw_grid(ax, M, annot=A, fmt="{:.1f}", cmap="viridis", vmin=0, vmax=1, annot_size=TICK - 2)
        ax.set_title(nm, fontsize=SMALL); ax.set_xlabel("Far lag (ms)"); ax.tick_params(axis="x", labelrotation=90)
        if ax is not axs[0]: ax.set_yticklabels([])
    axs[0].set_ylabel("Near lag (ms)")
    cb = fig.colorbar(im, ax=axs, fraction=0.012, pad=0.012); cb.set_label("Cross-validated $R^2$\nfrom standard metrics")
    return save(fig, "sleep_fig12_predictability")


# ---------------------------------------------------------------------------------------------------- Fig 13
def fig13_classification(classifier="logreg", channel="C3"):
    style()
    d = pd.read_csv(os.path.join(OUT, "stage_classification_per_subject.csv")); d = d[(d.classifier == classifier) & (d.channel == channel)]
    sets = [("std", "standard\nmetrics"), ("acf", "rank ACF"), ("tpid", "tPID"), ("std+tpid", "standard\n+ tPID")]
    w = d.pivot(index="test_subject", columns="features", values="balanced_accuracy")
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    cols = {"std": "0.45", "acf": "0.7", "tpid": "#D1603D", "std+tpid": "#222222"}
    for _, r in w.iterrows():
        ax.plot(range(len(sets)), [r[s] for s, _ in sets], color="0.85", lw=0.5, zorder=1)
    for i, (s, nm) in enumerate(sets):
        ax.scatter(np.full(len(w), i), w[s], s=14, color=cols[s], zorder=2, lw=0)
        ax.plot([i - 0.25, i + 0.25], [w[s].median()] * 2, color="k", lw=1.3, zorder=3)
    ax.axhline(0.2, color="0.5", lw=0.6, ls=":"); ax.text(len(sets) - 0.55, 0.21, "chance", fontsize=SMALL, color="0.4", va="bottom", ha="right")
    ax.set_xticks(range(len(sets))); ax.set_xticklabels([n for _, n in sets]); ax.set_ylabel("Balanced accuracy, held-out subject"); ax.set_ylim(0.15, 1.0)
    ax.set_title("tPID features do not improve stage classification")
    return save(fig, "sleep_fig13_classification"), w
