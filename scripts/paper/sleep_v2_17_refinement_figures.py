"""Figures of the refinement round of the v2 sleep analysis (main-text figures of Sections 5.4, 5.5 and 5.7).

  fig13_beyond_acf_by_stage   excess over the rank autocorrelation function by stage (block A)
  fig14_lag_structure         autocorrelation, lag-by-lag partial information, memory depth, dense synergy-fraction maps (block B)
  fig15_power_control         stage effects after removal of power covariates, power-matched epochs, additive noise (block C)

Inputs: results/paper_v2/sleep/refinement/ (written by sleep_v2_12 ... sleep_v2_16).
Output: paper/figures/<name>.pdf and .png, or the folder named by the environment variable TPID_FIG_OUT.
The versions in the compiled manuscript were drawn interactively with the same data and layout; fonts and spacing of
the files written here can differ slightly.
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleep_v2_common as C
from sleep_v2_10_figures import style, letter, STAGE_COL as STC, ATOM_COL as COL

RD = os.path.join(C.OUT, "refinement")
FIGD = os.environ.get("TPID_FIG_OUT") or os.path.join(C.REPO, "paper", "figures")
STG = C.STAGE_ORDER
ms = lambda k: 1000.0 * np.asarray(k, float) / C.FS
R_ = lambda f: pd.read_csv(os.path.join(RD, f))
KSG_PAIRS = [(2, 8), (4, 16), (8, 32), (16, 64), (32, 128)]
MEAS = ["total", "R", "S", "S_frac", "coinfo_norm"]
MLAB = ["Total", "R", "S", "S/\n(S+R)", "Co-info/\ntotal"]


def save(fig, name):
    os.makedirs(FIGD, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGD, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig13():
    eb = R_("ksgA_excess_by_stage.csv"); eb = eb[eb["sample"] == "extended"]
    cd = R_("ksgA_contrast_decomposition.csv"); cdx = cd[(cd["sample"] == "extended") & (cd.measure == "total")]
    es = R_("ksgA_envelope_share.csv"); et = es[es.measure == "total"]
    kinds = ["stationary", "env_2s", "env_0.5s", "env_0.25s"]; kl = ["none", "2 s", "0.5 s", "0.25 s"]
    xs = np.arange(len(KSG_PAIRS))
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.62, width_ratios=[1.15, 1, 1]))
    ax = axs[0]
    for st in STG:
        d = eb[(eb.stage == st) & (eb.measure == "total")].set_index(["l1", "l2"]).loc[KSG_PAIRS]
        ax.plot(xs, d.excess_median, "-o", color=STC[st], ms=3, lw=1.2, label=st)
        ax.vlines(xs, d.excess_min, d.excess_max, color=STC[st], lw=0.6, alpha=0.5)
    ax.axhline(0, color="#999999", lw=0.6); ax.set_ylim(-0.005, 0.2)
    ax.set_ylabel("Excess over surrogates (bits)"); ax.set_title("Present in every stage", loc="left")
    ax.legend(frameon=False, ncol=2, loc="upper right", handlelength=1.2, columnspacing=0.8)
    ax = axs[1]
    for i, p in enumerate(KSG_PAIRS):
        d = cdx[(cdx.l1 == p[0]) & (cdx.l2 == p[1])]
        ax.scatter(np.full(len(d), i) + np.linspace(-0.25, 0.25, len(d)), d.d_excess_median.abs() / d.d_ksg_median.abs(), s=9,
                   color=np.where(d.q_ksg < 0.05, "#222222", "#BBBBBB"), zorder=3)
    ax.set_yscale("log"); ax.axhline(1, color="#999999", lw=0.6, ls="--")
    ax.set_ylabel("Excess difference /\nKSG difference (absolute)"); ax.set_title("Small part of stage contrasts", loc="left")
    ax.set_yticks([0.001, 0.01, 0.1, 1]); ax.set_yticklabels(["0.001", "0.01", "0.1", "1"])
    for a in axs[:2]:
        a.set_xticks(xs); a.set_xticklabels([f"{ms(p[0]):.0f}–{ms(p[1]):.0f}" for p in KSG_PAIRS], rotation=45, ha="right", rotation_mode="anchor")
        a.set_xlabel("Lag pair (ms)", labelpad=6)
    ax = axs[2]
    for st in STG:
        d = et[et.stage == st].set_index("kind").loc[kinds]; ax.plot(range(4), d.share, "-o", color=STC[st], ms=3, lw=1.2)
    ax.axhline(0, color="#999999", lw=0.6); ax.axhline(1, color="#999999", lw=0.6, ls="--")
    ax.set_xticks(range(4)); ax.set_xticklabels(kl); ax.set_ylim(-0.1, 1.7)
    ax.set_xlabel("Envelope resolution", labelpad=6); ax.set_ylabel("Share of excess reproduced"); ax.set_title("Amplitude modulation", loc="left")
    for a, l in zip(axs, "abc"): letter(a, l)
    save(fig, "fig13_beyond_acf_by_stage")


def dense_maps(channel="C3"):
    z = np.load(os.path.join(RD, f"lag_dense_maps_{channel}.npz"), allow_pickle=True)
    zst = [str(s) for s in z["stages"]]; l1, l2 = z["l1"], z["l2"]

    def dense(key, st):
        v = np.nanmedian(z[key][:, zst.index(st)], axis=0); M = np.full((128, 128), np.nan); M[l1 - 1, l2 - 1] = v
        return M                                              # rows: near lag, columns: far lag (samples - 1)

    def mask(st):
        i = zst.index(st)
        ok = ((np.nanmedian(z["R"][:, i] / z["floor_R"][:, i][:, None], axis=0) >= 5)
              & (np.nanmedian(z["S"][:, i] / z["floor_S"][:, i][:, None], axis=0) >= 5))
        M = np.zeros((128, 128), bool); M[l1 - 1, l2 - 1] = ok
        return M
    return dense, mask, l1, l2


def fig14(channel="C3"):
    la = R_("lag_acf_mean_subject_stage.csv"); la = la[la.channel == channel]
    pp = R_("pacf_profiles_subject_stage.csv"); pp = pp[pp.channel == channel]
    pr = R_("pacf_reference_profiles.csv"); ref = pr[pr.process == "white_noise_unfiltered"]
    md = R_("pacf_memory_depth.csv"); md = md[md.channel == channel]
    tr = R_("pacf_tpid_relation.csv"); tr = tr[tr.channel == channel]
    dense, mask, _, _ = dense_maps(channel)
    fig = plt.figure(figsize=(7.2, 5.0)); gs = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.62, left=0.08, right=0.98, top=0.94, bottom=0.09)
    ax = fig.add_subplot(gs[0, 0])
    for st in STG:
        d = la[la.stage == st].groupby("lag").rho_mean.median(); d = d[(d.index >= 1) & (d.index <= 128)]
        ax.plot(ms(d.index.values), d.values, color=STC[st], lw=1.2, label=st)
    ax.axhline(0, color="#999999", lw=0.6); ax.set_xscale("log"); ax.set_xticks([4, 16, 62, 250]); ax.set_xticklabels(["4", "16", "62", "250"]); ax.minorticks_off()
    ax.set_xlabel("Lag (ms)"); ax.set_ylabel("Rank autocorrelation"); ax.set_title("Autocorrelation", loc="left")
    ax.legend(frameon=False, handlelength=1.2, loc="lower left", ncol=2, columnspacing=0.8)
    ax = fig.add_subplot(gs[0, 1])
    for st in STG:
        d = pp[pp.stage == st].groupby("k").delta_mean.median(); ax.plot(ms(d.index.values), d.values, color=STC[st], lw=1.2)
    ax.plot(ms(ref.k), ref.analytic_floor, color="#999999", lw=0.8, ls="--")
    ax.text(0.04, 0.05, "white-noise floor", transform=ax.transAxes, color="#777777", fontsize=6)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(3e-5, 8); ax.set_xticks([4, 16, 62, 250]); ax.set_xticklabels(["4", "16", "62", "250"]); ax.minorticks_off()
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1]); ax.set_yticklabels(["0.0001", "0.001", "0.01", "0.1", "1"])
    ax.set_xlabel("Lag k (ms)"); ax.set_ylabel("Added by lag k given\nall shorter lags (bits)"); ax.set_title("Partial information", loc="left")
    ax = fig.add_subplot(gs[0, 2])
    for i, st in enumerate(STG):
        d = md[md.stage == st]
        for j, (c, mk) in enumerate((("k90_ms", "o"), ("k99_ms", "s"))):
            x0 = i + (j - 0.5) * 0.34
            ax.scatter(np.full(len(d), x0) + np.linspace(-0.07, 0.07, len(d)), d[c], s=7, marker=mk, color=STC[st], alpha=0.9 - 0.45 * j, linewidths=0)
            ax.hlines(d[c].median(), x0 - 0.13, x0 + 0.13, color="#222222", lw=1.2)
    ax.set_yscale("log"); ax.set_yticks([8, 16, 31, 62, 125, 250]); ax.set_yticklabels(["8", "16", "31", "62", "125", "250"]); ax.minorticks_off()
    ax.set_xticks(range(5)); ax.set_xticklabels(STG); ax.set_ylabel("Lag reaching 90 % (circles)\nand 99 % (squares) (ms)"); ax.set_title("Memory depth", loc="left")
    cmap = plt.get_cmap("RdBu_r").copy(); cmap.set_bad("#E6E6E6")
    g8 = [1, 2, 4, 8, 16, 32, 64, 128]; pts = [(float(ms(b)), float(ms(a))) for a in g8 for b in g8 if a < b]
    for j, st in enumerate(("Wake", "N3")):
        ax = fig.add_subplot(gs[1, j]); M = dense("S_frac", st).copy(); M[~mask(st)] = np.nan
        im = ax.imshow(M, origin="lower", cmap=cmap, vmin=0, vmax=1, extent=[ms(0.5), ms(128.5), ms(0.5), ms(128.5)], aspect="equal", interpolation="nearest")
        ax.scatter(*zip(*pts), s=5, facecolors="none", edgecolors="#222222", linewidths=0.5)
        ax.set_xlabel("Far lag (ms)"); ax.set_ylabel("Near lag (ms)"); ax.set_title(f"S / (S + R), {st}", loc="left")
        ax.set_xticks([0, 125, 250, 375, 500]); ax.set_yticks([0, 125, 250, 375, 500])
        if j == 1:
            cax = ax.inset_axes([0.08, 0.9, 0.4, 0.045]); cb = fig.colorbar(im, cax=cax, orientation="horizontal")
            cb.set_ticks([0, 0.5, 1]); cb.ax.tick_params(labelsize=6, length=2)
    ax = fig.add_subplot(gs[1, 2])
    for i, st in enumerate(STG):
        d = tr[tr.stage == st]
        ax.scatter(np.full(len(d), i) + np.linspace(-0.15, 0.15, len(d)), d.octave_over_pi128, s=9, color=STC[st], linewidths=0)
        ax.hlines(d.octave_over_pi128.median(), i - 0.25, i + 0.25, color="#222222", lw=1.2)
    ax.set_ylim(0.7, 1.02); ax.set_xticks(range(5)); ax.set_xticklabels(STG)
    ax.set_ylabel("Information of 8 octave lags /\ninformation of 128 lags"); ax.set_title("Octave grid coverage", loc="left")
    for a, l in zip([a for a in fig.axes if a.get_title(loc="left")], "abcdef"): letter(a, l)
    save(fig, "fig14_lag_structure")


def fig15():
    S = R_("power_resid_summary.csv"); Sa = S[S.scope == "all_contrasts"].set_index(["variant", "measure"])
    M = R_("power_matched_tests.csv"); Mm = M[(M.bins == "0.05/0.1") & (M.contrast == "N2-N3")]
    sn = R_("power_snr_simulation.csv")
    var = [("raw", "Unadjusted", "#222222"), ("abs_hgb", "Broadband power removed", "#8A8A8A"), ("power_hgb", "Power + spectral shape removed", "#C9A227")]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.5, left=0.08, right=0.98, top=0.86, bottom=0.2))
    ax = axs[0]; w = 0.26
    for j, (v, lb, c) in enumerate(var):
        vals = [Sa.loc[(v, m), "n_sig_adj"] for m in MEAS]; ax.bar(np.arange(5) + (j - 1) * w, vals, w, color=c, label=lb)
        for x0, y in zip(np.arange(5) + (j - 1) * w, vals):
            if y == 0: ax.plot([x0 - w / 2.4, x0 + w / 2.4], [1.2, 1.2], color=c, lw=1.5)      # visible stub for zero
    ax.set_xticks(range(5)); ax.set_xticklabels(MLAB); ax.set_ylabel("Significant stage contrasts (of 150)"); ax.set_ylim(0, 190)
    ax.legend(frameon=False, loc="upper left", handlelength=1, fontsize=6, borderaxespad=0.1); ax.set_title("After adjustment", loc="left")
    ax = axs[1]; lo, hi = -1.5, 2.2
    for i, m in enumerate(MEAS):
        d = Mm[Mm.measure == m]; r = (d.median_diff_matched / d.median_diff_unmatched_same_subjects).values
        xx = np.full(len(d), i) + np.linspace(-0.22, 0.22, len(d)); inr = (r >= lo) & (r <= hi); cc = np.where(d.q_matched < 0.05, "#222222", "#BBBBBB")
        ax.scatter(xx[inr], r[inr], s=9, color=cc[inr], zorder=3)
        ax.scatter(xx[~inr], np.clip(r[~inr], lo + 0.08, hi - 0.08), s=14, marker="^", facecolors="none", edgecolors=cc[~inr], linewidths=0.7, zorder=3)
        ax.hlines(np.median(r), i - 0.3, i + 0.3, color="#C9A227", lw=1.4, zorder=4)
    ax.axhline(0, color="#999999", lw=0.6); ax.axhline(1, color="#999999", lw=0.6, ls="--"); ax.set_ylim(lo, hi)
    ax.set_xticks(range(5)); ax.set_xticklabels(MLAB); ax.set_ylabel("Matched / unmatched difference"); ax.set_title("N2 vs N3, power-matched", loc="left")
    ax = axs[2]
    for proc, ls in zip(sn.process.unique(), ("-", "--")):
        d = sn[(sn.process == proc) & (sn.l1 == 4) & (sn.l2 == 16)]
        ax.plot(d.snr_db, d.S_frac, ls, color=COL["S"], lw=1.3); ax.plot(d.snr_db, d.total / d.total.max(), ls, color=COL["total"], lw=1.0)
    ax.text(29, 0.16, "S / (S + R)", color=COL["S"], ha="right", fontsize=7); ax.text(29, 0.86, "total / maximum", color=COL["total"], ha="right", fontsize=7)
    ax.set_xlabel("Signal-to-noise ratio (dB)"); ax.set_ylabel("Value at (16, 62) ms"); ax.set_ylim(0, 1.05); ax.set_title("Added white noise", loc="left")
    for a, l in zip(axs, "abc"): letter(a, l)
    save(fig, "fig15_power_control")


if __name__ == "__main__":
    style()
    fig13(); fig14(); fig15()
    print("written to", FIGD)
