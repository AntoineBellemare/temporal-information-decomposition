"""Toy v2: lag-pair map figures re-rendered with the paper-wide axis convention
(x axis = far lag l2, y axis = near lag l1; data in the lower-right triangle, origin bottom-left).

Only the lag-pair map panels differ from fig_T4_acf_pacf_vs_tpid, fig_T6_oscillator_lagpairs and fig_suite_synergy_maps
(toy_v2_step3_figures.py, toy_v2_step2_figures.py); all other panels, data and styling are identical.
Writes *_v2.png (300 dpi) and *_v2.pdf to results/paper_v2/toy/figures/; the original files are not touched.
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy_v2_common as C
import toy_v2_step3_figures as F3

FIG = F3.FIG; COL = F3.COL; R_ = F3.R_; letter = F3.letter; save = F3.save; row_header = F3.row_header


def tri(df, col, n):
    M = np.full((n, n), np.nan)
    for a, b, v in zip(df.l1, df.l2, df[col]):
        M[int(a) - 1, int(b) - 1] = v
    return M


def fig_T6():
    maps = R_("step3_osc_maps_analytic.csv"); sc = R_("step3_osc_tauscan.csv"); ac = R_("step3_osc_acf.csv")
    rows = [("sine", "Noisy sinusoid (period T = 20 samples, noise SD 0.2), Gaussian model", "acf_sine", "gaussian_raw"),
            ("ar2_osc", "AR(2) oscillator (period T = 20 samples, pole modulus 0.95)", "acf_ar2_osc", "gaussian_copula")]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0), gridspec_kw=dict(width_ratios=[1, 1.35, 1.25]))
    for r, (name, title, acol, est) in enumerate(rows):
        ax = axes[r, 0]
        ax.axhline(0, color="#bbbbbb", lw=0.6)
        ax.plot(ac.lag, ac[acol], color=COL["total"], lw=1.2, marker="o", ms=2)
        ax.set_xticks([0, 5, 10, 20, 30, 40]); ax.set_xticklabels(["0", "T/4", "T/2", "T", "3T/2", "2T"])
        ax.set_ylabel(r"autocorrelation $\rho(\ell)$"); ax.set_ylim(-1.05, 1.05)
        row_header(ax, "ad"[r], title, dx=-0.32)
        ax = axes[r, 1]
        a = sc[(sc.process == name) & (sc.estimator == "analytic_gaussian_acf")].sort_values("tau")
        s = sc[(sc.process == name) & (sc.estimator == est)].sort_values("tau"); s = s[s.tau <= 20]
        ax.plot(a.tau, a.mean_I1, color=COL["U"], lw=1.0, label=r"$I_1$ = I(near lag; present)")
        ax.plot(a.tau, a.mean_I2, color=COL["U"], lw=1.0, ls="--", label=r"$I_2$ = I(far lag; present)")
        ax.plot(a.tau, a.mean_total, color=COL["total"], lw=1.3, label=r"total information $I_{12}$")
        ax.plot(a.tau, a.mean_R, color=COL["R"], lw=1.3, label="redundancy R")
        ax.plot(a.tau, a.mean_S, color=COL["S"], lw=1.3, label="synergy S")
        for q in ("total", "R", "S"):
            ax.errorbar(s.tau, s[f"mean_{q}"], yerr=s[f"sd_{q}"], fmt="o", ms=2.6, lw=0.5, color=COL[q], mec="white", mew=0.3, zorder=4)
        ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xticklabels(["1", "T/4", "T/2", "3T/4", "T"])
        ax.set_ylabel("information (bits)"); ax.set_ylim(bottom=-0.05)
        if r == 0:
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=1, handlelength=1.6, labelspacing=0.25, borderaxespad=0.1)
            ax.set_ylim(-0.05, 3.2)
        ax = axes[r, 2]
        d = maps[maps.process == name]
        im = ax.imshow(tri(d, "S", 40), origin="lower", cmap="Oranges", vmin=0, extent=[0.5, 40.5, 0.5, 40.5], aspect="equal")
        ax.plot([2, 40], [1, 20], color="#444444", lw=0.6, ls=":")
        ax.set_xticks([5, 10, 20, 30, 40]); ax.set_xticklabels(["T/4", "T/2", "T", "3T/2", "2T"])
        ax.set_yticks([5, 10, 20, 30, 40]); ax.set_yticklabels(["T/4", "T/2", "T", "3T/2", "2T"])
        ax.set_ylabel(r"near lag $\ell_1$")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label("synergy S (bits)")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if r == 1:
            axes[r, 0].set_xlabel(r"lag $\ell$"); axes[r, 1].set_xlabel(r"lag $\tau$ (pair $\ell_1=\tau$, $\ell_2=2\tau$)"); ax.set_xlabel(r"far lag $\ell_2$")
    for ax, s in zip(axes.ravel(), "abcdef"):
        if s not in "ad":
            letter(ax, s, dx=-0.26, dy=1.02)
    fig.tight_layout(h_pad=3.4, w_pad=1.0, rect=(0, 0, 1, 0.96))
    return fig, save(fig, "fig_T6_oscillator_lagpairs_v2")


def fig_T4():
    cur = R_("step3_acf_pacf_curves.csv"); mp = R_("step3_acf_pacf_maps.csv")
    names = list(dict.fromkeys(cur.process)); K = 30
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 6.6), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    for r, name in enumerate(names):
        c = cur[cur.process == name]; d = mp[mp.process == name]
        ax = axes[r, 0]
        ax.axhline(0, color="#bbbbbb", lw=0.6)
        ax.vlines(c.lag[1:], 0, c.pacf[1:], color=COL["U"], lw=1.8, label="partial autocorrelation")
        ax.plot(c.lag, c.acf, color=COL["total"], lw=1.2, marker="o", ms=2, label="autocorrelation")
        ax.set_ylim(-1.05, 1.05); ax.set_ylabel("correlation"); row_header(ax, "adg"[r], name, dx=-0.24)
        if r == 2:
            ax.legend(loc="lower right"); ax.set_xlabel(r"lag $\ell$ (samples)")
        for j, (q, cmap, lab) in enumerate([("R", "Blues", "redundancy R (bits)"), ("S", "Oranges", "synergy S (bits)")]):
            ax = axes[r, j + 1]
            M = tri(d, q, K); vmax = np.nanmax(M)
            im = ax.imshow(M, origin="lower", cmap=cmap, vmin=0, vmax=vmax if vmax > 1e-9 else 1.0, extent=[0.5, K + 0.5, 0.5, K + 0.5], aspect="equal")
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label(lab)
            if vmax <= 1e-9:
                cb.set_ticks([0]); ax.text(0.04, 0.95, "S = 0 for\nevery lag pair", transform=ax.transAxes, ha="left", va="top", fontsize=7)
            ax.set_xticks([1, 10, 20, 30]); ax.set_yticks([1, 10, 20, 30]); ax.set_ylabel(r"near lag $\ell_1$")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if r == 2:
                ax.set_xlabel(r"far lag $\ell_2$")
    for ax, s in zip(axes.ravel(), "abcdefghi"):
        if s not in "adg":
            letter(ax, s, dx=-0.24, dy=1.02)
    fig.tight_layout(h_pad=3.4, w_pad=0.8, rect=(0, 0, 1, 0.97))
    return fig, save(fig, "fig_T4_acf_pacf_vs_tpid_v2")


def fig_maps():
    SU = R_("step2_suite_maps.csv")
    cols = [("hier", "plugin", "hierarchical COPY+XOR\n(plug-in)"), ("xgv", "ksg", "XOR-gated variance\n(KSG)"), ("sine", "ksg", "noisy sinusoid\n(KSG)"), ("ar2_osc", "gaussian_copula", "AR(2) oscillator\n(Gaussian copula)")]
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.6), layout="constrained")
    for c, (p, e, name) in enumerate(cols):
        d = SU[SU.process == p]; lags = sorted(set(d.l1) | set(d.l2)); ix = {l: i for i, l in enumerate(lags)}; n = len(lags)
        vmax = max(d[d.estimator == "truth"].mean_S.max(), d[d.estimator == e].mean_S.max())
        for r, est in enumerate(["truth", e]):
            ax = axes[r, c]; M = np.full((n, n), np.nan); dd = d[d.estimator == est]
            for a, b, v in zip(dd.l1, dd.l2, dd.mean_S):
                M[ix[a], ix[b]] = v
            im = ax.imshow(M, origin="lower", cmap="Oranges", vmin=0, vmax=vmax, aspect="equal")
            tk = [i for i, l in enumerate(lags) if l in (1, 4, 8, 12, 20)] if n > 8 else [0, 2, 4, 6]
            ax.set_xticks(tk); ax.set_xticklabels([lags[i] for i in tk]); ax.set_yticks(tk); ax.set_yticklabels([lags[i] for i in tk])
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if r == 0:
                ax.set_title(name, fontsize=7)
            else:
                ax.set_xlabel(r"far lag $\ell_2$")
            if c == 0:
                ax.set_ylabel(("ground truth" if r == 0 else "estimate") + "\n" + r"near lag $\ell_1$")
        cb = fig.colorbar(im, ax=axes[:, c], location="bottom", shrink=0.85, pad=0.03); cb.set_label("synergy S (bits)")
    return fig, save(fig, "fig_suite_synergy_maps_v2")


if __name__ == "__main__":
    F3.style()
    for f in (fig_T6, fig_T4, fig_maps):
        fig, path = f(); print(path); plt.close(fig)
