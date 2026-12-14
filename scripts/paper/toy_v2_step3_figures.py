"""Toy v2, step 3 (figures): T5 AR(1) scaling, T6 oscillator lag-pair analysis (+ sinusoid estimator comparison), T4 ACF/PACF vs tPID maps.
Reads the CSVs written by toy_v2_step3_data.py; writes PNG (300 dpi) + PDF to results/paper_v2/toy/figures/.
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy_v2_common as C

FIG = os.path.join(C.OUT, "figures"); os.makedirs(FIG, exist_ok=True)
COL = dict(R="#3B6FB6", S="#D1603D", total="#222222", U="#7A7A7A", U2="#B0B0B0")
R_ = lambda f: pd.read_csv(os.path.join(C.OUT, f))


def style():
    fn = globals().get("apply_figure_style")
    if fn is not None:
        fn(sizes=(8, 7, 6))
    else:
        mpl.rcParams.update({"font.size": 7, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 6, "ytick.labelsize": 6,
                             "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                             "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 300, "figure.dpi": 150,
                             "axes.titlelocation": "left", "pdf.fonttype": 42})
    mpl.rcParams.update({"axes.titlelocation": "left", "pdf.fonttype": 42, "savefig.dpi": 300})


def letter(ax, s, dx=-0.16, dy=1.06):
    ax.text(dx, dy, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom", ha="left")


def row_header(ax, s, text, dx=-0.3):
    """Panel letter plus a row header on one line above the first panel of a row."""
    ax.text(dx, 1.16, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom", ha="left")
    t = ax.text(dx + 0.14, 1.165, text, transform=ax.transAxes, fontsize=8, va="bottom", ha="left")
    t.set_in_layout(False)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    return os.path.join(FIG, name + ".png")


def tri(df, col, n):
    M = np.full((n, n), np.nan)
    for a, b, v in zip(df.l1, df.l2, df[col]):
        M[int(b) - 1, int(a) - 1] = v
    return M


# =============================================================================== T5
def fig_T5():
    g = R_("step3_ar1_scaling.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3))
    shades = {0.5: 0.45, 0.9: 0.7, 0.99: 1.0}
    mk = {0.5: "o", 0.9: "s", 0.99: "^"}
    for ax, (xc, yc, sc, atom, xl, yl) in zip(axes, [
            ("theory_I_l2", "mean_R", "sd_R", "R", r"$-\frac{1}{2}\log_2(1-\rho(\ell_2)^2)$  (bits)", "estimated redundancy R (bits)"),
            ("theory_I_l1", "mean_total", "sd_total", "total", r"$-\frac{1}{2}\log_2(1-\rho(\ell_1)^2)$  (bits)", "estimated total information (bits)")]):
        lo, hi = 1e-5, 5.0
        ax.plot([lo, hi], [lo, hi], color="#999999", lw=0.8, zorder=1)
        ax.axhline(1 / (2 * 20000 * np.log(2)), color="#999999", lw=0.6, ls=":", zorder=1)
        for phi in (0.5, 0.9, 0.99):
            d = g[(g.phi == phi) & (g[xc] >= lo)]
            ax.errorbar(d[xc], d[yc], yerr=d[sc], fmt=mk[phi], ms=3.2, lw=0.6, color=COL[atom], alpha=shades[phi], mec="none",
                        label=rf"$\phi$ = {phi}", zorder=3)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.text(3.0, 1.6, "identity", color="#777777", fontsize=7, ha="right", va="top", rotation=38)
        ax.text(0.9, 1 / (2 * 20000 * np.log(2)) * 1.25, "bias floor 1/(2N ln 2)", color="#777777", fontsize=7, va="bottom", ha="right")
        ax.legend(loc="upper left", title="AR(1) coefficient", title_fontsize=7)
    axes[0].set_title("Redundancy equals the far-lag mutual information")
    axes[1].set_title("Total information equals the near-lag mutual information")
    letter(axes[0], "a"); letter(axes[1], "b")
    fig.tight_layout(w_pad=2.0)
    return fig, save(fig, "fig_T5_ar1_scaling")


# =============================================================================== T6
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
        ax.plot([1, 20], [2, 40], color="#444444", lw=0.6, ls=":")
        ax.set_xticks([5, 10, 20, 30, 40]); ax.set_xticklabels(["T/4", "T/2", "T", "3T/2", "2T"])
        ax.set_yticks([5, 10, 20, 30, 40]); ax.set_yticklabels(["T/4", "T/2", "T", "3T/2", "2T"])
        ax.set_ylabel(r"far lag $\ell_2$")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label("synergy S (bits)")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if r == 1:
            axes[r, 0].set_xlabel(r"lag $\ell$"); axes[r, 1].set_xlabel(r"lag $\tau$ (pair $\ell_1=\tau$, $\ell_2=2\tau$)"); ax.set_xlabel(r"near lag $\ell_1$")
    for ax, s in zip(axes.ravel(), "abcdef"):
        if s not in "ad":
            letter(ax, s, dx=-0.26, dy=1.02)
    fig.tight_layout(h_pad=3.4, w_pad=1.0, rect=(0, 0, 1, 0.96))
    return fig, save(fig, "fig_T6_oscillator_lagpairs")


def fig_T6_supp():
    sc = R_("step3_osc_tauscan.csv"); sc = sc[sc.process == "sine"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1))
    for ax, (q, col, yl, ttl) in zip(axes, [("I1", COL["total"], r"near-lag mutual information $I(X_t; X_{t-\tau})$ (bits)", "Pairwise information at quarter period is not zero"),
                                           ("S", COL["S"], "synergy S (bits)", "Synergy: KSG tracks the exact value at every lag")]):
        ex = sc[sc.estimator == "exact_mixture"].sort_values("tau"); an = sc[sc.estimator == "analytic_gaussian_acf"].sort_values("tau")
        ks = sc[sc.estimator == "ksg"].sort_values("tau"); gc = sc[sc.estimator == "gaussian_copula"].sort_values("tau"); gc = gc[gc.tau <= 20]
        ax.plot(ex.tau, ex[f"mean_{q}"], color=col, lw=1.4, label="exact (mixture density)")
        ax.plot(an.tau, an[f"mean_{q}"], color=col, lw=1.0, ls="--", label="Gaussian model of the ACF")
        ax.errorbar(ks.tau, ks[f"mean_{q}"], yerr=ks[f"sd_{q}"], fmt="o", ms=3.2, lw=0.5, color=col, mec="white", mew=0.4, label="KSG estimate", zorder=4)
        ax.errorbar(gc.tau, gc[f"mean_{q}"], yerr=gc[f"sd_{q}"], fmt="s", ms=3.0, lw=0.5, mfc="white", mec=col, ecolor=col, mew=0.8, label="Gaussian-copula estimate", zorder=3)
        ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xticklabels(["1", "T/4", "T/2", "3T/4", "T"])
        ax.set_xlabel(r"lag $\tau$ (pair $\ell_1=\tau$, $\ell_2=2\tau$)"); ax.set_ylabel(yl); ax.set_title(ttl); ax.set_ylim(bottom=-0.04)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color="#444444", lw=1.4, label="exact (mixture density)"), Line2D([], [], color="#444444", lw=1.0, ls="--", label="Gaussian model of the ACF"),
          Line2D([], [], color="#444444", marker="o", ms=3.5, lw=0, label="KSG estimate"),
          Line2D([], [], mfc="white", mec="#444444", marker="s", ms=3.5, lw=0, label="Gaussian-copula estimate")]
    letter(axes[0], "a", dx=-0.2); letter(axes[1], "b", dx=-0.2)
    fig.tight_layout(w_pad=2.0, rect=(0, 0.07, 1, 1))
    fig.legend(handles=hs, loc="lower center", ncol=4, handlelength=1.8, columnspacing=1.6)
    return fig, save(fig, "fig_T6_supp_sinusoid_estimators")


# =============================================================================== T4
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
                cb.set_ticks([0]); ax.text(0.97, 0.06, "S = 0 for\nevery lag pair", transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
            ax.set_xticks([1, 10, 20, 30]); ax.set_yticks([1, 10, 20, 30]); ax.set_ylabel(r"far lag $\ell_2$")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if r == 2:
                ax.set_xlabel(r"near lag $\ell_1$")
    for ax, s in zip(axes.ravel(), "abcdefghi"):
        if s not in "adg":
            letter(ax, s, dx=-0.24, dy=1.02)
    fig.tight_layout(h_pad=3.4, w_pad=0.8, rect=(0, 0, 1, 0.97))
    return fig, save(fig, "fig_T4_acf_pacf_vs_tpid")


if __name__ == "__main__":
    style()
    for f in (fig_T5, fig_T6, fig_T6_supp, fig_T4):
        fig, path = f(); print(path); plt.close(fig)
