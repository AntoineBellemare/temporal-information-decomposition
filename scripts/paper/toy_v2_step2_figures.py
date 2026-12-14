"""Toy v2, step 2 (figures): suite overview against ground truth, estimator benchmark (T7), v1 bias mechanism, suite S maps."""
import os, sys
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy_v2_common as C
import toy_v2_step3_figures as F3

FIG = F3.FIG; COL = F3.COL; R_ = F3.R_; letter = F3.letter; save = F3.save
EST = {"truth": dict(color="#111111", marker="|", label="ground truth"),
       "gaussian_copula": dict(color="#555555", marker="s", label="Gaussian copula"),
       "ksg": dict(color="#1B8A7A", marker="o", label="KSG (k = 4)"),
       "binned4": dict(color="#8E6BBF", marker="^", label="binned plug-in (4 bins)"),
       "binned4_mm": dict(color="#8E6BBF", marker="v", label="binned + Miller-Madow (4 bins)"),
       "binned8_mm": dict(color="#C3A6E8", marker="D", label="binned + Miller-Madow (8 bins)"),
       "plugin": dict(color="#8E6BBF", marker="^", label="plug-in on symbols / 4 bins")}
NAMES = {"copy": "noisy COPY", "xor": "noisy XOR", "hier": "hierarchical COPY+XOR", "ar1_0.9": "AR(1), 0.9", "ar1_0.99": "AR(1), 0.99",
         "ar2_osc": "AR(2) oscillator", "sine": "noisy sinusoid", "xgv": "XOR-gated variance", "iid": "i.i.d."}


def fig_suite():
    SU = R_("step2_suite_maps.csv")
    rows = [("iid", 1, 2), ("copy", 1, 2), ("xor", 1, 2), ("hier", 5, 6), ("ar1_0.9", 1, 2), ("ar1_0.99", 1, 2), ("ar2_osc", 1, 2), ("sine", 3, 6), ("xgv", 1, 2), ("xgv", 1, 3)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.9), sharey=True)
    for ax, (q, ttl) in zip(axes, [("S", "synergy S (bits)"), ("R", "redundancy R (bits)")]):
        for i, (p, l1, l2) in enumerate(rows):
            y = len(rows) - 1 - i
            d = SU[(SU.process == p) & (SU.l1 == l1) & (SU.l2 == l2)].set_index("estimator")
            ax.axhline(y, color="#eeeeee", lw=0.6, zorder=0)
            for e, off in (("gaussian_copula", 0.22), ("ksg", 0.0), ("binned4", -0.22), ("plugin", -0.22)):
                if e in d.index:
                    st = EST[e]
                    ax.errorbar(d.loc[e, f"mean_{q}"], y + off, xerr=d.loc[e, f"sd_{q}"], fmt=st["marker"], ms=4, color=st["color"], mec="white", mew=0.4, lw=0.7, zorder=3)
            ax.plot([d.loc["truth", f"mean_{q}"]] * 2, [y - 0.38, y + 0.38], color="#111111", lw=1.6, zorder=4)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{NAMES[p]}  ({a},{b})" for p, a, b in rows][::-1])
        ax.set_xlabel(ttl); ax.set_xlim(-0.08, 2.45 if q == "R" else 1.35)
    hs = [Line2D([], [], color="#111111", lw=1.6, label="ground truth")] + [Line2D([], [], color=EST[e]["color"], marker=EST[e]["marker"], lw=0, ms=4.5, label=EST[e]["label"]) for e in ("gaussian_copula", "ksg", "plugin")]
    axes[0].set_title("Synergy at the stated lag pair"); axes[1].set_title("Redundancy at the stated lag pair")
    letter(axes[0], "a", dx=-0.02); letter(axes[1], "b", dx=-0.02)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.5)
    fig.legend(handles=hs, loc="lower center", ncol=4, columnspacing=1.6)
    return fig, save(fig, "fig_suite_truth_vs_estimators")


def fig_benchmark():
    B = R_("step2_benchmark_long.csv")
    procs = [("ar1_0.9", "AR(1), coefficient 0.9"), ("ar2_mild", "AR(2), coefficients (0.5, 0.3)"), ("ar2_osc", "AR(2) oscillator")]
    ests = ["gaussian_copula", "ksg", "binned4", "binned4_mm", "binned8_mm"]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), sharex=True)
    for r, q in enumerate(["S", "total"]):
        for c, (p, name) in enumerate(procs):
            ax = axes[r, c]; ax.axhline(0, color="#999999", lw=0.7)
            for e in ests:
                d = B[(B.process == p) & (B.quantity == q) & (B.estimator == e)].sort_values("n_samples"); st = EST[e]
                ax.errorbar(d.n_samples, d.bias, yerr=d.sd, color=st["color"], marker=st["marker"], ms=3, lw=1.0, elinewidth=0.5,
                            ls="--" if e == "binned4" else "-", mec="white", mew=0.3)
            ax.set_xscale("log"); ax.set_xticks([250, 1000, 4000, 16000]); ax.set_xticklabels(["250", "1k", "4k", "16k"]); ax.minorticks_off()
            tr = B[(B.process == p) & (B.quantity == q)].truth.iloc[0]
            ax.text(0.97, 0.05 if c < 2 else 0.45, f"true value {tr:.2f} bits", transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="#555555")
            if r == 0:
                ax.set_title(name)
            if r == 1:
                ax.set_xlabel("samples N")
        axes[r, 0].set_ylabel(("synergy S" if q == "S" else "total information") + "\nbias (bits)")
    hs = [Line2D([], [], color=EST[e]["color"], marker=EST[e]["marker"], ms=4, lw=1.0, ls="--" if e == "binned4" else "-", label=EST[e]["label"]) for e in ests]
    for ax, s in zip(axes.ravel(), "abcdef"):
        letter(ax, s, dx=-0.2)
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=1.2, h_pad=1.5)
    fig.legend(handles=hs, loc="lower center", ncol=3, columnspacing=1.6)
    return fig, save(fig, "fig_T7_estimator_benchmark")


def fig_v1():
    V = R_("step2_v1config_null.csv"); phis = [0.0, 0.5, 0.9, 0.99, 0.999]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), sharey=True)
    for ax, n in zip(axes, (256, 7680)):
        for q in ("R", "S"):
            d = V[(V.n_samples == n) & (V.quantity == q)]
            b = d[d.estimator == "binned6"].set_index("phi").loc[phis]; g = d[d.estimator == "gaussian_copula"].set_index("phi").loc[phis]
            ax.errorbar(range(5), b["mean"], yerr=b["sd"], color=COL[q], marker="o", ms=4, lw=1.3, elinewidth=0.6, mec="white", mew=0.4)
            ax.plot(range(5), g["mean"], color=COL[q], marker="s", ms=3.5, lw=0.9, ls=":", mfc="white")
        ax.set_yscale("log"); ax.set_ylim(1e-5, 3); ax.set_xticks(range(5)); ax.set_xticklabels(["0", "0.5", "0.9", "0.99", "0.999"])
        ax.set_xlabel("AR(1) coefficient of the three independent series")
        ax.set_title(f"N = {n} samples" + (" (1 s at 256 Hz)" if n == 256 else " (30 s at 256 Hz)"))
    axes[0].set_ylabel("estimate when the true value is 0 (bits)")
    hs = [Line2D([], [], color=COL["S"], marker="o", ms=4, lw=1.3, label="synergy S, plug-in, 6 bins (v1)"), Line2D([], [], color=COL["R"], marker="o", ms=4, lw=1.3, label="redundancy R, plug-in, 6 bins (v1)"),
          Line2D([], [], color=COL["S"], marker="s", mfc="white", ms=3.5, lw=0.9, ls=":", label="synergy S, Gaussian copula"), Line2D([], [], color=COL["R"], marker="s", mfc="white", ms=3.5, lw=0.9, ls=":", label="redundancy R, Gaussian copula")]
    letter(axes[0], "a", dx=-0.14); letter(axes[1], "b", dx=-0.08)
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=1.5)
    fig.legend(handles=hs, loc="lower center", ncol=2, columnspacing=1.6)
    return fig, save(fig, "fig_v1_bias_mechanism")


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
                M[ix[b], ix[a]] = v
            im = ax.imshow(M, origin="lower", cmap="Oranges", vmin=0, vmax=vmax, aspect="equal")
            tk = [i for i, l in enumerate(lags) if l in (1, 4, 8, 12, 20)] if n > 8 else [0, 2, 4, 6]
            ax.set_xticks(tk); ax.set_xticklabels([lags[i] for i in tk]); ax.set_yticks(tk); ax.set_yticklabels([lags[i] for i in tk])
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if r == 0:
                ax.set_title(name, fontsize=7)
            else:
                ax.set_xlabel(r"near lag $\ell_1$")
            if c == 0:
                ax.set_ylabel(("ground truth" if r == 0 else "estimate") + "\n" + r"far lag $\ell_2$")
        cb = fig.colorbar(im, ax=axes[:, c], location="bottom", shrink=0.85, pad=0.03); cb.set_label("synergy S (bits)")
    return fig, save(fig, "fig_suite_synergy_maps")


if __name__ == "__main__":
    F3.style()
    for f in (fig_suite, fig_benchmark, fig_v1, fig_maps):
        fig, path = f(); print(path); plt.close(fig)
