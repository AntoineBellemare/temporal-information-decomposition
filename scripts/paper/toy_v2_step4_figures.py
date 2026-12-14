"""Toy v2, step 4 (figures): families separating temporal PID from standard metrics."""
import os, sys
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import SymLogNorm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy_v2_common as C
import toy_v2_step3_figures as F3

FIG = F3.FIG; COL = F3.COL; R_ = F3.R_; letter = F3.letter; save = F3.save
STD = "#5A5A5A"


def fig_ar1_matched():
    S = R_("step4_families_summary.csv"); MP = R_("step4_matched_params.csv")
    fig = plt.figure(figsize=(7.2, 5.2)); gs = fig.add_gridspec(2, 20, hspace=0.62, wspace=0.0)
    d = S[S.family == "i_ar1"].sort_values("x")
    panels = [("mean_tau_e_ms", "sd_tau_e_ms", "autocorrelation\ntime (ms)", True), ("mean_lzc", "sd_lzc", "Lempel-Ziv\ncomplexity", False),
              ("mean_exponent", "sd_exponent", "aperiodic\nexponent", False), ("mean_pred_info_ar", "sd_pred_info_ar", "predictive\ninformation (bits)", False)]
    xs = np.arange(len(d))
    for i, (m, sd, lab, logy) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i * 4: i * 4 + 3])
        ax.errorbar(xs, d[m], yerr=d[sd], color=STD, marker="o", ms=3, lw=1.1, elinewidth=0.5)
        ax.set_title(lab, fontsize=7); ax.set_xticks(xs[::2]); ax.set_xticklabels([f"{v:g}" for v in d.x.values[::2]], rotation=45)
        if logy:
            ax.set_yscale("log")
        if i == 0:
            letter(ax, "a", dx=-0.45, dy=1.2)
    ax = fig.add_subplot(gs[0, 16:20])
    ax.errorbar(xs, d.mean_gc_total_1_2, yerr=d.sd_gc_total_1_2, color=COL["total"], marker="o", ms=3, lw=1.1, elinewidth=0.5, label="total")
    ax.errorbar(xs, d.mean_gc_R_1_2, yerr=d.sd_gc_R_1_2, color=COL["R"], marker="o", ms=3, lw=1.1, elinewidth=0.5, label="redundancy R")
    ax.errorbar(xs, d.mean_gc_S_1_2, yerr=d.sd_gc_S_1_2, color=COL["S"], marker="o", ms=3, lw=1.1, elinewidth=0.5, label="synergy S")
    ax.set_title("tPID atoms (bits),\nlags (1,2)", fontsize=7); ax.set_ylim(-0.1, 4.2); ax.set_xticks(xs[::2]); ax.set_xticklabels([f"{v:g}" for v in d.x.values[::2]], rotation=45)
    ax.legend(loc="upper left", handlelength=1.0, fontsize=6, borderaxespad=0.1, labelspacing=0.2)
    fig.text(0.5, 0.515, "AR(1) coefficient", ha="center", fontsize=8)
    sets = [("ii_a_match_acf1", "mean_acf_lag1", "lag-1 autocorrelation"), ("ii_b_match_predinfo", "mean_pred_info_ar", "predictive information"),
            ("ii_c_match_tau_e", "mean_tau_e_ms", "autocorrelation time"), ("ii_d_match_lzc", "mean_lzc", "Lempel-Ziv complexity")]
    for i, (fam, m, lab) in enumerate(sets):
        ax = fig.add_subplot(gs[1, i * 5: i * 5 + 4])
        d = S[S.family == fam].sort_values("x"); ref = float(d[d.x == 0.0][m].iloc[0])
        th = MP[MP.set == fam].sort_values("a2")
        ax.plot(d.x, d[m] / ref, color=STD, marker="s", ms=3, lw=1.1)
        ax.plot(th.a2, th.theory_Sfrac_1_2, color=COL["S"], lw=1.2)
        ax.errorbar(d.x, d.mean_gc_Sfrac_1_2, yerr=d.sd_gc_Sfrac_1_2, color=COL["S"], fmt="o", ms=3.2, elinewidth=0.5, mec="white", mew=0.3)
        ax.set_ylim(-0.05, 1.15); ax.set_title(f"matched:\n{lab}", fontsize=7); ax.set_xlabel(r"AR(2) coefficient $a_2$")
        ax.set_xticks(sorted(d.x.unique())[::1]); ax.tick_params(axis="x", labelrotation=45)
        if i == 0:
            ax.set_ylabel("value"); letter(ax, "b", dx=-0.32, dy=1.16)
        else:
            ax.set_yticklabels([])
    hs = [Line2D([], [], color=STD, marker="s", ms=3.5, lw=1.1, label="matched metric, relative to the AR(1) reference"),
          Line2D([], [], color=COL["S"], marker="o", ms=3.5, lw=1.2, label="synergy fraction S/(S+R), lags (1,2): closed form (line), simulation (points)")]
    fig.legend(handles=hs, loc="lower center", ncol=1, bbox_to_anchor=(0.5, -0.075))
    return fig, save(fig, "fig_step4_ar1_and_matched_sets")


def fig_spectral():
    S = R_("step4_families_summary.csv")
    fams = [("iii_powerlaw", r"1/f$^\beta$ noise", r"aperiodic exponent $\beta$"), ("iv_a_osc_power", r"10-Hz oscillation + 1/f$^{1.5}$", "oscillatory power fraction"),
            ("iv_b_osc_exponent", r"10-Hz oscillation (20%) + 1/f$^\beta$", r"aperiodic exponent $\beta$")]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex="col")
    pairs = [((1, 2), "o", 1.0, "lags 4, 8 ms"), ((5, 10), "s", 0.7, "lags 20, 40 ms"), ((10, 20), "^", 0.45, "lags 40, 80 ms")]
    for c, (fam, ttl, xl) in enumerate(fams):
        d = S[S.family == fam].sort_values("x")
        ax = axes[0, c]
        ax.errorbar(d.x, d.mean_exponent, yerr=d.sd_exponent, color=STD, marker="o", ms=3, lw=1.1, elinewidth=0.5, label="fitted aperiodic exponent")
        ax2 = ax.twinx(); ax2.errorbar(d.x, d.mean_rel_alpha, yerr=d.sd_rel_alpha, color="#1B8A7A", marker="D", ms=3, lw=1.1, elinewidth=0.5)
        ax2.set_ylim(0, 0.62); ax2.spines["right"].set_visible(True); ax2.spines["right"].set_color("#1B8A7A"); ax2.tick_params(axis="y", colors="#1B8A7A")
        ax.set_ylim(-0.1, 3.2); ax.set_title(ttl)
        if c == 0:
            ax.set_ylabel("fitted aperiodic exponent")
        else:
            ax.set_yticklabels([])
        if c == 2:
            ax2.set_ylabel("relative alpha power (8-13 Hz)", color="#1B8A7A")
        else:
            ax2.set_yticklabels([])
        ax = axes[1, c]
        for (l1, l2), mk, al, lab in pairs:
            ok = d[f"theory_Sfrac_{l1}_{l2}"].notna() & d[f"mean_gc_Sfrac_{l1}_{l2}"].notna()   # S/(S+R) undefined at the estimator floor
            ax.plot(d.x[ok], d[f"theory_Sfrac_{l1}_{l2}"][ok], color=COL["S"], alpha=al, lw=1.1)
            ax.errorbar(d.x[ok], d[f"mean_gc_Sfrac_{l1}_{l2}"][ok], yerr=d[f"sd_gc_Sfrac_{l1}_{l2}"][ok], color=COL["S"], alpha=al, fmt=mk, ms=3.5, elinewidth=0.5, mec="white", mew=0.3)
        ax.set_ylim(-0.04, 1.04); ax.set_xlabel(xl)
        if c == 0:
            ax.set_ylabel("synergy fraction S/(S+R)")
        else:
            ax.set_yticklabels([])
    hs = [Line2D([], [], color=COL["S"], alpha=al, marker=mk, ms=4, lw=1.1, label=lab) for (_, mk, al, lab) in pairs]
    axes[1, 0].legend(handles=hs, loc="upper center", handlelength=1.6)
    for ax, s in zip(axes.ravel(), "abcdef"):
        letter(ax, s, dx=-0.16)
    fig.tight_layout(w_pad=0.6, h_pad=1.2)
    return fig, save(fig, "fig_step4_spectral_families")


def fig_matched_spectrum():
    T = R_("step4_matched_spectrum_tests.csv")
    rows = [("rel_delta", "relative delta power"), ("rel_alpha", "relative alpha power"), ("rel_gamma", "relative gamma power"), ("exponent", "aperiodic exponent"),
            ("tau_e_ms", "autocorrelation time"), ("pred_info_ar", "linear predictive information"), ("gc_total_1_2", "tPID total, Gaussian copula"),
            ("gc_S_1_2", "tPID synergy S, Gaussian copula"), ("lzc", "Lempel-Ziv complexity"), ("ksg_total_1_2", "tPID total, KSG"), ("ksg_R_1_2", "tPID redundancy R, KSG"),
            ("ksg_S_1_2", "tPID synergy S, KSG"), ("ksg_pred3", "predictive information (3 lags), KSG")]
    cols = [("ar2_cubed", "AR(2) cubed"), ("sine", "noisy\nsinusoid"), ("logistic", "logistic"), ("logistic_noise", "logistic\n+ noise"), ("henon", "Henon"), ("henon_noise", "Henon\n+ noise"), ("xgv", "XOR-gated\nvariance")]
    M = np.array([[float(T[(T.process == p) & (T.measure == m)].cohen_dz.iloc[0]) for p, _ in cols] for m, _ in rows])
    P = np.array([[float(T[(T.process == p) & (T.measure == m)].p_holm_within_process.iloc[0]) for p, _ in cols] for m, _ in rows])
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    im = ax.imshow(M, cmap="RdBu_r", norm=SymLogNorm(linthresh=1.0, vmin=-400, vmax=400, base=10), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]; txt = f"{v:.0f}" if abs(v) >= 10 else f"{v:.1f}"
            ax.text(j, i, txt + ("*" if P[i, j] < 0.05 else ""), ha="center", va="center", fontsize=6, color="white" if abs(v) > 20 else "#222222")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([c[1] for c in cols]); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows])
    ax.axhline(7.5, color="#222222", lw=0.8)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.set_label("data minus spectrum-matched surrogate,\nstandardised paired difference (Cohen's d$_z$)")
    cb.set_ticks([-100, -10, -1, 0, 1, 10, 100]); cb.set_ticklabels(["-100", "-10", "-1", "0", "1", "10", "100"])
    ax.set_title("Data versus spectrum-matched surrogate, 20 realisations per process (* Holm-corrected p < 0.05)")
    fig.tight_layout()
    return fig, save(fig, "fig_step4_matched_spectrum")


if __name__ == "__main__":
    F3.style()
    for f in (fig_ar1_matched, fig_spectral, fig_matched_spectrum):
        fig, path = f(); print(path); plt.close(fig)
