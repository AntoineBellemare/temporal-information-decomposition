"""Figures of the v2 sleep analysis (PNG 300 dpi + PDF) from the CSV tables in results/paper_v2/sleep/.

Colour convention shared across the paper: redundancy R blue, unique information grey, synergy S orange, total
near-black; sleep stages Wake/N1/N2/N3/REM as in STAGE_COL. Lags are shown in ms (256 Hz sampling).
Set STYLE_HOOK to a callable (e.g. the figure-style helper) to apply a house style before plotting.
"""
import os, sys, numpy as np, pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleep_v2_common as C

OUT = C.OUT
FIG = os.path.join(OUT, "figures")
ATOM_COL = dict(R="#3B6FB6", U1="#7A7A7A", U2="#B0B0B0", S="#D1603D", total="#222222")
STAGE_COL = dict(Wake="#E0A030", N1="#9CC3E6", N2="#5B8FC9", N3="#1F3A6E", REM="#8E4EA8")
LAGS = C.LAGS_PRIMARY
MS = {1: "4", 2: "8", 4: "16", 8: "31", 16: "62", 32: "125", 64: "250", 128: "500", 256: "1000", 512: "2000"}
ADJ = [(1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128)]
STYLE_HOOK = None
BASE, SMALL, TICK = 8, 7, 6


def style():
    if STYLE_HOOK is not None:
        STYLE_HOOK()
    mpl.rcParams.update({"font.size": BASE, "axes.titlesize": BASE, "axes.labelsize": BASE, "legend.fontsize": SMALL,
                         "xtick.labelsize": TICK, "ytick.labelsize": TICK, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42,
                         "figure.dpi": 100})


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300); fig.savefig(os.path.join(FIG, name + ".pdf"))
    plt.close(fig)
    return os.path.join(FIG, name + ".png")


def letter(ax, s):
    ax.text(-0.02, 1.06, s, transform=ax.transAxes, fontsize=BASE + 2, fontweight="bold", ha="right", va="bottom")


def grid_matrix(df, value, lags=LAGS):
    M = np.full((len(lags), len(lags)), np.nan)
    for _, r in df.iterrows():
        if r.l1 in lags and r.l2 in lags:
            M[lags.index(int(r.l1)), lags.index(int(r.l2))] = r[value]
    return M


def draw_grid(ax, M, lags=LAGS, annot=None, fmt="{:.2f}", mark=None, annot_size=TICK - 1, **kw):
    """Upper-triangular lag-pair map: rows = near lag, columns = far lag."""
    n = len(lags)
    im = ax.imshow(np.ma.masked_invalid(M[:, 1:][:-1]), aspect="equal", **kw)       # rows l1 = lags[:-1], cols l2 = lags[1:]
    ax.set_xticks(range(n - 1)); ax.set_xticklabels([MS[l] for l in lags[1:]])
    ax.set_yticks(range(n - 1)); ax.set_yticklabels([MS[l] for l in lags[:-1]])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    sub = M[:, 1:][:-1]
    for i in range(n - 1):
        for j in range(n - 1):
            if not np.isfinite(sub[i, j]):
                continue
            if annot is not None:
                a = annot[:, 1:][:-1][i, j]
                rgba = im.cmap(im.norm(sub[i, j])); lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                ax.text(j, i, fmt.format(a), ha="center", va="center", fontsize=annot_size, color="white" if lum < 0.5 else "black")
            if mark is not None and mark[:, 1:][:-1][i, j]:
                ax.plot(j, i - 0.33, marker=".", ms=2.5, color="k", mec="w", mew=0.3)
    return im


# ---------------------------------------------------------------------------------------------------- Fig 1
def fig01_screening():
    style()
    scr = pd.read_csv(os.path.join(OUT, "screening_table.csv"))
    S = pd.read_csv(os.path.join(OUT, "tpid_stage_summary.csv")); U = pd.read_csv(os.path.join(OUT, "tpid_stage_summary_unscreened.csv"))
    t = scr.groupby(["subject", "channel"], sort=False)[["n_scored", "n_kept"]].sum()
    P = (100 * t.n_kept / t.n_scored).unstack("channel").loc[C.SUBJECTS, [c.replace("PSG_", "") for c in C.CHANNELS]]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.3), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.45))
    ax = axs[0]
    im = ax.imshow(P.values, cmap="viridis", vmin=0, vmax=100, aspect="auto")
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            v = P.values[i, j]; ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=TICK, color="white" if v < 60 else "black")
    ax.set_xticks(range(6)); ax.set_xticklabels(P.columns); ax.set_yticks(range(10)); ax.set_yticklabels([s.replace("sub-", "S") for s in P.index])
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0); ax.set_title("Scored epochs kept by the artefact screen (%)"); ax.set_xlabel("EEG channel"); ax.set_ylabel("Subject")
    letter(ax, "a")
    ax = axs[1]
    k = ["subject", "channel", "stage"]
    a = U[(U.l1 == 1) & (U.l2 == 2)][k + ["floor_total"]].merge(S[(S.l1 == 1) & (S.l2 == 2)][k + ["floor_total"]], on=k, suffixes=("_uns", "_scr")).dropna()
    for st in C.STAGE_ORDER:
        d = a[a.stage == st]; ax.scatter(d.floor_total_uns, d.floor_total_scr, s=9, color=STAGE_COL[st], label=st, alpha=0.9, lw=0)
    lim = [1e-3, 2.0]; ax.plot(lim, lim, color="0.6", lw=0.6, zorder=0)
    ax.axhline(0.03, color="0.3", lw=0.6, ls="--"); ax.text(1.8, 0.034, "0.03 bits", ha="right", va="bottom", fontsize=SMALL, color="0.3")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(1e-3, 0.2)
    ax.set_xlabel("No-dependence floor, all scored epochs (bits)"); ax.set_ylabel("No-dependence floor, kept epochs (bits)")
    ax.set_title("Screening removes the inflated floors"); ax.legend(loc="upper left", ncol=1, handletextpad=0.2, borderaxespad=0.2)
    letter(ax, "b")
    return save(fig, "sleep_fig01_screening"), dict(n_cells=len(a), max_scr=float(a.floor_total_scr.max()), max_uns=float(a.floor_total_uns.max()))


# ---------------------------------------------------------------------------------------------------- Fig 2
def fig02_signal_to_floor(channel="C3"):
    style()
    S = pd.read_csv(os.path.join(OUT, "tpid_stage_summary.csv")); S = S[S.channel == channel]
    lags = C.LAGS_ALL
    g = S.groupby(["l1", "l2", "stage"])[["sfr_total", "sfr_R", "sfr_S"]].median().reset_index().groupby(["l1", "l2"])[["sfr_total", "sfr_R", "sfr_S"]].min().reset_index()
    g.to_csv(os.path.join(OUT, "signal_to_floor_C3.csv"), index=False)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.25))
    names = {"sfr_total": "Total information", "sfr_R": "Redundancy R", "sfr_S": "Synergy S"}
    norm = LogNorm(vmin=1, vmax=1000)
    for ax, (col, nm), lt in zip(axs, names.items(), "abc"):
        M = np.clip(grid_matrix(g, col, lags), 1, 1000); A = grid_matrix(g, col, lags)
        im = draw_grid(ax, M, lags, annot=A, fmt="{:.0f}", cmap="viridis", norm=norm, annot_size=TICK - 1.5)
        ax.axhline(6.5, color="w", lw=1.5); ax.axvline(6.5, color="w", lw=1.5)
        ax.set_title(nm); ax.set_xlabel("Far lag (ms)"); letter(ax, lt)
        if ax is axs[0]: ax.set_ylabel("Near lag (ms)")
        ax.tick_params(axis="x", labelrotation=45)
    cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02); cb.set_label("Signal-to-floor ratio (min over stages)")
    cb.set_ticks([1, 10, 100, 1000]); cb.set_ticklabels(["1", "10", "100", "1000"])
    return save(fig, "sleep_fig02_signal_to_floor"), g


# ---------------------------------------------------------------------------------------------------- Fig 3
def fig03_filter():
    style()
    e = pd.read_csv(os.path.join(OUT, "filter_whitenoise_share.csv")); r = pd.read_csv(os.path.join(OUT, "filter_band_sensitivity_ratios.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw=dict(wspace=0.35))
    x = np.arange(len(ADJ)); labs = [f"{MS[a]}, {MS[b]}" for a, b in ADJ]
    ax = axs[0]
    for st in C.STAGE_ORDER:
        y = [100 * e[(e.l1 == a) & (e.l2 == b) & (e.stage == st)].wn_share_total.iloc[0] for a, b in ADJ]
        ax.plot(x, y, marker="o", ms=3, lw=1, color=STAGE_COL[st], label=st)
    ax.set_yscale("log"); ax.set_yticks([0.1, 1, 10, 100]); ax.set_yticklabels(["0.1", "1", "10", "100"])
    ax.set_xticks(x); ax.set_xticklabels(labs, rotation=45, ha="right"); ax.set_xlabel("Lag pair (ms)")
    ax.set_ylabel("Filtered white noise / EEG,\ntotal information (%)"); ax.set_title("Filter-created information is confined to 4-8 ms"); ax.legend(ncol=2, loc="upper right")
    letter(ax, "a")
    ax = axs[1]
    for band, ls in (("0.5-45", "-"), ("0.5-100", "--")):
        for st in ("Wake", "N3"):
            d = r[(r.band == band) & (r.measure == "total") & (r.stage == st)]
            y = [d[(d.l1 == a) & (d.l2 == b)].ratio.iloc[0] for a, b in ADJ]
            ax.plot(x, y, marker="o", ms=3, lw=1, ls=ls, color=STAGE_COL[st], label=f"{st}, {band} Hz")
    ax.axhline(1, color="0.5", lw=0.6); ax.set_xticks(x); ax.set_xticklabels(labs, rotation=45, ha="right"); ax.set_xlabel("Lag pair (ms)")
    ax.set_ylabel("Total information relative\nto the 0.5-60 Hz band"); ax.set_title("The low-pass cut-off matters in Wake, not in N3"); ax.legend(loc="lower right")
    letter(ax, "b")
    return save(fig, "sleep_fig03_filter")


# ---------------------------------------------------------------------------------------------------- Fig 4
def fig04_atoms_by_stage(channel="C3"):
    style()
    S = pd.read_csv(os.path.join(OUT, "tpid_stage_summary.csv")); S = S[(S.channel == channel)]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.5), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.08))
    x = np.arange(len(ADJ)); labs = [f"{MS[a]}, {MS[b]}" for a, b in ADJ]
    for ax, (m, nm), lt in zip(axs, (("total", "Total information"), ("R", "Redundancy R"), ("U1", "Unique, near lag U1"), ("S", "Synergy S")), "abcd"):
        for st in C.STAGE_ORDER:
            q = np.array([S[(S.l1 == a) & (S.l2 == b) & (S.stage == st)][f"{m}_mean"].quantile([0.25, 0.5, 0.75]).values for a, b in ADJ])
            q = np.clip(q, 1e-3, None)                      # display floor: U1 is exactly 0 when the far lag is the more informative one
            ax.plot(x, q[:, 1], marker="o", ms=2.5, lw=1, color=STAGE_COL[st], label=st)
            ax.fill_between(x, q[:, 0], q[:, 2], color=STAGE_COL[st], alpha=0.15, lw=0)
        ax.set_yscale("log"); ax.set_title(nm, color=ATOM_COL.get(m, "k")); ax.set_xticks(x); ax.set_xticklabels(labs, rotation=60, ha="right")
        ax.set_xlabel("Lag pair (ms)"); letter(ax, lt)
    axs[0].set_ylabel("Information (bits)"); axs[0].set_ylim(1e-3, 8); axs[0].legend(loc="lower left", ncol=1, handlelength=1.2)
    return save(fig, "sleep_fig04_atoms_by_stage")


# ---------------------------------------------------------------------------------------------------- Fig 5
def fig05_total_vs_lzc(channel="PSG_C3"):
    style()
    import sleep_v2_04b_s2_s3 as P4b
    rows = []
    for sub in C.SUBJECTS:
        d = P4b.load_c3(sub, channel)
        for k, nm in C.STAGES.items():
            m = d["stage"] == k
            if m.sum() >= 5:
                rows.append(dict(subject=sub, stage=nm, n_epochs=int(m.sum()), lzc=float(np.nanmean(d["lzc"][m])), pred_info=float(np.nanmean(d["ml8_pred_info"][m])),
                                 entropy_rate=float(np.nanmean(d["entropy_rate"][m]))))
    T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, "s2_stage_means_total_lzc.csv"), index=False)
    As = pd.read_csv(os.path.join(OUT, "s2_total_vs_complexity_summary.csv")); Bs = pd.read_csv(os.path.join(OUT, "s2_atoms_vs_total_summary.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw=dict(wspace=0.35))
    ax = axs[0]
    for sub, g in T.groupby("subject"):
        g = g.set_index("stage").reindex(C.STAGE_ORDER).dropna(); ax.plot(g.lzc, g.pred_info, color="0.8", lw=0.5, zorder=1)
    for st in C.STAGE_ORDER:
        g = T[T.stage == st]; ax.scatter(g.lzc, g.pred_info, s=14, color=STAGE_COL[st], label=st, zorder=2, lw=0)
    r = As[(As.x == "ml8_pred_info") & (As.y == "lzc")].iloc[0]
    ax.text(0.97, 0.95, f"within-subject Spearman $\\rho$\nmedian {r.rho_pooled_median:.2f} (range {r.rho_pooled_min:.2f} to {r.rho_pooled_max:.2f})",
            transform=ax.transAxes, ha="right", va="top", fontsize=SMALL)
    ax.set_xlabel("Lempel-Ziv complexity (normalised)"); ax.set_ylabel("Predictive information, 8 lags (bits)")
    ax.set_title("Total information falls as complexity rises"); ax.legend(loc="lower left", ncol=1, handletextpad=0.2); letter(ax, "a")
    ax = axs[1]; x = np.arange(len(ADJ)); labs = [f"{MS[a]}, {MS[b]}" for a, b in ADJ]
    for atom, nm in (("R", "redundancy R"), ("U1", "unique U1"), ("S", "synergy S")):
        y = np.array([Bs[(Bs.atom == atom) & (Bs.l1 == a) & (Bs.l2 == b)][["rho_pooled_median", "rho_pooled_min", "rho_pooled_max"]].iloc[0].values for a, b in ADJ], float)
        ax.plot(x, y[:, 0], marker="o", ms=3, lw=1, color=ATOM_COL[atom], label=nm); ax.fill_between(x, y[:, 1], y[:, 2], color=ATOM_COL[atom], alpha=0.15, lw=0)
    ax.axhline(0, color="0.5", lw=0.6); ax.set_ylim(-0.6, 1.05); ax.set_xticks(x); ax.set_xticklabels(labs, rotation=45, ha="right")
    ax.set_xlabel("Lag pair (ms)"); ax.set_ylabel("Within-subject Spearman $\\rho$\nof atom with total information")
    ax.set_title("Raw atoms rise with total at most lag pairs"); ax.legend(loc="lower left"); letter(ax, "b")
    return save(fig, "sleep_fig05_total_vs_lzc"), T
