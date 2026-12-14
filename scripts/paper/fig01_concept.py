"""Figure 1 (concept) of the temporal PID paper. Run from the repo root: python scripts/paper/fig01_concept.py"""
import os, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
import tpid
from tpid import theory
plt.rcParams.update({"font.size": 7, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6})
C = dict(R="#3B6FB6", U="#7A7A7A", U2="#B0B0B0", S="#D1603D", T="#222222")
a = theory.ar2_from_oscillation(20, 0.95); rng = np.random.default_rng(3)
x = tpid.ar_simulate(a, 1.0, 400, rng); x = x / x.std()
lags = list(range(1, 31)); res = tpid.tpid_from_acf(theory.ar_acf(a, 40), lags)
l1e, l2e = 3, 8
j = [i for i, (p, q) in enumerate(zip(res["l1"], res["l2"])) if (p, q) == (l1e, l2e)][0]
ex = {k: float(res[k][j]) for k in ("R", "U1", "U2", "S", "total")}
names = [("R", "redundancy $R$\n(either lag)", C["R"]), ("U1", "unique $U_1$\n(near lag only)", C["U"]), ("U2", "unique $U_2$\n(far lag only)", C["U2"]), ("S", "synergy $S$\n(both lags jointly)", C["S"])]
def tri(vals):
    M = np.full((len(lags), len(lags)), np.nan)
    for v, p, q in zip(vals, res["l1"], res["l2"]): M[p - 1, q - 1] = v
    return M
fig = plt.figure(figsize=(7.2, 4.4))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.3], hspace=0.55, wspace=0.42, left=0.07, right=0.975, top=0.93, bottom=0.10)
ax = fig.add_subplot(gs[0, :2]); t0, t1, tt = 120, 190, 172
ax.plot(np.arange(t0, t1), x[t0:t1], color="#9A9A9A", lw=1.0, zorder=1)
for tpos, col, lab, xy in ((tt, C["T"], "present $X_t$", (tt + 4, -2.05)), (tt - l1e, "#555555", r"near lag $X_{t-\ell_1}$", (tt + 1.5, 1.55)), (tt - l2e, "#555555", r"far lag $X_{t-\ell_2}$", (tt - l2e - 17, 2.95))):
    ax.scatter([tpos], [x[tpos]], s=34, color=col, zorder=3, edgecolor="white", lw=0.6)
    ax.annotate(lab, (tpos, x[tpos]), xytext=xy, fontsize=7, color=col, va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color=col, shrinkB=3))
ax.set_xlabel("time (samples)"); ax.set_ylabel("signal (z)"); ax.set_title("Two past samples of a signal as sources, its present as target", loc="left")
ax.set_xlim(t0, t1 + 6); ax.set_ylim(-2.6, 3.5); ax.text(-0.17, 1.05, "a", transform=ax.transAxes, fontsize=10, fontweight="bold")
ax = fig.add_subplot(gs[0, 2]); ypos = np.arange(len(names))[::-1]
for y_, (k, lab, col) in zip(ypos, names):
    v = ex[k]; ax.barh(y_, v, color=col, height=0.62)
    if v < 1e-6: ax.plot([0.004], [y_], marker="|", color=col, ms=9, mew=2)
    ax.text(max(v, 0) + 0.03, y_, f"{v:.2f}", va="center", fontsize=6)
ax.set_yticks(ypos); ax.set_yticklabels([n[1] for n in names], fontsize=6.5); ax.set_xlabel("information about $X_t$ (bits)"); ax.set_xlim(0, 0.64)
ax.set_title("Four ways the past informs the present", loc="left"); ax.text(-0.18, 1.05, "b", transform=ax.transAxes, fontsize=10, fontweight="bold")
for col_i, (k, title, cmap) in enumerate((("total", "Total information", "Greys"), ("R", "Redundancy $R$", "Blues"), ("S", "Synergy $S$", "Oranges"))):
    ax = fig.add_subplot(gs[1, col_i]); im = ax.imshow(tri(res[k]), origin="lower", cmap=cmap, extent=[0.5, 30.5, 0.5, 30.5], vmin=0, aspect="equal")
    ax.set_xlabel(r"far lag $\ell_2$ (samples)"); ax.set_title(title, loc="left"); ax.set_xticks([1, 10, 20, 30]); ax.set_yticks([1, 10, 20, 30])
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label("bits", fontsize=6); cb.ax.tick_params(labelsize=6)
    if col_i == 0:
        ax.set_ylabel(r"near lag $\ell_1$ (samples)"); ax.scatter([l2e], [l1e], s=22, facecolor="none", edgecolor=C["S"], lw=1.0)
        ax.annotate("pair in b", (l2e, l1e), xytext=(l2e - 4, l1e + 15), fontsize=6, color=C["S"], arrowprops=dict(arrowstyle="-", lw=0.5, color=C["S"]))
        ax.text(-0.18, 1.05, "c", transform=ax.transAxes, fontsize=10, fontweight="bold")
out = os.path.join(REPO, "paper", "figures"); os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "fig01_concept.png"), dpi=300, bbox_inches="tight", pad_inches=0.05); fig.savefig(os.path.join(out, "fig01_concept.pdf"), bbox_inches="tight", pad_inches=0.05)
