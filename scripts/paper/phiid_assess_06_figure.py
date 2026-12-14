"""PhiID assessment, step 6: figure of the report and identity checks between aggregate metrics.

Figure (results/paper_v2/phiid/figures/phiid_assessment_fig1.png):
  a  atoms of the AR(2) oscillator against the embedding delay (theory_tau_scans.csv)
  b  fraction of admissible autocorrelation triples at which each atom is negative (theory_sign.csv)
  c  lagged correlation between the Causal-density series at the shortest and longest delay on channel T3, with the
     windows of the original script and with windows sharing a centre (recomputed here with phiid_tii_01_tests)
  d  mean temporal integration index of the EEG and the 5-95 % range of the surrogates (tii/tii_surrogates.csv)
Identity checks on 50,000 random admissible triples (lead_identity_checks.csv): Causal_density against the two-lag
temporal PID, the whole-minus-sum form of Integrated_information, upward = downward causation, erasure = spreading.
Output folder: results/paper_v2/phiid, or the folder named by the environment variable TPID_OUT.
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phiid_assess_common as PC
import phiid_tii_01_tests as TI
from sleep_v2_10_figures import style, letter

OUTD = os.environ.get("TPID_OUT") or PC.OUT
R_ = lambda *f: pd.read_csv(os.path.join(PC.OUT, *f))


def identity_checks(n=50000, seed=0):
    rng = np.random.default_rng(seed); abc = rng.uniform(-1, 1, (200000, 3))
    abc = abc[PC.admissible(abc[:, 0], abc[:, 1], abc[:, 2], margin=1e-3)][:n]
    at = PC.atoms_from_acf(abc[:, 0], abc[:, 1], abc[:, 2]); tp = PC.tpid_three_pairs(abc[:, 0], abc[:, 1], abc[:, 2])
    mi = PC.mis_closed_form(abc[:, 0], abc[:, 1], abc[:, 2])
    cd = at["xtr"] + at["ytr"] + at["sty"] + 2 * at["str"] + at["xty"] + at["ytx"] + at["stx"]
    wms = sum(at[k] for k in ("rts", "xts", "sts", "sty", "str", "yts", "ytx", "stx", "xty")) - at["rtr"]
    mx = lambda v: float(np.max(np.abs(v)))
    rows = [
        dict(check="Causal_density (2x str) == [U_far+S](2tau,3tau) + [U_near+S](tau,2tau)", max_abs_diff_bits=mx(cd - (tp["p23_U2"] + tp["p23_S"] + tp["p12_U1"] + tp["p12_S"]))),
        dict(check="Integrated_information (script) == I(past pair; future pair) - I(x_t; x_t+2tau) - I(x_t+tau; x_t+3tau)", max_abs_diff_bits=mx(wms - (mi["I_xytab"] - mi["I_xta"] - mi["I_ytb"]))),
        dict(check="Upward_causation == Downward_causation", max_abs_diff_bits=mx((at["xts"] + at["yts"] + at["rts"]) - (at["stx"] + at["sty"] + at["str"]))),
        dict(check="Erasure (rtx+rty) == spreading (ytr+xtr)", max_abs_diff_bits=mx((at["rtx"] + at["rty"]) - (at["ytr"] + at["xtr"]))),
        dict(check="fraction of triples with Integrated_information < 0", max_abs_diff_bits=float((wms < 0).mean())),
    ]
    out = pd.DataFrame(rows); out["n_triples"] = len(abc); out.to_csv(os.path.join(OUTD, "lead_identity_checks.csv"), index=False)
    return out


def lag_curves(channel="eeg-T3"):
    x = TI.load()[channel]; curves = {}
    for mode in ("script", "centred"):
        M = TI.raw_matrix(TI.series(x, mode=mode), TI.CD)
        s = (M[0] - M[0].mean()) / M[0].std(); l = (M[-1] - M[-1].mean()) / M[-1].std(); offs = np.arange(-25, 26); cc = []
        for o in offs:
            a, b = (s[-o:], l[:o]) if o < 0 else ((s[:-o], l[o:]) if o > 0 else (s, l)); cc.append(np.corrcoef(a, b)[0, 1])
        curves[mode] = (offs, np.array(cc))
    return curves


def figure():
    style()
    ts = R_("theory_tau_scans.csv"); sg = R_("theory_sign.csv"); su = R_("tii", "tii_surrogates.csv"); curves = lag_curves()
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.2), gridspec_kw=dict(hspace=0.5, wspace=0.35, left=0.09, right=0.98, top=0.94, bottom=0.09))
    ax = axs[0, 0]; d = ts[(ts.process == "ar2_osc") & (ts.admissible)].sort_values("tau"); cm = plt.get_cmap("tab10")
    orb = [("rtr", "rtr"), ("rtx", "rtx = ytr"), ("rts", "rts = str"), ("sts", "sts"), ("ytx", "ytx"), ("xty", "xty"), ("xts", "xts = sty"), ("yts", "yts = stx"), ("xtx", "xtx = yty"), ("rty", "rty = xtr")]
    for i, (k, lb) in enumerate(orb): ax.plot(d.tau, d[k], lw=1.1, color=cm(i), label=lb)
    ax.axhline(0, color="#999999", lw=0.6); ax.set_xlim(1, 20); ax.set_xlabel("Embedding delay τ (samples; period = 20)"); ax.set_ylabel("Atom (bits)")
    ax.set_title("Oscillator: atoms change sign with τ", loc="left"); ax.legend(frameon=False, ncol=2, fontsize=6, handlelength=1.2, columnspacing=0.8, loc="upper right")
    ax = axs[0, 1]; sa = sg[sg.kind == "atom"].set_index("quantity").loc[PC.ATOMS]
    ax.barh(range(16), sa.frac_negative, color="#D1603D"); ax.set_yticks(range(16)); ax.set_yticklabels(PC.ATOMS); ax.invert_yaxis(); ax.set_xlim(0, 0.75)
    for i, v in enumerate(sa.frac_negative):
        if v == 0: ax.plot([0, 0.004], [i, i], color="#D1603D", lw=2)
    ax.set_xlabel("Fraction of admissible autocorrelation triples\nat which the atom is negative"); ax.set_title("Four atoms are negative more often than not", loc="left")
    ax = axs[1, 0]
    for mode, c, lb in (("script", "#D1603D", "windows as in the script"), ("centred", "#222222", "windows sharing a centre")):
        o, c_ = curves[mode]; ax.plot(o, c_, "-o", ms=2.5, lw=1.1, color=c, label=lb); j = np.argmax(np.abs(c_)); ax.plot(o[j], c_[j], "o", ms=6, mfc="none", mec=c)
    pred = -3 * (max(TI.TAUS) - min(TI.TAUS)) / (2 * TI.STEP)
    ax.axvline(pred, color="#D1603D", lw=0.7, ls="--"); ax.axvline(0, color="#999999", lw=0.6); ax.text(pred - 0.7, -0.25, "predicted by\nwindow geometry", color="#D1603D", fontsize=6, ha="right")
    ax.set_xlabel(f"Offset of the τ = {max(TI.TAUS)} series relative to the τ = {min(TI.TAUS)} series (windows)"); ax.set_ylabel("Correlation"); ax.set_ylim(-0.35, 1.0)
    ax.set_title("“Long leads short” is a window offset (T3)", loc="left"); ax.legend(frameon=False, fontsize=6, loc="upper center", ncol=2, columnspacing=1.0)
    ax = axs[1, 1]; sc = su[su.metric == "Causal_density"]
    for i, ch in enumerate(TI.CHS):
        for j, (kind, c, lb) in enumerate((("global", "#8A8A8A", "stationary surrogate"), ("windowed", "#C9A227", "surrogate keeping slow spectral changes"))):
            rr = sc[(sc.channel == ch) & (sc.surrogate == kind)].iloc[0]
            ax.vlines(i + (j - 0.5) * 0.3, rr.surr_tii_p05, rr.surr_tii_p95, color=c, lw=4, alpha=0.6, label=lb if i == 0 else None)
        ax.plot(i, sc[sc.channel == ch].real_mean_tii.iloc[0], "o", color="#222222", ms=4, label="EEG" if i == 0 else None, zorder=3)
    ax.set_xticks(range(4)); ax.set_xticklabels([c.replace("eeg-", "") for c in TI.CHS]); ax.set_ylabel("Mean temporal integration index"); ax.set_ylim(0.52, 0.82)
    ax.set_title("Index is reproduced by Gaussian surrogates", loc="left"); ax.legend(frameon=False, fontsize=6, loc="upper left", handlelength=1)
    for a, l in zip(axs.ravel(), "abcd"): letter(a, l)
    os.makedirs(os.path.join(OUTD, "figures"), exist_ok=True)
    fig.savefig(os.path.join(OUTD, "figures", "phiid_assessment_fig1.png"), dpi=200, bbox_inches="tight"); plt.close(fig)
    return {m: (int(o[np.argmax(np.abs(c))]), round(float(c[np.argmax(np.abs(c))]), 3)) for m, (o, c) in curves.items()}


if __name__ == "__main__":
    os.makedirs(OUTD, exist_ok=True)
    print(identity_checks().to_string(index=False))
    print("best offsets (windows, correlation):", figure())
