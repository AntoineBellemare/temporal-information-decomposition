"""Step 4 (Pedro S4): what exactly is the per-epoch Gaussian-copula tPID invariant to?

EEG-like test signals: realisations (90 s, the middle 30 s are analysed) of AR(p) models fitted to real kept C3
epochs (Yule-Walker, BIC order, p_max = 30; up to N_BASE = 4 epochs per subject x stage, seeded draw).
Every condition is compared with the SAME realisation without the manipulation (paired), after the identical
pipeline (0.5-60 Hz band-pass, notches, copula normalisation within the 30-s epoch, Gaussian MMI tPID).

Conditions
  (i)   global scale / offset / polarity of the epoch
  (ii)  strictly monotone amplitude transforms of the epoch (cube, tanh, exp, signed square root)
  (iii) slow multiplicative envelope inside the epoch: linear gain ramp 1 -> G, gain step x G at mid-epoch,
        sinusoidal gain 1 + m sin(2 pi f t + phase)
  (iv)  slow additive drift A * SD * sin(2 pi f t + phase) or a linear trend, added either BEFORE the pipeline
        (so the 0.5 Hz high-pass acts on it) or AFTER filtering (rank transform only, no high-pass protection)
Outcome: relative change of total, R, S and absolute change of S/(S+R) for 6 lag pairs.
Outputs (results/paper_v2/sleep/): invariance_sim_per_epoch.csv, invariance_sim_summary.csv
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleep_v2_common as C
import tpid

CH = "PSG_C3"
PAIRS = [(1, 2), (2, 8), (4, 16), (8, 32), (16, 64), (32, 128)]
N_BASE, P_MAX, MIN_EPOCHS = 4, 30, 5
T = np.arange(3 * C.W) / C.FS                       # 90 s
MID = slice(C.W, 2 * C.W)
TE = np.arange(C.W) / C.FS                          # time inside the analysed epoch


def atoms(e):
    r = tpid.tpid_gaussian(e, C.LAGS_PRIMARY)
    idx = [int(np.where((r["l1"] == a) & (r["l2"] == b))[0][0]) for a, b in PAIRS]
    return {k: r[k][idx] for k in ("total", "R", "S", "S_frac")}


def conditions(x_long, rng):
    """Yield (family, name, parameter, epoch) for one 90-s realisation (unit SD)."""
    e0 = C.preprocess(x_long)[MID]; sd = e0.std(); ph = rng.uniform(0, 2 * np.pi)
    yield "baseline", "baseline", 0.0, e0
    # (i) scale, offset, polarity
    yield "i_scale_offset", "scale x0.01", 0.01, 0.01 * e0
    yield "i_scale_offset", "scale x100 + offset 50 SD", 100.0, 100 * e0 + 50 * sd
    yield "i_scale_offset", "polarity flip", -1.0, -e0
    # (ii) monotone transforms
    z = e0 / sd
    yield "ii_monotone", "cube", 3.0, z ** 3
    yield "ii_monotone", "tanh", 1.0, np.tanh(z)
    yield "ii_monotone", "exp", 1.0, np.exp(z)
    yield "ii_monotone", "signed sqrt", 0.5, np.sign(z) * np.sqrt(np.abs(z))
    # (iii) multiplicative envelopes inside the epoch
    for G in (1.5, 2.0, 4.0, 10.0):
        yield "iii_gain_ramp", f"gain ramp 1->{G:g}", G, e0 * np.linspace(1.0, G, C.W)
    for G in (2.0, 4.0):
        yield "iii_gain_step", f"gain step x{G:g}", G, e0 * np.where(TE < 15.0, 1.0, G)
    for f in (1 / 30.0, 0.1):
        for m in (0.25, 0.5, 0.9):
            yield "iii_gain_sine", f"gain 1+{m:g} sin, f={f:.3f} Hz", m, e0 * (1 + m * np.sin(2 * np.pi * f * TE + ph))
    # (iv) additive drift, before the pipeline (high-pass acts) and after filtering (no high-pass)
    xf = C.preprocess(x_long)
    for f in (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 2.0):
        for A in (1.0, 5.0):
            d = A * np.sin(2 * np.pi * f * T + ph)             # x_long has unit SD
            yield "iv_drift_sine_before_highpass", f"sine f={f:g} Hz, A={A:g} SD", f, C.preprocess(x_long + d)[MID]
            yield "iv_drift_sine_no_highpass", f"sine f={f:g} Hz, A={A:g} SD", f, (xf + d * xf.std())[MID]
    for A in (1.0, 5.0, 20.0):
        d = A * (T - T.mean()) / 30.0                          # excursion of A SD within each 30 s
        yield "iv_drift_linear_before_highpass", f"linear trend {A:g} SD per epoch", A, C.preprocess(x_long + d)[MID]
        yield "iv_drift_linear_no_highpass", f"linear trend {A:g} SD per epoch", A, (xf + d * xf.std())[MID]


def base_models():
    c = C.CHANNELS.index(CH); out = []
    for sub in C.SUBJECTS:
        sub_i = int(sub.split("-")[1])
        Tn = np.load(os.path.join(C.OUT, "per_epoch", f"{sub}_tpid.npz")); keep = Tn["reason"][:, c] == 0
        x, ev = C.load_recording(sub, channels=[CH])
        for k, nm in C.STAGES.items():
            idx = np.where(keep & (Tn["stage"] == k))[0]
            if len(idx) < MIN_EPOCHS: continue
            rng = np.random.default_rng([4, sub_i, k])
            for e in np.sort(rng.choice(idx, min(N_BASE, len(idx)), replace=False)):
                seg = x[0, Tn["i0"][e]:Tn["i0"][e] + C.W]; seg = (seg - seg.mean()) / seg.std()
                p = tpid.select_ar_order(seg, P_MAX); a, s = tpid.fit_ar(seg, p)
                out.append(dict(subject=sub, stage=nm, epoch=int(e), ar_order=p, coefs=a, sigma=s))
    return out


def run():
    rows = []
    for b, m in enumerate(base_models()):
        rng = np.random.default_rng([7, b])
        xl = tpid.ar_simulate(m["coefs"], m["sigma"], 3 * C.W, rng); xl = (xl - xl.mean()) / xl.std()
        base = None
        for fam, name, par, e in conditions(xl, rng):
            a = atoms(e)
            if fam == "baseline":
                base = a; continue
            for j, (l1, l2) in enumerate(PAIRS):
                rows.append(dict(base=b, subject=m["subject"], stage=m["stage"], family=fam, condition=name, parameter=par, l1=l1, l2=l2,
                                 total0=base["total"][j], R0=base["R"][j], S0=base["S"][j], S_frac0=base["S_frac"][j],
                                 rel_total=a["total"][j] / base["total"][j] - 1, rel_R=a["R"][j] / base["R"][j] - 1,
                                 rel_S=a["S"][j] / base["S"][j] - 1, d_S_frac=a["S_frac"][j] - base["S_frac"][j]))
    return pd.DataFrame(rows)


def summarise(df):
    out = []
    for (fam, cond, l1, l2), g in df.groupby(["family", "condition", "l1", "l2"], sort=False):
        r = dict(family=fam, condition=cond, l1=l1, l2=l2, l1_ms=1e3 * l1 / C.FS, l2_ms=1e3 * l2 / C.FS, n_base_epochs=g.base.nunique())
        for q in ("rel_total", "rel_R", "rel_S", "d_S_frac"):
            v = g[q].replace([np.inf, -np.inf], np.nan).dropna().values
            r[f"{q}_median"] = np.median(v); r[f"{q}_p05"] = np.percentile(v, 5); r[f"{q}_p95"] = np.percentile(v, 95)
            r[f"{q}_max_abs"] = np.max(np.abs(v)); r[f"{q}_median_abs"] = np.median(np.abs(v))
        out.append(r)
    return pd.DataFrame(out)


if __name__ == "__main__":
    df = run(); df.to_csv(os.path.join(C.OUT, "invariance_sim_per_epoch.csv"), index=False)
    summarise(df).to_csv(os.path.join(C.OUT, "invariance_sim_summary.csv"), index=False)
