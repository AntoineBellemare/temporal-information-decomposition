"""Refinement A3: is the non-Gaussian excess explained by amplitude modulation at spindle / burst time scales?

Control epochs: C3, the first N_CTRL = 8 epochs (time order) of the Step-3 draw of every subject x stage (the first 4
are the epochs of sleep_v2_06c_ksg_controls.py). For each epoch one gaussianized surrogate y0 (a stationary Gaussian
process with the epoch's rank ACF; same random stream as in 06c) is multiplied by the epoch's amplitude envelope
computed at several resolutions (RMS of the normal scores in windows of 2, 0.5 and 0.25 s, 50 % overlap, linearly
interpolated, mean 1), and each product is tested against 19 gaussianized surrogates of itself with the corrected
statistic (KSG minus Gaussian-copula value, pseudo-data minus surrogates). 'stationary' = y0 itself (calibration).
The 2-s and stationary results of the first 4 epochs per cell are taken from 06c/06d and not recomputed.
Caveat: a window shorter than the period of the dominant rhythm follows the waveform itself, not only its amplitude
(0.25 s is a quarter of a 1 Hz slow oscillation), so the fine-envelope controls are upper bounds.
Output: results/paper_v2/sleep/refinement/ksg_envelope_controls_per_epoch.csv
"""
import os, sys, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleep_v2_common as C
import sleep_v2_06_ksg_surrogates as K6
import tpid
from joblib import Parallel, delayed

N_CTRL, N_OLD = 8, 4
WINDOWS = [2.0, 0.5, 0.25]
MEAS = ["total", "R", "S"]
REF = os.path.join(C.OUT, "refinement")


def envelope(x, win_s):
    g = tpid.copnorm(x); win = int(win_s * C.FS); starts = np.arange(0, len(g) - win + 1, max(win // 2, 1))
    rms = np.array([np.sqrt(np.mean(g[s:s + win] ** 2)) for s in starts])
    env = np.interp(np.arange(len(g)), starts + win / 2, rms)
    return env / env.mean()


def gc_pairs(y):
    r = tpid.tpid_gaussian(y, sorted({l for p in K6.PAIRS for l in p}))
    idx = [int(np.where((r["l1"] == a) & (r["l2"] == b))[0][0]) for a, b in K6.PAIRS]
    return {k: r[k][idx] for k in MEAS}


def test_series(y, seed, rng):
    surr = [tpid.gaussianized_surrogate(y, rng) for _ in range(K6.N_SURR)]
    gd = gc_pairs(y); gs = [gc_pairs(v) for v in surr]; out = []
    for j, (l1, l2) in enumerate(K6.PAIRS):
        sd = seed + [100 + j]
        d = tpid.ksg_tpid(y, l1, l2, k=K6.K, max_samples=K6.MAX_SAMPLES, rng=np.random.default_rng(sd))
        s = [tpid.ksg_tpid(v, l1, l2, k=K6.K, max_samples=K6.MAX_SAMPLES, rng=np.random.default_rng(sd)) for v in surr]
        r = dict(l1=l1, l2=l2)
        for k in MEAS:
            v = np.array([float(o[k]) for o in s])
            r[f"{k}_corr_excess"] = (float(d[k]) - float(gd[k][j])) - (v.mean() - float(np.mean([g[k][j] for g in gs])))
            r[f"{k}_data"] = float(d[k]); r[f"{k}_surr_sd"] = v.std(ddof=1)
        out.append(r)
    return out


def one_epoch(x, meta, is_old):
    y0 = tpid.gaussianized_surrogate(x, np.random.default_rng([meta["sub_i"], meta["epoch"], 9]))   # same y0 as 06c
    kinds = [] if is_old else [("stationary", y0), ("env_2s", y0 * envelope(x, 2.0))]
    kinds += [(f"env_{w:g}s", y0 * envelope(x, w)) for w in WINDOWS if w != 2.0]
    rows = []
    for i, (kind, y) in enumerate(kinds):
        rng = np.random.default_rng([meta["sub_i"], meta["epoch"], 11, i])
        for r in test_series(y, [meta["sub_i"], meta["epoch"], 20 + i], rng):
            rows.append(dict(subject=meta["subject"], stage=meta["stage"], epoch=meta["epoch"], kind=kind, **r))
    return rows


def run_subject(sub, n_jobs=6):
    sel, i0 = K6.select_epochs(sub)
    x, ev = C.load_recording(sub, channels=[K6.CH]); jobs = []
    for st in C.STAGE_ORDER:
        ms = [m for m in sel if m["stage"] == st][:N_CTRL]
        jobs += [(x[0, i0[m["epoch"]]:i0[m["epoch"]] + C.W].copy(), m, i < N_OLD) for i, m in enumerate(ms)]
    out = Parallel(n_jobs=n_jobs)(delayed(one_epoch)(e, m, o) for e, m, o in jobs)
    return pd.DataFrame([r for o in out for r in o])


if __name__ == "__main__":
    os.makedirs(REF, exist_ok=True); res = []
    for sub in (sys.argv[1:] or C.SUBJECTS):
        t0 = time.time(); d = run_subject(sub); res.append(d)
        pd.concat(res).to_csv(os.path.join(REF, "ksg_envelope_controls_per_epoch.csv"), index=False)
        print(sub, d.groupby(["stage", "epoch"]).ngroups, "control epochs", round(time.time() - t0, 1), "s", flush=True)
