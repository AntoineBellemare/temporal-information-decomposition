"""Step 3 controls: is the KSG surrogate test calibrated, and can amplitude nonstationarity alone produce the excess?

Subsample: C3, the first N_CTRL = 4 epochs (in time order) of the Step-3 draw for each subject x stage; same KSG
settings as sleep_v2_06_ksg_surrogates.py (k = 4, 2000 time points, 19 gaussianized surrogates, 6 lag pairs).
Pseudo-data, each tested against 19 gaussianized surrogates OF ITSELF:
  stationary   one gaussianized surrogate of the epoch (a stationary Gaussian process with the epoch's rank ACF):
               the rank p-value must be uniform, i.e. P(p <= 0.05) = 0.05 -> calibration of the test
  envelope     the same surrogate multiplied by the slow amplitude envelope of the real epoch (RMS of the
               copula-normalised epoch in 2-s windows, 50 % overlap, linearly interpolated, mean 1): linear-Gaussian
               dynamics with the data's amplitude nonstationarity -> how much excess nonstationarity alone creates
Also: nonstationarity index of every Step-3 epoch (coefficient of variation of the 2-s RMS envelope) for relating
the excess of the real data to amplitude nonstationarity.
Outputs: ksg_controls_per_epoch.csv, ksg_nonstationarity_index.csv
"""
import os, sys, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleep_v2_common as C
import sleep_v2_06_ksg_surrogates as K6
import tpid
from joblib import Parallel, delayed

N_CTRL = 4
WIN = int(2 * C.FS)


def envelope(x):
    g = tpid.copnorm(x); starts = np.arange(0, len(g) - WIN + 1, WIN // 2)
    rms = np.array([np.sqrt(np.mean(g[s:s + WIN] ** 2)) for s in starts])
    env = np.interp(np.arange(len(g)), starts + WIN / 2, rms)
    return env / env.mean(), float(rms.std() / rms.mean())


def test_series(y, seed, rng):
    """KSG total / R / S of y and of 19 gaussianized surrogates of y, per lag pair."""
    surr = [tpid.gaussianized_surrogate(y, rng) for _ in range(K6.N_SURR)]
    out = []
    for j, (l1, l2) in enumerate(K6.PAIRS):
        sd = seed + [100 + j]
        d = tpid.ksg_tpid(y, l1, l2, k=K6.K, max_samples=K6.MAX_SAMPLES, rng=np.random.default_rng(sd))
        s = [tpid.ksg_tpid(v, l1, l2, k=K6.K, max_samples=K6.MAX_SAMPLES, rng=np.random.default_rng(sd)) for v in surr]
        r = dict(l1=l1, l2=l2)
        for k in ("total", "R", "S"):
            v = np.array([float(o[k]) for o in s])
            r[f"{k}_data"] = float(d[k]); r[f"{k}_surr_mean"] = v.mean(); r[f"{k}_surr_sd"] = v.std(ddof=1)
            r[f"{k}_p_greater"] = (1 + np.sum(v >= float(d[k]))) / (1 + len(v))
        out.append(r)
    return out


def one_epoch(x, meta):
    rng = np.random.default_rng([meta["sub_i"], meta["epoch"], 9])
    env, cv = envelope(x)
    y0 = tpid.gaussianized_surrogate(x, rng)
    rows = []
    for kind, y in (("stationary", y0), ("envelope", y0 * env)):
        for r in test_series(y, [meta["sub_i"], meta["epoch"], 3 if kind == "stationary" else 4], rng):
            rows.append(dict(meta, kind=kind, env_cv=cv, **r))
    return rows


def run_subject(sub, n_jobs=6):
    sel, i0 = K6.select_epochs(sub)
    x, ev = C.load_recording(sub, channels=[K6.CH])
    E = [x[0, i0[m["epoch"]]:i0[m["epoch"]] + C.W].copy() for m in sel]
    nsi = pd.DataFrame([dict(m, env_cv=envelope(e)[1]) for e, m in zip(E, sel)])
    ctrl = [(e, m) for st in C.STAGE_ORDER for e, m in [(e, m) for e, m in zip(E, sel) if m["stage"] == st][:N_CTRL]]
    out = Parallel(n_jobs=n_jobs)(delayed(one_epoch)(e, m) for e, m in ctrl)
    return pd.DataFrame([r for o in out for r in o]), nsi


if __name__ == "__main__":
    res, nsi = [], []
    for sub in (sys.argv[1:] or C.SUBJECTS):
        t0 = time.time(); d, n = run_subject(sub); res.append(d); nsi.append(n)
        print(sub, d.epoch.nunique(), "control epochs", round(time.time() - t0, 1), "s", flush=True)
    pd.concat(res).to_csv(os.path.join(C.OUT, "ksg_controls_per_epoch.csv"), index=False)
    pd.concat(nsi).to_csv(os.path.join(C.OUT, "ksg_nonstationarity_index.csv"), index=False)
