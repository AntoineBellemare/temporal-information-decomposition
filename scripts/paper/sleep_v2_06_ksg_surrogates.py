"""Step 3: is there temporal information beyond the rank autocorrelation function?  KSG vs linear-Gaussian nulls.

DECLARED SUBSAMPLE (everything below is conditional on it):
  channel C3; per subject x stage a seeded random draw of up to N_EPOCHS = 20 kept epochs (cells with < 5 kept epochs
  are skipped, cells with 5-19 use all); 6 lag pairs (samples): (1,2) (2,8) (4,16) (8,32) (16,64) (32,128);
  KSG (k = 4, max-norm, algorithm 1) on copula-normalised samples, 2000 randomly chosen time points per epoch
  (the same time points for the data and for each of its surrogates); N_SURR = 19 surrogates per epoch and null.
Nulls:
  gs  tpid.gaussianized_surrogate: phase randomisation of the copula-normalised epoch (same rank ACF exactly)
  ar  realisation of the AR(p) model fitted to the copula-normalised epoch (Yule-Walker, BIC order, p_max = 30)
Output: results/paper_v2/sleep/ksg_surrogates_per_epoch.csv
"""
import os, sys, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleep_v2_common as C
import tpid
from joblib import Parallel, delayed

CH = "PSG_C3"
PAIRS = [(1, 2), (2, 8), (4, 16), (8, 32), (16, 64), (32, 128)]
N_EPOCHS, N_SURR, K, MAX_SAMPLES, MIN_EPOCHS, P_MAX = 20, 19, 4, 2000, 5, 30
KEYS = ["total", "R", "S", "S_frac", "I1", "I2"]


def one_epoch(x, meta):
    sub_i, ep = meta["sub_i"], meta["epoch"]
    g = tpid.copnorm(x)
    rng_s = np.random.default_rng([sub_i, ep, 1]); rng_a = np.random.default_rng([sub_i, ep, 2])
    surr = {"gs": [tpid.gaussianized_surrogate(x, rng_s) for _ in range(N_SURR)]}
    p = tpid.select_ar_order(g, P_MAX); a, s = tpid.fit_ar(g, p)
    surr["ar"] = [tpid.ar_simulate(a, s, len(g), rng_a) for _ in range(N_SURR)]
    rows = []
    for j, (l1, l2) in enumerate(PAIRS):
        seed = [sub_i, ep, 100 + j]
        d = tpid.ksg_tpid(x, l1, l2, k=K, max_samples=MAX_SAMPLES, rng=np.random.default_rng(seed))
        gc = tpid.tpid_gaussian(x, [l1, l2])
        r = dict(meta, l1=l1, l2=l2, ar_order=p, **{f"ksg_{k}": float(d[k]) for k in KEYS}, **{f"gc_{k}": float(gc[k][0]) for k in KEYS})
        for name, ss in surr.items():
            vals = {k: [] for k in KEYS}; gcs = []
            for y in ss:
                o = tpid.ksg_tpid(y, l1, l2, k=K, max_samples=MAX_SAMPLES, rng=np.random.default_rng(seed))
                for k in KEYS: vals[k].append(float(o[k]))
                gcs.append(float(tpid.tpid_gaussian(y, [l1, l2])["total"][0]))
            r[f"{name}_gc_total_mean"] = float(np.mean(gcs))
            for k in KEYS:
                v = np.array(vals[k]); ok = np.isfinite(v)
                r[f"{name}_{k}_mean"] = float(np.mean(v[ok])) if ok.any() else np.nan
                r[f"{name}_{k}_sd"] = float(np.std(v[ok], ddof=1)) if ok.sum() > 1 else np.nan
                r[f"{name}_{k}_n_ge"] = int(np.sum(v[ok] >= r[f"ksg_{k}"])) if np.isfinite(r[f"ksg_{k}"]) else -1
                r[f"{name}_{k}_n_surr"] = int(ok.sum())
        rows.append(r)
    return rows


def select_epochs(sub):
    c = C.CHANNELS.index(CH); sub_i = int(sub.split("-")[1])
    T = np.load(os.path.join(C.OUT, "per_epoch", f"{sub}_tpid.npz")); keep = T["reason"][:, c] == 0
    sel = []
    for k, nm in C.STAGES.items():
        idx = np.where(keep & (T["stage"] == k))[0]
        if len(idx) < MIN_EPOCHS: continue
        rng = np.random.default_rng([20261110, sub_i, k])
        ch = np.sort(rng.choice(idx, min(N_EPOCHS, len(idx)), replace=False))
        sel += [dict(subject=sub, sub_i=sub_i, stage=nm, epoch=int(e)) for e in ch]
    return sel, T["i0"]


def run_subject(sub, n_jobs=6):
    sel, i0 = select_epochs(sub)
    x, ev = C.load_recording(sub, channels=[CH])
    E = [x[0, i0[m["epoch"]]:i0[m["epoch"]] + C.W].copy() for m in sel]
    out = Parallel(n_jobs=n_jobs)(delayed(one_epoch)(e, m) for e, m in zip(E, sel))
    return pd.DataFrame([r for o in out for r in o])


if __name__ == "__main__":
    res = []
    for sub in (sys.argv[1:] or C.SUBJECTS):
        t0 = time.time(); d = run_subject(sub); res.append(d)
        pd.concat(res).to_csv(os.path.join(C.OUT, "ksg_surrogates_per_epoch.csv"), index=False)
        print(sub, d.epoch.nunique(), "epochs", round(time.time() - t0, 1), "s", flush=True)
