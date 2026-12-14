"""Refinement A2: extend the KSG surrogate analysis to more epochs (gaussianized null only).

Adds, for every subject x stage on C3, up to N_ADD = 40 kept epochs that were not in the Step-3 draw (seeded),
so that each cell has up to 60 epochs. Same six lag pairs, same KSG settings (k = 4, 2,000 time points, 19
gaussianized surrogates, same time points for an epoch and its surrogates) and the same corrected statistic:
    excess = [KSG(data) - GaussianCopula(data)] - mean over surrogates of [KSG(surr) - GaussianCopula(surr)].
The Gaussian-copula atoms of every surrogate are computed here (no regeneration step needed).
Output: results/paper_v2/sleep/refinement/ksg_extended_per_epoch.csv
"""
import os, sys, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleep_v2_common as C
import sleep_v2_06_ksg_surrogates as K6
import tpid
from joblib import Parallel, delayed

N_ADD = 40
MEAS = ["total", "R", "S"]
REF = os.path.join(C.OUT, "refinement")
WIN2 = int(2 * C.FS)


def env_cv(x, win=WIN2):
    g = tpid.copnorm(x); starts = np.arange(0, len(g) - win + 1, win // 2)
    rms = np.array([np.sqrt(np.mean(g[s:s + win] ** 2)) for s in starts])
    return float(rms.std() / rms.mean())


def gc_pairs(y):
    r = tpid.tpid_gaussian(y, sorted({l for p in K6.PAIRS for l in p}))
    idx = [int(np.where((r["l1"] == a) & (r["l2"] == b))[0][0]) for a, b in K6.PAIRS]
    return {k: r[k][idx] for k in MEAS}


def one_epoch(x, meta):
    rng_s = np.random.default_rng([meta["sub_i"], meta["epoch"], 1])
    surr = [tpid.gaussianized_surrogate(x, rng_s) for _ in range(K6.N_SURR)]
    gd = gc_pairs(x); gs = [gc_pairs(y) for y in surr]; cv = env_cv(x); rows = []
    for j, (l1, l2) in enumerate(K6.PAIRS):
        seed = [meta["sub_i"], meta["epoch"], 100 + j]
        d = tpid.ksg_tpid(x, l1, l2, k=K6.K, max_samples=K6.MAX_SAMPLES, rng=np.random.default_rng(seed))
        s = [tpid.ksg_tpid(y, l1, l2, k=K6.K, max_samples=K6.MAX_SAMPLES, rng=np.random.default_rng(seed)) for y in surr]
        r = dict(subject=meta["subject"], stage=meta["stage"], epoch=meta["epoch"], l1=l1, l2=l2, env_cv=cv)
        for k in MEAS:
            v = np.array([float(o[k]) for o in s])
            r[f"ksg_{k}"] = float(d[k]); r[f"gcfull_{k}"] = float(gd[k][j]); r[f"gs_{k}_mean"] = v.mean(); r[f"gs_{k}_sd"] = v.std(ddof=1)
            r[f"gs_gcmean_{k}"] = float(np.mean([g[k][j] for g in gs]))
        rows.append(r)
    return rows


def select_additional(sub):
    c = C.CHANNELS.index(K6.CH); sub_i = int(sub.split("-")[1])
    old, i0 = K6.select_epochs(sub); used = {m["epoch"] for m in old}
    T = np.load(os.path.join(C.OUT, "per_epoch", f"{sub}_tpid.npz")); keep = T["reason"][:, c] == 0
    sel = []
    for k, nm in C.STAGES.items():
        idx = np.where(keep & (T["stage"] == k))[0]
        if len(idx) < K6.MIN_EPOCHS: continue
        rest = np.array([e for e in idx if e not in used])
        if len(rest) == 0: continue
        rng = np.random.default_rng([20261111, sub_i, k])
        ch = np.sort(rng.choice(rest, min(N_ADD, len(rest)), replace=False))
        sel += [dict(subject=sub, sub_i=sub_i, stage=nm, epoch=int(e)) for e in ch]
    return sel, i0


def run_subject(sub, n_jobs=6):
    sel, i0 = select_additional(sub)
    x, ev = C.load_recording(sub, channels=[K6.CH])
    E = [x[0, i0[m["epoch"]]:i0[m["epoch"]] + C.W].copy() for m in sel]
    out = Parallel(n_jobs=n_jobs)(delayed(one_epoch)(e, m) for e, m in zip(E, sel))
    return pd.DataFrame([r for o in out for r in o])


if __name__ == "__main__":
    os.makedirs(REF, exist_ok=True); res = []
    for sub in (sys.argv[1:] or C.SUBJECTS):
        t0 = time.time(); d = run_subject(sub); res.append(d)
        pd.concat(res).to_csv(os.path.join(REF, "ksg_extended_per_epoch.csv"), index=False)
        print(sub, d.epoch.nunique(), "added epochs", round(time.time() - t0, 1), "s", flush=True)
