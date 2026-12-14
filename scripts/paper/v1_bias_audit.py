"""v1 bias audit: is the v1 window-shift plug-in PID distinguishable from a no-dependence null?

Observed: v1 design (target window t, sources = whole windows t-l1, t-l2, sample-aligned,
per-window 6-quantile binning, plug-in MMI PID over 6^3 states), same-stage triplets only.
Null: identical computation, but both source windows are drawn from same-stage windows
at least 10 min away from the target and from each other (no dependence possible at these
sample-aligned offsets). Any non-zero value in the null is estimator bias.
"""
import os, sys, numpy as np, pandas as pd, mne
from scipy import signal as sps

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(REPO, "data", "ds005555")
STAGES = {0: "Wake", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}
B = 6

def load(sub, ch="PSG_C3", hours=5.0):
    edf = os.path.join(DATA, sub, "eeg", f"{sub}_task-Sleep_acq-psg_eeg.edf")
    raw = mne.io.read_raw_edf(edf, preload=False, verbose=False)
    fs = float(raw.info["sfreq"])
    raw.crop(tmax=min(hours * 3600, raw.times[-1])); raw.pick([ch]); raw.load_data(verbose=False)
    x = raw.get_data()[0]
    b, a = sps.butter(4, [0.5, 60], btype="band", fs=fs); x = sps.filtfilt(b, a, x)
    for f0 in (50, 60):
        bn, an = sps.iirnotch(f0, 30, fs); x = sps.filtfilt(bn, an, x)
    ev = pd.read_csv(edf.replace("_eeg.edf", "_events.tsv"), sep="\t")
    nsec = int(len(x) // fs); st = np.full(nsec, -1)
    for on, du, sv in zip(ev["onset"], ev["duration"], ev["stage_hum"]):
        try: sv = int(float(sv))
        except Exception: continue
        if sv in STAGES: st[int(on):int(on + (du if pd.notna(du) else 30))] = sv
    return x, fs, st

def disc(xw):
    return np.digitize(xw, np.percentile(xw, np.linspace(0, 100, B + 1))[1:-1])

def H(c):
    p = c[c > 0] / c.sum(); return -(p * np.log2(p)).sum()

def mmi(s1, s2, t):
    ht = H(np.bincount(t, minlength=B))
    mi = lambda s, nb: H(np.bincount(s, minlength=nb)) + ht - H(np.bincount(s * B + t, minlength=nb * B))
    i1, i2, i12 = mi(s1, B), mi(s2, B), mi(s1 * B + s2, B * B)
    return min(i1, i2), i12 - max(i1, i2)

def audit(x, fs, st, win_sec, lagpairs, far_win, max_targets, rng, min_win=20):
    W = int(win_sec * fs); nW = len(x) // W; nsec = len(st)
    D = np.stack([disc(x[i * W:(i + 1) * W]) for i in range(nW)])
    a0 = (np.arange(nW) * win_sec).astype(int); a1 = np.minimum(nsec - 1, ((np.arange(nW) + 1) * win_sec - 1e-9).astype(int))
    stw = np.where(st[a0] == st[a1], st[a0], -1)
    rows = []
    for k in STAGES:
        idx = np.where(stw == k)[0]
        if len(idx) < min_win: continue
        for t in rng.choice(idx, size=min(max_targets, len(idx)), replace=False):
            for (l1, l2) in lagpairs:
                if t - l2 >= 0 and stw[t - l1] == k and stw[t - l2] == k:
                    rows.append((k, "obs") + mmi(D[t - l1], D[t - l2], D[t]))
            far = idx[np.abs(idx - t) >= far_win]
            if len(far) >= 2:
                for _ in lagpairs:
                    a_, b_ = rng.choice(far, 2, replace=False)
                    if abs(a_ - b_) >= far_win:
                        rows.append((k, "null_far") + mmi(D[a_], D[b_], D[t]))
    return pd.DataFrame(rows, columns=["stage", "kind", "R", "S"])

def main(out_dir):
    res = []
    for i in range(1, 11):
        sub = f"sub-{i}"; rng = np.random.default_rng(i)
        x, fs, st = load(sub)
        for win, lp, far, mt in ((30, [(1, 2), (2, 6), (4, 10)], 20, 10**6), (1, [(1, 2), (5, 10), (10, 20)], 600, 800)):
            d = audit(x, fs, st, win, lp, far, mt, rng)
            g = d.groupby(["stage", "kind"]).agg(n=("R", "size"), R=("R", "mean"), S=("S", "mean")).reset_index()
            g["subject"] = sub; g["win_sec"] = win; g["n_samples"] = int(win * fs); res.append(g)
        print(sub, "done", flush=True)
    out = pd.concat(res); out["stage"] = out["stage"].map(STAGES)
    out.to_csv(os.path.join(out_dir, "v1_bias_audit_per_subject.csv"), index=False)
    return out

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "results", "paper_v2", "audit"))
