"""Go/no-go pilot for the v2 sleep design.

Temporal PID (MMI, Gaussian-copula estimator) at sample-level lags inside each scored 30-s epoch,
compared against a no-dependence floor (sources = two same-stage epochs >= 10 min away, sample-aligned).
C3, full night, all subjects.
"""
import os, sys, numpy as np, pandas as pd, mne
from scipy import signal as sps, stats

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(REPO, "data", "ds005555")
STAGES = {0: "Wake", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}
LAGS = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256, 512])
PAIRS = [(a, b) for i, a in enumerate(LAGS) for b in LAGS[i + 1:]]

def copnorm(x):
    return stats.norm.ppf((stats.rankdata(x) - 0.5) / len(x))

def mi_bits(r2):
    return -0.5 * np.log2(np.clip(1.0 - r2, 1e-12, 1.0))

def atoms(r1, r2, r12):
    """MMI PID of a trivariate Gaussian with unit variances. r1=corr(S1,T), r2=corr(S2,T), r12=corr(S1,S2)."""
    i1, i2 = mi_bits(r1 ** 2), mi_bits(r2 ** 2)
    R2 = (r1 ** 2 + r2 ** 2 - 2 * r1 * r2 * r12) / np.clip(1 - r12 ** 2, 1e-12, None)
    i12 = mi_bits(np.clip(R2, 0, 1))
    red = np.minimum(i1, i2); syn = i12 - np.maximum(i1, i2)
    return red, syn, i12

def run_subject(sub, ch="PSG_C3", ptp_max=500e-6, far=20, rng=None):
    edf = os.path.join(DATA, sub, "eeg", f"{sub}_task-Sleep_acq-psg_eeg.edf")
    raw = mne.io.read_raw_edf(edf, preload=False, verbose=False); fs = float(raw.info["sfreq"])
    raw.pick([ch]); raw.load_data(verbose=False); x = raw.get_data()[0]
    b, a = sps.butter(4, [0.5, 60], btype="band", fs=fs); x = sps.filtfilt(b, a, x)
    for f0 in (50, 60):
        bn, an = sps.iirnotch(f0, 30, fs); x = sps.filtfilt(bn, an, x)
    ev = pd.read_csv(edf.replace("_eeg.edf", "_events.tsv"), sep="\t")
    W = int(30 * fs); eps, stg = [], []
    n_rej = 0
    for on, sv in zip(ev["onset"], ev["stage_hum"]):
        try: sv = int(float(sv))
        except Exception: continue
        i0 = int(round(on * fs))
        if sv not in STAGES or i0 + W > len(x): continue
        seg = x[i0:i0 + W]
        if np.ptp(seg) > ptp_max or np.std(seg) < 1e-9: n_rej += 1; continue
        eps.append(copnorm(seg)); stg.append(sv)
    E = np.array(eps); stg = np.array(stg); N = E.shape[1]
    F = np.fft.rfft(E, n=2 * N, axis=1); ac = np.fft.irfft(np.abs(F) ** 2, axis=1)[:, :LAGS.max() + 1]
    rho = ac / ac[:, :1]                       # biased ACF estimate per epoch
    rows = []
    for (l1, l2) in PAIRS:
        red, syn, tot = atoms(rho[:, l1], rho[:, l2], rho[:, l2 - l1])
        for k in STAGES:
            m = stg == k
            if m.sum() >= 5:
                rows.append(dict(subject=sub, stage=STAGES[k], kind="obs", l1=l1, l2=l2, n=int(m.sum()),
                                 R=red[m].mean(), S=syn[m].mean(), total=tot[m].mean(),
                                 S_frac=(syn[m] / (syn[m] + red[m])).mean()))
    # no-dependence floor
    for k in STAGES:
        idx = np.where(stg == k)[0]
        if len(idx) < 5: continue
        out = []
        for t in idx:
            far_idx = idx[np.abs(idx - t) >= far]
            if len(far_idx) < 2: continue
            a_, b_ = rng.choice(far_idx, 2, replace=False)
            if abs(a_ - b_) < far: continue
            r1 = np.mean(E[a_] * E[t]); r2 = np.mean(E[b_] * E[t]); r12 = np.mean(E[a_] * E[b_])
            out.append(atoms(r1, r2, r12))
        if len(out) >= 5:
            o = np.array(out)
            rows.append(dict(subject=sub, stage=STAGES[k], kind="floor", l1=0, l2=0, n=len(o),
                             R=o[:, 0].mean(), S=o[:, 1].mean(), total=o[:, 2].mean(), S_frac=np.nan))
    return pd.DataFrame(rows), dict(subject=sub, n_epochs=len(stg), n_rejected=n_rej, fs=fs)

def main(out_dir):
    os.makedirs(out_dir, exist_ok=True); res, meta = [], []
    for i in range(1, 11):
        d, m = run_subject(f"sub-{i}", rng=np.random.default_rng(100 + i)); res.append(d); meta.append(m)
        print(m, flush=True)
    out = pd.concat(res); out.to_csv(os.path.join(out_dir, "pilot_gonogo_per_subject.csv"), index=False)
    pd.DataFrame(meta).to_csv(os.path.join(out_dir, "pilot_gonogo_meta.csv"), index=False)
    return out

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "results", "paper_v2", "pilot"))
