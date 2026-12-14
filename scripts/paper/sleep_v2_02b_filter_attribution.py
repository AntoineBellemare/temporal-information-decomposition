"""Step 1c: how much of the short-lag temporal information is created by the 0.5-60 Hz filter?

(i)  White Gaussian noise (no temporal dependence) through the identical pipeline (band-pass, notches, 30-s epochs,
     copula normalisation, Gaussian MMI tPID): whatever comes out is created by the filter.
(ii) Real EEG (C3, kept epochs, all subjects) re-filtered with other pass-bands (0.5-45, 0.5-100, 1-60 Hz) and
     compared with the primary 0.5-60 Hz band.
Outputs: filter_whitenoise_tpid.csv, filter_band_sensitivity.csv (results/paper_v2/sleep/)
"""
import os, sys, numpy as np, pandas as pd, mne
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleep_v2_common as C
import tpid

BANDS = {"0.5-60 (primary)": ((0.5, 60.0), (50.0, 60.0)), "0.5-45": ((0.5, 45.0), (50.0, 60.0)),
         "0.5-100": ((0.5, 100.0), (50.0, 60.0, 100.0)), "1-60": ((1.0, 60.0), (50.0, 60.0))}
KEYS = ["total", "R", "U1", "U2", "S", "S_frac", "I1", "I2"]


def white_noise(n_epochs=400, seed=0):
    rng = np.random.default_rng(seed)
    x = C.preprocess(rng.standard_normal((n_epochs + 20) * C.W))
    E = x[10 * C.W:(n_epochs + 10) * C.W].reshape(n_epochs, C.W)
    rho = tpid.acf(tpid.copnorm(E), C.MAXLAG)
    res = tpid.tpid_from_acf(rho, C.LAGS_ALL)
    df = pd.DataFrame({"l1": res["l1"], "l2": res["l2"]})
    for k in KEYS:
        df[f"wn_{k}_mean"] = np.nanmean(res[k], 0); df[f"wn_{k}_sd"] = np.nanstd(res[k], 0)
    df["n_epochs"] = n_epochs
    acf_mean = rho.mean(0)
    return df, pd.DataFrame({"lag": np.arange(C.MAXLAG + 1), "lag_ms": 1e3 * np.arange(C.MAXLAG + 1) / C.FS, "rho_mean": acf_mean, "rho_sd": rho.std(0)})


def band_sensitivity(ch="PSG_C3"):
    rows = []; c = C.CHANNELS.index(ch)
    for sub in C.SUBJECTS:
        T = np.load(os.path.join(C.OUT, "per_epoch", f"{sub}_tpid.npz")); keep = T["reason"][:, c] == 0
        x, ev = C.load_recording(sub, channels=[ch], filt=False)
        for name, (band, notch) in BANDS.items():
            xf = C.preprocess(x[0], band=band, notch=notch)
            E = C.epochs_array(xf, T["i0"][keep]); st = T["stage"][keep]
            res = tpid.tpid_from_acf(tpid.acf(tpid.copnorm(E), C.MAXLAG), C.LAGS_ALL)
            for k, nm in C.STAGES.items():
                m = st == k
                if m.sum() < 5: continue
                for j in range(len(res["l1"])):
                    rows.append(dict(subject=sub, band=name, stage=nm, n_epochs=int(m.sum()), l1=int(res["l1"][j]), l2=int(res["l2"][j]),
                                     **{q: float(np.nanmean(res[q][m, j])) for q in KEYS}))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    wn, acf_wn = white_noise()
    wn.to_csv(os.path.join(C.OUT, "filter_whitenoise_tpid.csv"), index=False)
    acf_wn.to_csv(os.path.join(C.OUT, "filter_whitenoise_acf.csv"), index=False)
    band_sensitivity().to_csv(os.path.join(C.OUT, "filter_band_sensitivity.csv"), index=False)
