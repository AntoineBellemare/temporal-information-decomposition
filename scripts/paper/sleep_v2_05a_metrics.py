"""Standard EEG metrics per kept epoch (Step 5): autocorrelation timescales, Lempel-Ziv complexity, aperiodic
exponent (specparam, 1-45 Hz), relative band powers, linear-Gaussian predictive information / entropy rate.

All functions come from tpid.metrics, except the AR order selection, which is re-implemented with one
Levinson-Durbin recursion (identical Yule-Walker innovation variances and BIC as tpid.metrics.gaussian_predictive_info,
p_max = 40; about 30x faster). Computed for every epoch x channel that passed the artefact screen.
Output: results/paper_v2/sleep/per_epoch/<sub>_metrics.npz  (arrays n_epochs x n_channels, NaN where not kept)
"""
import os, sys, time, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleep_v2_common as C
import tpid
from tpid import metrics as M
from joblib import Parallel, delayed

P_MAX = 40
KEYS = ["tau_e", "tau_int", "lzc", "exponent", "offset", "ap_r2", "ar_order", "pred_info", "entropy_rate",
        "rel_delta", "rel_theta", "rel_alpha", "rel_sigma", "rel_beta", "rel_gamma",
        "logpow_delta", "logpow_theta", "logpow_alpha", "logpow_sigma", "logpow_beta", "logpow_gamma"]


def ar_pred_info(x, p_max=P_MAX):
    """BIC-selected AR order and Gaussian predictive information (bits) by Levinson-Durbin on the biased ACF."""
    n = len(x); r = tpid.acf(x, p_max)
    a = np.zeros(p_max + 1); e = 1.0; best, best_p, best_e = np.inf, 1, 1.0
    for p in range(1, p_max + 1):
        k = (r[p] - np.dot(a[1:p], r[p - 1:0:-1])) / e
        a_new = a.copy(); a_new[p] = k; a_new[1:p] = a[1:p] - k * a[p - 1:0:-1]; a = a_new
        e = e * (1 - k * k)
        if e <= 0:
            continue
        ic = n * np.log(e * np.var(x)) + p * np.log(n)
        if ic < best:
            best, best_p, best_e = ic, p, e
    pred = -0.5 * np.log2(max(best_e, 1e-300))
    return best_p, pred, 0.5 * np.log2(2 * np.pi * np.e) - pred


def epoch_metrics(x):
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out.update(M.acf_timescale(tpid.acf(x, C.MAXLAG), C.FS))
        out["lzc"] = M.lzc(x)
        out.update(M.spectral_exponent(x, C.FS))
        p, pi, er = ar_pred_info(x); out.update(ar_order=p, pred_info=pi, entropy_rate=er)
        out.update(M.band_powers(x, C.FS))
    return [out[k] for k in KEYS]


def _chunk(E):
    return [epoch_metrics(e) for e in E]


def run_subject(sub, out_dir, n_jobs=6, channels=None):
    T = np.load(os.path.join(C.OUT, "per_epoch", f"{sub}_tpid.npz"))
    reason, i0 = T["reason"], T["i0"]; ne, nc = reason.shape
    X, ev = C.load_recording(sub)
    res = np.full((ne, nc, len(KEYS)), np.nan)
    for c in (range(nc) if channels is None else channels):
        ki = np.where(reason[:, c] == 0)[0]
        if len(ki) == 0:
            continue
        E = C.epochs_array(X[c], i0[ki])
        parts = np.array_split(np.arange(len(ki)), max(1, min(n_jobs * 4, len(ki) // 8)))
        outs = Parallel(n_jobs=n_jobs)(delayed(_chunk)(E[p]) for p in parts)
        res[ki, c] = np.array([r for o in outs for r in o], float)
    np.savez_compressed(os.path.join(out_dir, f"{sub}_metrics.npz"), stage=T["stage"], reason=reason,
                        channels=np.array(C.CHANNELS), keys=np.array(KEYS),
                        **{k: res[:, :, j].astype(np.float32) for j, k in enumerate(KEYS)})
    return int((reason == 0).sum())


if __name__ == "__main__":
    out_dir = os.path.join(C.OUT, "per_epoch")
    for sub in (sys.argv[1:] or C.SUBJECTS):
        t0 = time.time(); n = run_subject(sub, out_dir); print(sub, n, "epoch-channels", round(time.time() - t0, 1), "s", flush=True)
