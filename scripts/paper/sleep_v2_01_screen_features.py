"""Pass A of the v2 sleep analysis: per-epoch screening features and copula autocorrelation functions.

For every subject x channel x scored 30-s epoch (whole night) this stores
  - raw-signal diagnostics: number of distinct sample values, fraction of samples at the two most frequent values,
    mains ratios (power 49-51 Hz and 59-61 Hz relative to 1-45 Hz) on the unfiltered signal;
  - filtered-signal diagnostics: peak-to-peak amplitude, SD, narrow-line score (largest periodogram bin between 1 and
    58 Hz relative to the median of the bins within +-1 Hz, 1/30 Hz resolution) and its frequency;
  - clock-locking diagnostics: for each epoch the mean and 90th percentile of the squared correlation between its
    copula-normalised samples and the sample-aligned copula-normalised samples of every epoch >= 20 epochs (10 min) away;
  - the biased autocorrelation function of the copula-normalised epoch for lags 0..512 samples.
Output: results/paper_v2/sleep/cache/<sub>_passA.npz
"""
import os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleep_v2_common as C
import tpid, mne


def run_subject(sub, out_dir):
    raw = mne.io.read_raw_edf(C.edf_path(sub), preload=False, verbose=False)
    raw.pick(C.CHANNELS); raw.load_data(verbose=False)
    X0 = raw.get_data(); del raw
    ev = C.load_events(sub)
    i0, st, row = C.epoch_index(ev, X0.shape[1])
    ne, nc = len(i0), len(C.CHANNELS)
    freqs = np.fft.rfftfreq(C.W, 1 / C.FS)
    feats = {k: np.full((ne, nc), np.nan, np.float32) for k in
             ["n_unique", "top2_frac", "raw_sd", "line50_raw", "line60_raw", "ptp", "sd", "line_score", "line_freq",
              "far_r2_mean", "far_r2_q90", "hf_frac"]}
    rho = np.zeros((ne, nc, C.MAXLAG + 1), np.float32)
    m_ref = (freqs >= 1) & (freqs <= 45); m50 = (freqs >= 49) & (freqs <= 51); m60 = (freqs >= 59) & (freqs <= 61)
    k_lo, k_hi = np.searchsorted(freqs, 1.0), np.searchsorted(freqs, 58.0)
    for c in range(nc):
        E0 = C.epochs_array(X0[c], i0)
        for e in range(ne):
            u, cnt = np.unique(E0[e], return_counts=True)
            feats["n_unique"][e, c] = len(u); feats["top2_frac"][e, c] = np.sort(cnt)[-2:].sum() / C.W
        feats["raw_sd"][:, c] = E0.std(1)
        P0 = np.abs(np.fft.rfft(E0 - E0.mean(1, keepdims=True), axis=1)) ** 2
        ref = P0[:, m_ref].sum(1) + 1e-300
        feats["line50_raw"][:, c] = P0[:, m50].sum(1) / ref; feats["line60_raw"][:, c] = P0[:, m60].sum(1) / ref
        del E0, P0
        xf = C.preprocess(X0[c]); E = C.epochs_array(xf, i0); del xf
        feats["ptp"][:, c] = np.ptp(E, axis=1); feats["sd"][:, c] = E.std(1)
        P = np.abs(np.fft.rfft(E - E.mean(1, keepdims=True), axis=1)) ** 2
        feats["hf_frac"][:, c] = P[:, (freqs >= 30) & (freqs <= 45)].sum(1) / (P[:, m_ref].sum(1) + 1e-300)
        # narrow-line score: bin / median of +-30 neighbouring bins (+-1 Hz)
        from scipy.ndimage import median_filter
        med = median_filter(P[:, k_lo - 30:k_hi + 30], size=(1, 61), mode="nearest")[:, 30:-30]
        ratio = P[:, k_lo:k_hi] / (med + 1e-300)
        feats["line_score"][:, c] = ratio.max(1); feats["line_freq"][:, c] = freqs[k_lo + ratio.argmax(1)]
        del P, med, ratio
        ok = E.std(1) > 0
        G = np.zeros_like(E)
        G[ok] = tpid.copnorm(E[ok]); del E
        rho[ok, c] = tpid.acf(G[ok], C.MAXLAG)
        # clock locking: squared sample-aligned correlation with every epoch >= 20 epochs away
        R2 = (G @ G.T / C.W) ** 2
        idx = np.arange(ne); far = np.abs(idx[:, None] - idx[None, :]) >= 20
        R2[~far] = np.nan
        feats["far_r2_mean"][:, c] = np.nanmean(R2, 1); feats["far_r2_q90"][:, c] = np.nanpercentile(R2, 90, axis=1)
        del G, R2
    np.savez_compressed(os.path.join(out_dir, f"{sub}_passA.npz"), i0=i0, stage=st, ev_row=row, rho=rho,
                        channels=np.array(C.CHANNELS), **feats)
    return ne


if __name__ == "__main__":
    out_dir = os.path.join(C.OUT, "cache"); os.makedirs(out_dir, exist_ok=True)
    subs = sys.argv[1:] or C.SUBJECTS
    for sub in subs:
        t0 = time.time(); n = run_subject(sub, out_dir)
        print(sub, n, "epochs", round(time.time() - t0, 1), "s", flush=True)
