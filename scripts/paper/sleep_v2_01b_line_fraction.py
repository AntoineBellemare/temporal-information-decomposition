"""Pass A2: persistent narrow spectral lines (spectral-line criterion of the artefact screen).

Periodogram of each filtered 30-s epoch (1/30 Hz resolution), 2-58 Hz. A bin is a "line bin" of the epoch when its
power exceeds RATIO (20) times the median power of the bins within +-1 Hz (chance 2^-20 ~ 1e-6 per bin for an
exponentially distributed periodogram ordinate).
Recording level: a frequency bin is a PERSISTENT line of a subject x channel when it is a line bin in more than
OCC_MIN (5 %) of all scored epochs of the night; persistent bins are dilated by +-2 bins (+-0.067 Hz).
Brain rhythms (alpha, spindles) are broader than 1/30 Hz and wander in frequency, so they are not persistent lines.
Epoch level: pl_frac = power in excess of the local median, summed over the persistent bins, divided by the epoch's
total periodogram power (0.5-62 Hz). Screening uses pl_frac > 0.01.
Output: results/paper_v2/sleep/cache/<sub>_passA2.npz (pl_frac, any_line_frac, occurrence spectrum, persistent mask)
"""
import os, sys, time, numpy as np
from scipy.ndimage import median_filter, binary_dilation
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleep_v2_common as C

RATIO, OCC_MIN, LO, HI, PAD = 20.0, 0.05, 2.0, 58.0, 30


def line_excess(E, fs=C.FS):
    """Return freqs (2-58 Hz), excess power of line bins (n_ep, n_f), boolean line mask, total power per epoch."""
    freqs = np.fft.rfftfreq(E.shape[1], 1 / fs)
    P = np.abs(np.fft.rfft(E - E.mean(1, keepdims=True), axis=1)) ** 2
    k0, k1 = np.searchsorted(freqs, LO), np.searchsorted(freqs, HI)
    med = median_filter(P[:, k0 - PAD:k1 + PAD], size=(1, 2 * PAD + 1), mode="nearest")[:, PAD:-PAD]
    Pb = P[:, k0:k1]
    is_line = Pb > RATIO * (med + 1e-300)
    exc = np.where(is_line, Pb - med, 0.0)
    tot = P[:, (freqs >= 0.5) & (freqs <= 62)].sum(1) + 1e-300
    return freqs[k0:k1], exc, is_line, tot


def run_subject(sub, out_dir):
    X, ev = C.load_recording(sub)
    i0, st, row = C.epoch_index(ev, X.shape[1])
    res = {k: [] for k in ["pl_frac", "any_line_frac", "occurrence", "persistent"]}
    for c in range(len(C.CHANNELS)):
        f, exc, is_line, tot = line_excess(C.epochs_array(X[c], i0))
        occ = is_line.mean(0)
        pers = binary_dilation(occ > OCC_MIN, iterations=2)
        res["occurrence"].append(occ.astype(np.float32)); res["persistent"].append(pers)
        res["pl_frac"].append((exc[:, pers].sum(1) / tot).astype(np.float32))
        res["any_line_frac"].append((exc.sum(1) / tot).astype(np.float32))
    np.savez_compressed(os.path.join(out_dir, f"{sub}_passA2.npz"), i0=i0, stage=st, freqs=f.astype(np.float32),
                        pl_frac=np.stack(res["pl_frac"], 1), any_line_frac=np.stack(res["any_line_frac"], 1),
                        occurrence=np.stack(res["occurrence"], 0), persistent=np.stack(res["persistent"], 0))
    return len(i0)


if __name__ == "__main__":
    out_dir = os.path.join(C.OUT, "cache"); os.makedirs(out_dir, exist_ok=True)
    for sub in (sys.argv[1:] or C.SUBJECTS):
        t0 = time.time(); n = run_subject(sub, out_dir); print(sub, n, round(time.time() - t0, 1), "s", flush=True)
