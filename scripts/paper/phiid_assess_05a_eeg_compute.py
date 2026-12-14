"""PhiID assessment, step 5a: EEG pilot, per-epoch quantities (channel C3, kept epochs, 10 subjects of ds005555).

Input: cached Gaussian-copula autocorrelation functions per 30-s epoch (results/paper_v2/sleep/cache/<sub>_passA.npz,
lags 0..512 samples at 256 Hz) and the screening flags of the sleep track (per_epoch/<sub>_tpid.npz, reason == 0 = kept).
For tau in {1, 2, 4, 8, 16, 32, 64, 128} samples (3 tau <= 384 samples):
  obs      16 MMI PhiID atoms (bits) from the Toeplitz matrix built from rho(tau), rho(2tau), rho(3tau) of the epoch
  obs_smp  the same from the 4x4 sample correlation of the copula-normalised epoch embedding (the user's route applied to
           copula-normalised data; no Toeplitz constraint) - consistency check only
  floor    no-dependence floor: past pair (x(t), x(t+tau)) from the epoch, future pair (x(t+2tau), x(t+3tau)) from another kept
           epoch of the same stage at least 20 epochs (10 min) away, sample-aligned; 4x4 sample correlation; one random
           partner per epoch (seed 5000 + subject number). Epochs without an admissible partner get NaN.
  tpid     two-lag temporal PID atoms at (tau,2tau), (2tau,3tau), (tau,3tau) from the same three ACF values
Raw data are read only to build the floor and obs_smp (same preprocessing as the sleep track: sleep_v2_common).
Output: results/paper_v2/phiid/eeg_pilot_per_epoch.npz
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phiid_assess_common as PC
import sleep_v2_common as SC
import tpid

TAUS = [1, 2, 4, 8, 16, 32, 64, 128]
CH = 2                                   # PSG_C3
MIN_SEP = 20
TP_KEYS = [f"{p}_{k}" for p in ("p12", "p23", "p13") for k in ("R", "U1", "U2", "S")]


def stack(d, keys):
    return np.stack([np.asarray(d[k], float) for k in keys], -1)


def corr4(rows):
    """rows: (4, n_ep, n) -> (n_ep, 4, 4) sample correlation matrices."""
    Z = rows - rows.mean(-1, keepdims=True); Z /= np.sqrt((Z ** 2).sum(-1, keepdims=True))
    return np.einsum("iet,jet->eij", Z, Z)


def run_subject(sub):
    cache = os.path.join(SC.OUT, "cache")
    A = np.load(os.path.join(cache, f"{sub}_passA.npz")); B = np.load(os.path.join(SC.OUT, "per_epoch", f"{sub}_tpid.npz"))
    assert str(A["channels"][CH]) == "PSG_C3" and np.array_equal(A["stage"], B["stage"])
    stage = A["stage"]; rho = A["rho"][:, CH].astype(float)
    keep = (B["reason"][:, CH] == 0) & (rho[:, 0] == 1.0); ki = np.where(keep)[0]
    X, ev = SC.load_recording(sub, channels=["PSG_C3"])
    i0, st2, _ = SC.epoch_index(ev, X.shape[1]); assert np.array_equal(i0, A["i0"]) and np.array_equal(st2, stage)
    G = tpid.copnorm(SC.epochs_array(X[0], i0[ki])); del X
    rng = np.random.default_rng(5000 + int(sub.split("-")[1]))
    partner = np.full(len(ki), -1)
    for j, e in enumerate(ki):
        cand = np.where((stage[ki] == stage[e]) & (np.abs(ki - e) >= MIN_SEP))[0]
        if len(cand):
            partner[j] = rng.choice(cand)
    has = partner >= 0
    nk, nt = len(ki), len(TAUS)
    out = {k: np.full((nk, nt, d), np.nan, np.float32) for k, d in (("obs", 16), ("obs_smp", 16), ("floor", 16), ("tp", 12), ("abc", 3))}
    tot = {k: np.full((nk, nt), np.nan, np.float32) for k in ("obs", "obs_smp", "floor")}
    W = G.shape[1]
    for it, tau in enumerate(TAUS):
        a, b, c = rho[ki, tau], rho[ki, 2 * tau], rho[ki, 3 * tau]
        I = PC.mis_closed_form(a, b, c)
        out["obs"][:, it] = stack(PC.mmi_lattice(I), PC.ATOMS); tot["obs"][:, it] = I["I_xytab"]
        out["tp"][:, it] = stack(PC.tpid_three_pairs(a, b, c), TP_KEYS); out["abc"][:, it] = np.stack([a, b, c], 1)
        n = W - 3 * tau
        rows = np.stack([G[:, i * tau: n + i * tau] for i in range(4)])
        I = PC.gaussian_mis_from_cov(corr4(rows)); out["obs_smp"][:, it] = stack(PC.mmi_lattice(I), PC.ATOMS); tot["obs_smp"][:, it] = I["I_xytab"]
        P = G[partner[has]]
        rows = np.stack([G[has, 0:n], G[has, tau:n + tau], P[:, 2 * tau:n + 2 * tau], P[:, 3 * tau:n + 3 * tau]])
        I = PC.gaussian_mis_from_cov(corr4(rows)); out["floor"][has, it] = stack(PC.mmi_lattice(I), PC.ATOMS); tot["floor"][has, it] = I["I_xytab"]
    return dict(sub=np.full(nk, int(sub.split("-")[1])), epoch=ki, stage=stage[ki], **{f"atoms_{k}": out[k] for k in ("obs", "obs_smp", "floor")},
                tpid=out["tp"], abc=out["abc"], **{f"total_{k}": v for k, v in tot.items()})


if __name__ == "__main__":
    res = []
    for sub in SC.SUBJECTS:
        t0 = time.time(); res.append(run_subject(sub)); print(sub, len(res[-1]["epoch"]), round(time.time() - t0, 1), "s", flush=True)
    cat = {k: np.concatenate([r[k] for r in res]) for k in res[0]}
    np.savez_compressed(os.path.join(PC.OUT, "eeg_pilot_per_epoch.npz"), taus=np.array(TAUS), atom_names=np.array(PC.ATOMS),
                        tpid_names=np.array(TP_KEYS), **cat)
