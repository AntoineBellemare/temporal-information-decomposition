"""Pass B of the v2 sleep analysis: artefact screening, Gaussian-copula temporal PID, NuMIT, multi-lag measures, floor.

Screening rule (per epoch x channel; the first matching reason is recorded):
  1 non_eeg     raw signal is two-level or flat: > 50 % of raw samples at the two most frequent values, or SD < 1 uV
                (calibration square wave / disconnected input)
  2 amplitude   peak-to-peak amplitude of the filtered epoch > 500 uV
  3 line        persistent narrow-line power fraction > 1 % (see sleep_v2_01b_line_fraction.py)
  4 far_floor   epoch-level no-dependence floor: mean squared sample-aligned correlation between the copula-normalised
                epoch and all surviving epochs >= 20 epochs (10 min) away > 0.02 (clean recordings never exceed 0.010)
  0 kept
Measures (bits) for every pair of lags (1,2,4,...,128 samples = primary grid; 256 and 512 = negative control):
  I1, I2, total, R, U1, U2, S (MMI), NuMIT quantiles of R and S; per epoch over the 8 primary lags: predictive
  information, total correlation, dual total correlation, O-information.
No-dependence floor: tpid.far_window_floor on the copula-normalised epochs (sources from two same-stage epochs >= 20
kept epochs away), averaged over 5 random draws, for the screened set and for the unscreened set (all scored epochs
with non-zero variance).
Output: results/paper_v2/sleep/per_epoch/<sub>_tpid.npz
"""
import os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleep_v2_common as C
import tpid

PTP_MAX, PL_MAX, FAR_MAX, MIN_SEP, N_FLOOR = 500e-6, 0.01, 0.02, 20, 5
REASONS = {0: "kept", 1: "non_eeg", 2: "amplitude", 3: "line", 4: "far_floor"}
NUMIT = tpid.GaussianNuMIT(n_null=20000, seed=0)


def floor_atoms(G, labels, seed):
    """Mean over N_FLOOR draws of the far-window floor atoms per epoch (NaN where no valid pair exists)."""
    acc = {k: [] for k in ("total", "R", "S", "U1", "U2")}
    for j in range(N_FLOOR):
        f = tpid.far_window_floor(G, labels, min_sep=MIN_SEP, rng=np.random.default_rng(seed + j))
        for k in acc:
            acc[k].append(f[k])
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return {k: np.nanmean(np.stack(v), 0) for k, v in acc.items()}


def run_subject(sub, out_dir):
    cache = os.path.join(C.OUT, "cache")
    A = np.load(os.path.join(cache, f"{sub}_passA.npz")); A2 = np.load(os.path.join(cache, f"{sub}_passA2.npz"))
    stage, i0 = A["stage"], A["i0"]; ne, nc = len(stage), len(C.CHANNELS)
    X, ev = C.load_recording(sub)
    i0b, stb, _ = C.epoch_index(ev, X.shape[1]); assert np.array_equal(i0, i0b) and np.array_equal(stage, stb)
    reason = np.zeros((ne, nc), np.int8)
    r1 = (A["top2_frac"] > 0.5) | (A["sd"] < 1e-6); r2 = A["ptp"] > PTP_MAX; r3 = A2["pl_frac"] > PL_MAX
    reason[r3] = 3; reason[r2] = 2; reason[r1] = 1
    far_surv = np.full((ne, nc), np.nan, np.float32)
    fl = {f"floor_{k}_{v}": np.full((ne, nc), np.nan, np.float32) for k in ("total", "R", "S", "U1", "U2") for v in ("scr", "all")}
    sidx = int(sub.split("-")[1])
    for c in range(nc):
        E = C.epochs_array(X[c], i0)
        valid = E.std(1) > 0
        G = np.zeros_like(E); G[valid] = tpid.copnorm(E[valid]); del E
        keep = reason[:, c] == 0
        ki = np.where(keep)[0]
        if len(ki) > 1:
            R2 = (G[ki] @ G[ki].T / C.W) ** 2
            far = np.abs(ki[:, None] - ki[None, :]) >= MIN_SEP
            R2[~far] = np.nan
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore"); fm = np.nanmean(R2, 1)
            far_surv[ki, c] = fm
            reason[ki[fm > FAR_MAX], c] = 4
        keep = reason[:, c] == 0; ki = np.where(keep)[0]
        if len(ki) > 2:
            f = floor_atoms(G[ki], stage[ki], 1000 * sidx + 10 * c)
            for k in f: fl[f"floor_{k}_scr"][ki, c] = f[k]
        vi = np.where(valid)[0]
        f = floor_atoms(G[vi], stage[vi], 500000 + 1000 * sidx + 10 * c)
        for k in f: fl[f"floor_{k}_all"][vi, c] = f[k]
        del G
    del X
    rho = A["rho"].astype(float)                                   # (ne, nc, 513)
    res = tpid.tpid_from_acf(rho, C.LAGS_ALL)                      # arrays (ne, nc, 45)
    out = {k: res[k].astype(np.float32) for k in ("I1", "I2", "total", "R", "U1", "U2", "S")}
    out["numit_R"] = NUMIT.quantile_R(res["R"], res["total"]).astype(np.float32)
    out["numit_S"] = NUMIT.quantile_S(res["S"], res["total"]).astype(np.float32)
    ml = {k: np.full((ne, nc), np.nan, np.float32) for k in ("pred_info", "tc", "dtc", "oinfo")}
    for e in range(ne):
        for c in range(nc):
            if rho[e, c, 0] == 1.0:
                m = tpid.multilag_info(rho[e, c], C.LAGS_PRIMARY)
                for k in ml: ml[k][e, c] = m[k]
    np.savez_compressed(os.path.join(out_dir, f"{sub}_tpid.npz"), stage=stage, i0=i0, reason=reason, far_r2_surv=far_surv,
                        l1=res["l1"], l2=res["l2"], channels=np.array(C.CHANNELS),
                        **out, **{f"ml8_{k}": v for k, v in ml.items()}, **fl)
    return ne, {REASONS[k]: int((reason == k).sum()) for k in REASONS}


if __name__ == "__main__":
    out_dir = os.path.join(C.OUT, "per_epoch"); os.makedirs(out_dir, exist_ok=True)
    for sub in (sys.argv[1:] or C.SUBJECTS):
        t0 = time.time(); n, r = run_subject(sub, out_dir); print(sub, n, r, round(time.time() - t0, 1), "s", flush=True)
