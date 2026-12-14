"""Summaries of the v2 sleep tPID: screening table, subject x channel x stage x lag-pair summaries, floors.

Outputs (results/paper_v2/sleep/):
  screening_table.csv          epochs kept / rejected per subject x channel x stage and reason
  tpid_stage_summary.csv       screened (primary) set: mean and median of every measure, floor, signal-to-floor
  tpid_stage_summary_unscreened.csv   same on all scored epochs with non-zero variance (sensitivity analysis)
  multilag_stage_summary.csv   predictive information and O-information over the 8 primary lags
"""
import os, sys, warnings, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleep_v2_common as C

REASONS = {0: "kept", 1: "non_eeg", 2: "amplitude", 3: "line", 4: "far_floor"}
MEASURES = ["total", "R", "U1", "U2", "S", "S_frac", "coinfo", "coinfo_norm", "R_share", "U_share", "S_share",
            "numit_R", "numit_S"]
MIN_EPOCHS = 5


def load_tpid(sub):
    d = dict(np.load(os.path.join(C.OUT, "per_epoch", f"{sub}_tpid.npz")))
    return derive(d)


def derive(d):
    """Add the derived per-epoch measures (float64) to a per-epoch dict."""
    R, S, tot = d["R"].astype(float), d["S"].astype(float), d["total"].astype(float)
    U = d["U1"].astype(float) + d["U2"].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        d["S_frac"] = np.where(S + R > 0, S / (S + R), np.nan)
        d["coinfo"] = R - S
        d["coinfo_norm"] = np.where(tot > 0, (R - S) / tot, np.nan)
        d["R_share"] = np.where(tot > 0, R / tot, np.nan)
        d["U_share"] = np.where(tot > 0, U / tot, np.nan)
        d["S_share"] = np.where(tot > 0, S / tot, np.nan)
    return d


def screening_table():
    rows = []
    for sub in C.SUBJECTS:
        d = np.load(os.path.join(C.OUT, "per_epoch", f"{sub}_tpid.npz"))
        for c, ch in enumerate(C.CHANNELS):
            for k, nm in C.STAGES.items():
                m = d["stage"] == k
                r = dict(subject=sub, channel=ch.replace("PSG_", ""), stage=nm, n_scored=int(m.sum()))
                for code, rn in REASONS.items():
                    r[f"n_{rn}"] = int((d["reason"][m, c] == code).sum())
                r["frac_kept"] = r["n_kept"] / max(r["n_scored"], 1)
                rows.append(r)
    return pd.DataFrame(rows)


def stage_summary(screened=True):
    rows, ml = [], []
    suffix = "scr" if screened else "all"
    for sub in C.SUBJECTS:
        d = load_tpid(sub)
        for c, ch in enumerate(C.CHANNELS):
            ok = (d["reason"][:, c] == 0) if screened else (d["I1"][:, c, 0] > 0)   # unscreened: every epoch with non-zero variance
            for k, nm in C.STAGES.items():
                m = ok & (d["stage"] == k)
                if m.sum() < MIN_EPOCHS:
                    continue
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fl = {a: float(np.nanmean(d[f"floor_{a}_{suffix}"][m, c])) for a in ("total", "R", "S")}
                    base = dict(subject=sub, channel=ch.replace("PSG_", ""), stage=nm, n_epochs=int(m.sum()))
                    ml.append(dict(base, **{f"{q}_mean": float(np.nanmean(d[f"ml8_{q}"][m, c])) for q in ("pred_info", "tc", "dtc", "oinfo")},
                                   oinfo_norm_mean=float(np.nanmean(d["ml8_oinfo"][m, c] / d["ml8_pred_info"][m, c]))))
                    mean = {q: np.nanmean(d[q][m, c], 0) for q in MEASURES}
                    med = {q: np.nanmedian(d[q][m, c], 0) for q in MEASURES}
                for j, (l1, l2) in enumerate(zip(d["l1"], d["l2"])):
                    r = dict(base, l1=int(l1), l2=int(l2), l1_ms=1e3 * l1 / C.FS, l2_ms=1e3 * l2 / C.FS,
                             grid="primary" if l2 <= 128 else "control")
                    for q in MEASURES:
                        r[f"{q}_mean"] = float(mean[q][j]); r[f"{q}_median"] = float(med[q][j])
                    r["S_frac_rom"] = r["S_mean"] / (r["S_mean"] + r["R_mean"]) if (r["S_mean"] + r["R_mean"]) > 0 else np.nan
                    for a in ("total", "R", "S"):
                        r[f"floor_{a}"] = fl[a]; r[f"sfr_{a}"] = r[f"{a}_mean"] / fl[a] if fl[a] > 0 else np.nan
                    rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(ml)


if __name__ == "__main__":
    screening_table().to_csv(os.path.join(C.OUT, "screening_table.csv"), index=False)
    s, ml = stage_summary(True)
    s.to_csv(os.path.join(C.OUT, "tpid_stage_summary.csv"), index=False)
    ml.to_csv(os.path.join(C.OUT, "multilag_stage_summary.csv"), index=False)
    s, ml = stage_summary(False)
    s.to_csv(os.path.join(C.OUT, "tpid_stage_summary_unscreened.csv"), index=False)
    ml.to_csv(os.path.join(C.OUT, "multilag_stage_summary_unscreened.csv"), index=False)
