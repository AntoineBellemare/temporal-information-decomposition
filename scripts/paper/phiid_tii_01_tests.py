"""Tests of the original 'temporal integration' analysis (scripts/phiid/temporal_integration_index_eeg.py, unmodified).

Reproduces its pipeline with the Gaussian MMI PhiID lattice of phiid_assess_common (identical to phyid's internal
route up to the factor ln 2; see audit_route_agreement.csv) on the same data (data/test_eeg_dsi.csv, FS 300, first
30 s, z-scored, no filtering), the same delays, window (600 samples), step (30 samples) and metric definitions
(Causal_density as written, i.e. with 'str' counted twice), and then asks:

(a) Window alignment. In the script window i of delay tau is signal[i*step : i*step + W + 3 tau]; its centre moves
    later with tau. Predicted apparent lead of the longest over the shortest delay, in windows:
        3 (tau_max - tau_min) / (2 step)  = 8.9 for the script's settings.
    Variants: 'script' (as above), 'centred' (all delays share the window centre), 'common' (all delays use the same
    segment of W + 3 tau_max samples). Statistics: best offset of the lagged correlation tau_min vs tau_max
    (script's rule, offsets up to +-25), Granger F both ways (script's rule, orders 1..5).
(b) Surrogates. Global phase randomisation of the 30 s (the script's surrogate) versus windowed phase randomisation
    (2-s sqrt-Hann segments, 50 % overlap-add; keeps the spectrum's slow changes), 19 each. Statistics: mean TII,
    mean cross-delay correlation, % of time 'integrated' (z < -2 against the surrogate set, as in the script).
(c) What drives spreading and converging: Spearman correlation over time between the spread across delays (SD of
    raw values) and their mean; agreement of the windowed atoms with the closed form from the window's ACF at
    tau, 2 tau, 3 tau; a no-dependence floor (past pair and future pair from windows >= 10 s apart).
Units: bits (multiply by ln 2 for the nats of the original figures).
Outputs: results/paper_v2/phiid/tii/*.csv
"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from scipy.linalg import lstsq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phiid_assess_common as PC

OUT = os.path.join(PC.OUT, "tii"); os.makedirs(OUT, exist_ok=True)
DATA = os.path.join(PC.REPO, "data", "test_eeg_dsi.csv")
FS, DUR, W, STEP = 300, 30, 600, 30
TAUS = [2, 4, 8, 15, 30, 45, 75, 120, 180]
CHS = ["eeg-Fz", "eeg-Cz", "eeg-O1", "eeg-T3"]
CD = ["xtr", "ytr", "sty", "str", "str", "xty", "ytx", "stx"]          # as in the script ('str' twice)
GROUPS = {"Causal_density": CD, "Copy": ["xtx", "yty"], "Erasure": ["rtx", "rty"], "Storage": ["rtr", "xtx", "yty", "sts"],
          "Downward_causation": ["stx", "sty", "str"], "Upward_causation": ["xts", "yts", "rts"]}
N_SURR = 19
rng = np.random.default_rng(20261111)


def load():
    df = pd.read_csv(DATA, usecols=CHS, nrows=FS * DUR)
    return {c: (df[c].values - df[c].values.mean()) / df[c].values.std() for c in CHS}


def window_atoms(seg, tau):
    X = PC.embed(seg, tau)
    return PC.mmi_lattice(PC.gaussian_mis_from_cov(np.cov(X)))


def series(x, taus=TAUS, step=STEP, mode="script", n_windows=None):
    """dict tau -> dict atom -> array over windows (bits)."""
    tmax = max(taus)
    if n_windows is None:
        n_windows = (len(x) - W - 3 * tmax) // step
    out = {}
    for tau in taus:
        A = {k: np.zeros(n_windows) for k in PC.ATOMS}
        for i in range(n_windows):
            if mode == "script":
                s0, L = i * step, W + 3 * tau
            elif mode == "centred":
                c = i * step + (W + 3 * tmax) // 2; L = W + 3 * tau; s0 = c - L // 2
            elif mode == "common":
                s0, L = i * step, W + 3 * tmax
            at = window_atoms(x[s0:s0 + L], tau)
            for k in PC.ATOMS:
                A[k][i] = at[k]
        out[tau] = A
    return out


def metric(A, keys):
    return sum(A[k] for k in keys)


def divergence(M):
    """M: (n_tau, n_windows) raw metric. Script's normalised divergence and TII."""
    Z = np.zeros_like(M)
    for i in range(len(M)):
        sd = M[i].std()
        Z[i] = (M[i] - M[i].mean()) / sd if sd > 0 else 0
    div = Z.std(0)
    C = np.corrcoef(M); coupling = np.nanmean(C[np.triu_indices(len(M), 1)])
    return div, 1 / (1 + div), coupling


def best_offset(s, l, max_offset=25):
    s = (s - s.mean()) / (s.std() + 1e-10); l = (l - l.mean()) / (l.std() + 1e-10)
    offs = list(range(-max_offset, max_offset + 1)); cors = []
    for o in offs:
        a, b = (s[-o:], l[:o]) if o < 0 else ((s[:-o], l[o:]) if o > 0 else (s, l))
        cors.append(np.corrcoef(a, b)[0, 1] if len(a) > 10 else 0)
    cors = np.nan_to_num(np.array(cors)); j = int(np.argmax(np.abs(cors)))
    return offs[j], cors[j]


def granger(short, long_, max_order=5):
    s2l, l2s = [], []
    for order in range(1, max_order + 1):
        n = len(short) - order
        lag = lambda z: np.column_stack([z[order - i - 1:n + order - i - 1] for i in range(order)])
        for Y, own, other, store in ((long_[order:], lag(long_), lag(short), s2l), (short[order:], lag(short), lag(long_), l2s)):
            br = lstsq(own, Y)[0]; rr = np.sum((Y - own @ br) ** 2)
            both = np.column_stack([own, other]); bu = lstsq(both, Y)[0]; ru = np.sum((Y - both @ bu) ** 2)
            df2 = len(Y) - 2 * order
            store.append(((rr - ru) / order) / (ru / df2) if ru > 0 and df2 > 0 else 0)
    a, b = max(s2l), max(l2s)
    d = "short_leads" if (a > b and a > 2) else ("long_leads" if (b > a and b > 2) else "bidirectional")
    return a, b, d


def phase_surrogate(x):
    n = len(x); F = np.fft.rfft(x); ph = rng.uniform(-np.pi, np.pi, len(F)); ph[0] = 0
    if n % 2 == 0: ph[-1] = 0
    return np.fft.irfft(np.abs(F) * np.exp(1j * ph), n)


def windowed_surrogate(x, L=600):
    """Phase randomisation in 2-s sqrt-Hann segments with 50 % overlap-add (periodic Hann is COLA at hop L/2)."""
    h = L // 2; n = len(x); pad = np.concatenate([np.zeros(h), x, np.zeros(L)])
    w = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(L) / L)); y = np.zeros_like(pad)
    for s0 in range(0, len(pad) - L + 1, h):
        F = np.fft.rfft(pad[s0:s0 + L] * w); ph = rng.uniform(-np.pi, np.pi, len(F)); ph[0] = 0; ph[-1] = 0
        y[s0:s0 + L] += np.fft.irfft(np.abs(F) * np.exp(1j * ph), L) * w
    y = y[h:h + n]
    return (y - y.mean()) / y.std()


def raw_matrix(S, keys):
    return np.array([metric(S[t], keys) for t in TAUS])


def main():
    X = load(); rows_a, rows_b, rows_c, rows_f = [], [], [], []
    predicted = 3 * (max(TAUS) - min(TAUS)) / (2 * STEP)
    for ch in CHS:
        x = X[ch]
        S = {m: series(x, mode=m) for m in ("script", "centred", "common")}
        for m, Sm in S.items():
            for gname, keys in GROUPS.items():
                M = raw_matrix(Sm, keys)
                off, r = best_offset(M[0], M[-1]); a, b, d = granger(M[0], M[-1])
                div, tii, coup = divergence(M)
                rows_a.append(dict(channel=ch, alignment=m, metric=gname, best_offset_windows=off, best_corr=r,
                                   predicted_offset_script=-predicted if m == "script" else 0.0,
                                   granger_short_to_long=a, granger_long_to_short=b, direction=d,
                                   mean_tii=tii.mean(), mean_cross_tau_corr=coup))
        # (a2) formula check on this channel: vary step and delay range (script alignment, Causal_density)
        for step in (15, 30, 60):
            for taus in (TAUS, [2, 4, 8, 15, 30, 45, 75, 90]):
                Sm = series(x, taus=taus, step=step, mode="script")
                M = np.array([metric(Sm[t], CD) for t in taus]); off, r = best_offset(M[0], M[-1], max_offset=40)
                rows_a.append(dict(channel=ch, alignment=f"script_step{step}_taumax{max(taus)}", metric="Causal_density",
                                   best_offset_windows=off, best_corr=r,
                                   predicted_offset_script=-3 * (max(taus) - min(taus)) / (2 * step)))
        # (b) surrogates, script alignment as in the original analysis
        real = {g: divergence(raw_matrix(S["script"], k)) for g, k in GROUPS.items()}
        surr = {"global": {g: [] for g in GROUPS}, "windowed": {g: [] for g in GROUPS}}
        lead = {"global": [], "windowed": []}
        for kind, fn in (("global", phase_surrogate), ("windowed", windowed_surrogate)):
            for s in range(N_SURR):
                Ss = series(fn(x), mode="script")
                for g, k in GROUPS.items():
                    M = raw_matrix(Ss, k); surr[kind][g].append(divergence(M))
                    if g == "Causal_density":
                        off, r = best_offset(M[0], M[-1]); a, b, d = granger(M[0], M[-1]); lead[kind].append((off, r, a, b, d))
        for kind in surr:
            for g in GROUPS:
                divs = np.array([v[0] for v in surr[kind][g]]); mu = divs.mean(0); sd = np.maximum(divs.std(0), 1e-3)
                z = (real[g][0] - mu) / sd
                rows_b.append(dict(channel=ch, metric=g, surrogate=kind, n_surrogates=N_SURR,
                                   real_mean_tii=real[g][1].mean(), surr_mean_tii=np.mean([v[1].mean() for v in surr[kind][g]]),
                                   surr_tii_p05=np.percentile([v[1].mean() for v in surr[kind][g]], 5),
                                   surr_tii_p95=np.percentile([v[1].mean() for v in surr[kind][g]], 95),
                                   real_cross_tau_corr=real[g][2], surr_cross_tau_corr=np.mean([v[2] for v in surr[kind][g]]),
                                   surr_cross_tau_corr_p05=np.percentile([v[2] for v in surr[kind][g]], 5),
                                   surr_cross_tau_corr_p95=np.percentile([v[2] for v in surr[kind][g]], 95),
                                   pct_integrated=100 * np.mean(z < -2), pct_fragmented=100 * np.mean(z > 2)))
            offs = np.array([v[0] for v in lead[kind]]); dirs = [v[4] for v in lead[kind]]
            rows_b.append(dict(channel=ch, metric="Causal_density_lead", surrogate=kind, n_surrogates=N_SURR,
                               surr_best_offset_median=float(np.median(offs)), surr_best_offset_min=int(offs.min()),
                               surr_best_offset_max=int(offs.max()), surr_frac_long_leads=float(np.mean([d == "long_leads" for d in dirs])),
                               surr_granger_l2s_median=float(np.median([v[3] for v in lead[kind]])),
                               surr_granger_s2l_median=float(np.median([v[2] for v in lead[kind]]))))
        # (c) spread versus level, closed form from the window ACF, floor
        Sc = S["script"]
        for g, keys in GROUPS.items():
            M = raw_matrix(Sc, keys); spread = M.std(0); level = M.mean(0); absl = np.abs(M).mean(0)
            rho_s, p_s = spearmanr(spread, absl)
            lo = spread <= np.percentile(spread, 10)
            rows_c.append(dict(channel=ch, metric=g, spearman_spread_vs_mean_abs=rho_s, p=p_s,
                               spearman_spread_vs_mean=spearmanr(spread, level)[0],
                               mean_abs_level_lowest10pct_spread=absl[lo].mean(), mean_abs_level_all=absl.mean(),
                               level_percentile_of_converged=100 * np.mean(absl[lo].mean() > absl)))
        n_windows = (len(x) - W - 3 * max(TAUS)) // STEP
        for tau in TAUS:
            acf_atoms = {k: np.zeros(n_windows) for k in PC.ATOMS}; fl = []
            for i in range(n_windows):
                seg = x[i * STEP: i * STEP + W + 3 * tau]; z = (seg - seg.mean()) / seg.std(); n = len(z)
                r = [np.dot(z[:n - k], z[k:]) / n for k in (tau, 2 * tau, 3 * tau)]
                at = PC.atoms_from_acf(*r)
                for k in PC.ATOMS: acf_atoms[k][i] = at[k]
                j = (i + (10 * FS) // STEP) % n_windows   # partner window >= 10 s away (circular within the 30 s)
                if abs(j - i) * STEP < 10 * FS: continue
                Ei = PC.embed(seg, tau); Ej = PC.embed(x[j * STEP: j * STEP + W + 3 * tau], tau)
                fl.append(PC.mmi_lattice(PC.gaussian_mis_from_cov(np.cov(np.vstack([Ei[:2], Ej[2:]])))))
            for g, keys in GROUPS.items():
                smp = metric(Sc[tau], keys); cf = metric(acf_atoms, keys)
                fv = np.array([metric(f, keys) for f in fl])
                rows_f.append(dict(channel=ch, tau=tau, metric=g, mean_bits=smp.mean(), sd_over_time_bits=smp.std(),
                                   r_sample_vs_acf_closed_form=pearsonr(smp, cf)[0], max_abs_diff_bits=np.max(np.abs(smp - cf)),
                                   floor_mean_bits=fv.mean(), floor_p95_bits=np.percentile(fv, 95), floor_p05_bits=np.percentile(fv, 5),
                                   frac_windows_within_floor_p05_p95=np.mean((smp >= np.percentile(fv, 5)) & (smp <= np.percentile(fv, 95)))))
        print(ch, "done", flush=True)
    pd.DataFrame(rows_a).to_csv(os.path.join(OUT, "tii_alignment.csv"), index=False)
    pd.DataFrame(rows_b).to_csv(os.path.join(OUT, "tii_surrogates.csv"), index=False)
    pd.DataFrame(rows_c).to_csv(os.path.join(OUT, "tii_spread_vs_level.csv"), index=False)
    pd.DataFrame(rows_f).to_csv(os.path.join(OUT, "tii_closed_form_and_floor.csv"), index=False)
    json.dump(dict(predicted_offset_script=-predicted, FS=FS, W=W, STEP=STEP, TAUS=TAUS, N_SURR=N_SURR), open(os.path.join(OUT, "tii_params.json"), "w"))


if __name__ == "__main__":
    main()
