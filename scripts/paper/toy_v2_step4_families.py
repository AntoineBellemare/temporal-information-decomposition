"""Toy v2, step 4: toy families that separate temporal PID from standard time-series metrics.

Families (sampling rate taken as 250 Hz so that band power and the aperiodic exponent are defined; N = 15000 samples = 60 s,
20 realisations per member):
  i    AR(1), phi swept
  ii   AR(2) processes matched to AR(1) phi=0.9 on ONE standard metric: (a) lag-1 autocorrelation, (b) Gaussian predictive
       information / entropy rate, (c) 1/e autocorrelation time, (d) Lempel-Ziv complexity (calibrated by simulation)
  iii  1/f^beta noise (knee at 0.002 cycles/sample = 0.5 Hz), beta swept
  iv   10-Hz oscillation plus 1/f^beta background: (a) oscillatory power fraction swept at beta = 1.5, (b) beta swept at power fraction 0.2
  v    matched-spectrum pairs: copula-normalised nonlinear process versus its gaussianized (phase-randomised) surrogate

Outputs (results/paper_v2/toy/): step4_matched_params.csv, step4_families_raw.csv, step4_families_summary.csv,
step4_discriminability.csv, step4_matched_spectrum_tests.csv
"""
import os, sys, time, json
import numpy as np, pandas as pd
from scipy import optimize, signal as sps, stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy_v2_common as C
import tpid
from tpid import theory, metrics

FS, N, N_REP, N_JOBS = 250.0, 15000, 20, 6
PAIRS = [(1, 2), (2, 4), (5, 10), (10, 20)]
LAGS = sorted({l for p in PAIRS for l in p})
KNEE = 0.002
SFRAC_FLOOR = 0.01                                     # bits; S/(S+R) reported only where S + R exceeds this
OSC = theory.ar2_from_oscillation(25, 0.97)                        # 10 Hz at 250 Hz
OSC_SD = float(np.sqrt(np.sum(sps.lfilter([1.0], np.r_[1.0, -OSC], np.r_[1.0, np.zeros(49999)]) ** 2)))


def measures(x, rng=None, with_ksg=False):
    out = {}
    rho = tpid.acf(x, 2000)
    ts = metrics.acf_timescale(rho, FS)
    out["tau_e_ms"], out["tau_int_ms"] = 1e3 * ts["tau_e"], 1e3 * ts["tau_int"]
    out["acf_lag1"] = rho[1]
    out["lzc"] = metrics.lzc(x)
    bp = metrics.band_powers(x, FS)
    for b in ("delta", "theta", "alpha", "beta", "gamma"):
        out[f"rel_{b}"] = bp[f"rel_{b}"]
    out["exponent"] = metrics.spectral_exponent(x, FS)["exponent"]
    gp = metrics.gaussian_predictive_info(x)
    out["pred_info_ar"], out["entropy_rate"], out["ar_order"] = gp["pred_info"], gp["entropy_rate"], gp["ar_order"]
    g = tpid.tpid_gaussian(x, LAGS)
    gi = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(g["l1"], g["l2"]))}
    for l1, l2 in PAIRS:
        i = gi[(l1, l2)]
        for q, lab in (("total", "total"), ("R", "R"), ("S", "S"), ("coinfo", "coinfo")):
            out[f"gc_{lab}_{l1}_{l2}"] = float(g[q][i])
        sr = float(g["S"][i] + g["R"][i])                     # S/(S+R) is undefined when both atoms are at the estimator floor
        out[f"gc_Sfrac_{l1}_{l2}"] = float(g["S"][i]) / sr if sr > SFRAC_FLOOR else np.nan
    ml = tpid.multilag_info(tpid.acf(tpid.copnorm(x), 6), [1, 2, 3, 4, 5, 6])
    out["gc_pred6"], out["gc_oinfo6"] = ml["pred_info"], ml["oinfo"]
    if with_ksg:
        xs = x[:5000]
        for l1, l2 in PAIRS[:2]:
            a = tpid.ksg_tpid(xs, l1, l2, k=4, rng=rng)
            for q, lab in (("total", "total"), ("R", "R"), ("S", "S"), ("coinfo", "coinfo")):
                out[f"ksg_{lab}_{l1}_{l2}"] = float(a[q])
        xc = tpid.copnorm(xs); n = len(xc) - 3
        S = np.column_stack([xc[3 - l: 3 - l + n] for l in (1, 2, 3)])
        out["ksg_pred3"] = float(tpid.ksg_mi(S, xc[3:], 4, rng))
    return out


def generate(spec, rng):
    k = spec["kind"]
    if k == "ar":
        return C.gen_ar(spec["coefs"], N, rng)
    if k == "powerlaw":
        return C.gen_powerlaw(N, spec["beta"], KNEE, rng)
    if k == "mix":
        w = spec["w"]
        return np.sqrt(1 - w) * C.gen_powerlaw(N, spec["beta"], KNEE, rng) + np.sqrt(w) * C.gen_ar(OSC, N, rng) / OSC_SD
    raise ValueError(k)


def theory_acf(spec, max_lag):
    k = spec["kind"]
    if k == "ar":
        return theory.ar_acf(spec["coefs"], max_lag)
    if k == "powerlaw":
        return C.powerlaw_acf(spec["beta"], KNEE, max_lag)
    if k == "mix":
        return (1 - spec["w"]) * C.powerlaw_acf(spec["beta"], KNEE, max_lag) + spec["w"] * theory.ar_acf(OSC, max_lag)
    return None


def fam_task(family, member, spec, rep, seed_seq):
    rng = np.random.default_rng(seed_seq)
    if spec["kind"] == "proc":
        x = C.PROCESSES[spec["name"]][1](N, rng)
        rows = []
        for lab, s in (("data", tpid.copnorm(x)), ("surrogate", tpid.gaussianized_surrogate(x, rng))):
            rows.append(dict(family=family, member=member, series=lab, rep=rep, **measures(s, rng, with_ksg=True)))
        return rows
    x = generate(spec, rng)
    return [dict(family=family, member=member, series="data", rep=rep, **measures(x, rng))]


def lzc_mean(coefs, seeds, n=N):
    return float(np.mean([metrics.lzc(C.gen_ar(coefs, n, np.random.default_rng(s))) for s in seeds]))


def build_members():
    fam = []
    for phi in (0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99):
        fam.append(("i_ar1", f"phi={phi}", dict(kind="ar", coefs=[phi], x=phi)))
    # ---- matched sets (reference AR(1) phi = 0.9)
    ref = 0.9; matched = []
    for a2 in (-0.8, -0.5, -0.2, 0.0, 0.3, 0.6):
        matched.append(("ii_a_match_acf1", a2, ref * (1 - a2)))
    for a2 in (-0.9, -0.6, -0.3, 0.0, 0.3):
        matched.append(("ii_b_match_predinfo", a2, float(np.sqrt(max((1 - a2) ** 2 - (1 - a2) * (1 - ref ** 2) / (1 + a2), 0.0)))))
    tau_ref = metrics.acf_timescale(ref ** np.arange(0, 400.0))["tau_e"]
    for a2 in (-0.6, -0.3, 0.0, 0.3):
        if a2 == 0.0:
            a1 = ref
        else:
            def f(a1):
                te = metrics.acf_timescale(theory.ar_acf([a1, a2], 400))["tau_e"]
                return (te if np.isfinite(te) else 1e6) - tau_ref
            a1 = optimize.brentq(f, 0.05, 1 - a2 - 1e-3, xtol=1e-6)
        matched.append(("ii_c_match_tau_e", a2, float(a1)))
    seeds = list(range(900, 912))
    lz_ref = lzc_mean([ref], seeds)
    for a2 in (-0.6, -0.3, 0.0, 0.3):
        if a2 == 0.0:
            a1 = ref
        else:
            lo, hi = 0.05, 1 - a2 - 1e-3
            for _ in range(14):                                     # bisection with common random numbers; LZc decreases with a1
                mid = 0.5 * (lo + hi)
                if lzc_mean([mid, a2], seeds) > lz_ref:
                    lo = mid
                else:
                    hi = mid
            a1 = 0.5 * (lo + hi)
        matched.append(("ii_d_match_lzc", a2, float(a1)))
    rows = []
    for setname, a2, a1 in matched:
        coefs = [a1] if a2 == 0.0 else [a1, a2]
        rho = theory.ar_acf(coefs, 400)
        g = C.gaussian_atoms_from_acf(rho, [1, 2]).iloc[0]
        sig2 = 1.0 / np.sum(sps.lfilter([1.0], np.r_[1.0, -np.asarray(coefs)], np.r_[1.0, np.zeros(49999)]) ** 2)
        rows.append(dict(set=setname, a1=a1, a2=a2, theory_acf1=rho[1], theory_tau_e_samples=metrics.acf_timescale(rho)["tau_e"],
                         theory_pred_info=-0.5 * np.log2(sig2), theory_S_1_2=g.S, theory_R_1_2=g.R, theory_U1_1_2=g.U1, theory_U2_1_2=g.U2,
                         theory_Sfrac_1_2=(g.S / (g.S + g.R) if (g.S + g.R) > SFRAC_FLOOR else np.nan), theory_total_1_2=g.total,
                         lzc_calibration_reference=lz_ref if setname.endswith("lzc") else np.nan))
        fam.append((setname, f"a2={a2}", dict(kind="ar", coefs=coefs, x=a2)))
    pd.DataFrame(rows).to_csv(os.path.join(C.OUT, "step4_matched_params.csv"), index=False)
    for beta in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        fam.append(("iii_powerlaw", f"beta={beta}", dict(kind="powerlaw", beta=beta, x=beta)))
    for w in (0.0, 0.05, 0.1, 0.2, 0.4, 0.6):
        fam.append(("iv_a_osc_power", f"w={w}", dict(kind="mix", w=w, beta=1.5, x=w)))
    for beta in (0.5, 1.0, 1.5, 2.0, 2.5):
        fam.append(("iv_b_osc_exponent", f"beta={beta}", dict(kind="mix", w=0.2, beta=beta, x=beta)))
    for name in ("logistic", "henon", "logistic_noise", "henon_noise", "xgv", "ar2_cubed", "sine"):
        fam.append(("v_matched_spectrum", name, dict(kind="proc", name=name, x=np.nan)))
    return fam


if __name__ == "__main__":
    t0 = time.time()
    fam = build_members(); print("members", len(fam), round(time.time() - t0)); sys.stdout.flush()
    ss = np.random.SeedSequence(20261114)
    tasks = [(f, m, spec, r, s) for (f, m, spec), sq in zip(fam, ss.spawn(len(fam))) for r, s in enumerate(sq.spawn(N_REP))]
    order = np.random.default_rng(0).permutation(len(tasks))            # balance shards
    res = C.pmap("toy_v2_step4_families", "fam_task", [tasks[i] for i in order], N_JOBS, "fam")
    raw = pd.DataFrame([r for rows in res for r in rows])
    xval = {(f, m): spec["x"] for f, m, spec in fam}
    raw["x"] = [xval[(f, m)] for f, m in zip(raw.family, raw.member)]
    raw = raw.sort_values(["family", "x", "member", "series", "rep"]).reset_index(drop=True)
    raw.to_csv(os.path.join(C.OUT, "step4_families_raw.csv"), index=False)
    meas = [c for c in raw.columns if c not in ("family", "member", "series", "rep", "x")]
    g = raw.groupby(["family", "member", "x", "series"], dropna=False)[meas].agg(["mean", "std"])
    g.columns = [f"{'mean' if s == 'mean' else 'sd'}_{q}" for q, s in g.columns]; g = g.reset_index(); g["n_rep"] = N_REP; g["n_samples"] = N
    cnt = raw.groupby(["family", "member", "x", "series"], dropna=False)[[c for c in meas if "Sfrac" in c]].count().add_prefix("n_valid_").reset_index()
    g = g.merge(cnt, on=["family", "member", "x", "series"], how="left")
    # analytic Gaussian tPID for the Gaussian families
    th = []
    for f, m, spec in fam:
        rho = theory_acf(spec, 20)
        if rho is None:
            continue
        df = C.gaussian_atoms_from_acf(rho, LAGS).set_index(["l1", "l2"])
        d = dict(family=f, member=m)
        for l1, l2 in PAIRS:
            r = df.loc[(l1, l2)]
            d.update({f"theory_total_{l1}_{l2}": r.total, f"theory_R_{l1}_{l2}": r.R, f"theory_S_{l1}_{l2}": r.S,
                      f"theory_Sfrac_{l1}_{l2}": (r.S / (r.S + r.R) if (r.S + r.R) > SFRAC_FLOOR else np.nan),
                      f"theory_coinfo_{l1}_{l2}": r.coinfo})
        ml = tpid.multilag_info(rho, [1, 2, 3, 4, 5, 6]); d["theory_pred6"], d["theory_oinfo6"] = ml["pred_info"], ml["oinfo"]
        th.append(d)
    g = g.merge(pd.DataFrame(th), on=["family", "member"], how="left")
    g.sort_values(["family", "x", "member", "series"]).to_csv(os.path.join(C.OUT, "step4_families_summary.csv"), index=False)

    # discriminability: range of member means over pooled within-member SD
    rec = []
    for f, d in raw[raw.series == "data"].groupby("family"):
        if f == "v_matched_spectrum":
            continue
        for q in meas:
            if q == "ar_order" or d[q].isna().all():
                continue
            mm = d.groupby("member")[q].mean(); sd = np.sqrt(d.groupby("member")[q].var(ddof=1).mean())
            rec.append(dict(family=f, measure=q, min_member_mean=mm.min(), max_member_mean=mm.max(), pooled_within_sd=sd,
                            range_over_sd=(mm.max() - mm.min()) / sd if sd > 0 else np.nan, n_members=len(mm), n_rep=N_REP))
    pd.DataFrame(rec).to_csv(os.path.join(C.OUT, "step4_discriminability.csv"), index=False)

    # matched-spectrum paired tests
    rec = []
    v = raw[raw.family == "v_matched_spectrum"]
    for m, d in v.groupby("member"):
        a = d[d.series == "data"].set_index("rep"); b = d[d.series == "surrogate"].set_index("rep")
        for q in meas:
            if q == "ar_order" or a[q].isna().all():
                continue
            diff = (a[q] - b[q]).dropna()
            if len(diff) < 5:
                continue
            try:
                p = float(stats.wilcoxon(diff).pvalue) if np.any(np.abs(diff) > 0) else 1.0
            except ValueError:
                p = 1.0
            sdd = diff.std(ddof=1)
            rec.append(dict(process=m, measure=q, mean_data=a[q].mean(), mean_surrogate=b[q].mean(), mean_diff=diff.mean(), sd_diff=sdd,
                            cohen_dz=diff.mean() / sdd if sdd > 0 else 0.0, max_abs_diff=np.abs(diff).max(), wilcoxon_p=p, n_pairs=len(diff)))
    T = pd.DataFrame(rec)
    T["p_holm_within_process"] = np.nan
    for m, idx in T.groupby("process").groups.items():
        p = T.loc[idx, "wilcoxon_p"].values; o = np.argsort(p); adj = np.empty(len(p)); run = 0.0
        for rank, j in enumerate(o):
            run = max(run, min(1.0, (len(p) - rank) * p[j])); adj[j] = run
        T.loc[idx, "p_holm_within_process"] = adj
    T.to_csv(os.path.join(C.OUT, "step4_matched_spectrum_tests.csv"), index=False)
    print("done", round(time.time() - t0), "s")
