"""Toy v2, step 3 (data): autocorrelation-contrast analyses.

  step3_ar1_scaling.csv          T5: AR(1) redundancy and total information against -1/2 log2(1 - rho(l)^2)
  step3_osc_maps_analytic.csv    T6: Gaussian closed-form atoms on the full lag-pair grid (noisy sinusoid ACF model, AR(2) oscillator)
  step3_osc_tauscan.csv          T6: pairs (tau, 2 tau): analytic, exact-mixture truth (sinusoid) and simulated estimates
  step3_sine_truth_map.csv       T6: exact (mixture) atoms of the noisy sinusoid for all pairs of lags 1..20
  step3_sine_noise_scale.csv     T6: how the noise level sets the scale of I12 and S (generic vs collinear pairs)
  step3_phiid_sine_scan.csv      response-letter note: MMI PhiID atoms of the noisy sinusoid across tau
  step3_acf_pacf_maps.csv        T4: ACF, PACF and Gaussian R / S maps for AR(1), AR(2) oscillator, 1/f noise
  step3_acf_pacf_curves.csv
"""
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy_v2_common as C
import tpid
from tpid import theory

OUT = C.OUT
Q = ["I1", "I2", "total", "R", "U1", "U2", "S", "coinfo"]
T, SD = C.SINE_T, C.SINE_SD


def pacf_from_acf(rho, kmax):
    """Partial autocorrelation (lags 0..kmax) by the Durbin-Levinson recursion."""
    pac = np.zeros(kmax + 1); pac[0] = 1.0
    phi = np.zeros((kmax + 1, kmax + 1))
    for k in range(1, kmax + 1):
        num = rho[k] - np.sum(phi[k - 1, 1:k] * rho[1:k][::-1])
        den = 1.0 - np.sum(phi[k - 1, 1:k] * rho[1:k])
        phi[k, k] = num / den
        phi[k, 1:k] = phi[k - 1, 1:k] - phi[k, k] * phi[k - 1, 1:k][::-1]
        pac[k] = phi[k, k]
    return pac


def scan_task(name, rep, seed_seq):
    rng = np.random.default_rng(seed_seq)
    x = C.PROCESSES[name][1](10000, rng); rows = []
    lags = list(range(1, 41))
    for est, cop in (("gaussian_raw", False), ("gaussian_copula", True)):
        df = tpid.to_frame(tpid.tpid_gaussian(x, lags, copula=cop)); df = df[df.l2 == 2 * df.l1]
        for _, r in df.iterrows():
            rows.append(dict(process=name, rep=rep, estimator=est, tau=int(r.l1), **{q: float(r[q]) for q in Q}))
    if rep < 10:
        for tau in range(1, 21):
            a = tpid.ksg_tpid(x, tau, 2 * tau, k=4, rng=rng)
            rows.append(dict(process=name, rep=rep, estimator="ksg", tau=tau, **{q: float(a[q]) for q in Q}))
    return pd.DataFrame(rows)


def truth_map_task(l1, l2, n_mc):
    t = C.sine_truth(T, SD, l1, l2, n_mc=n_mc, seed=1000 * l1 + l2)
    a = tpid.mmi_atoms(t["I1"], t["I2"], max(t["I12"], t["I1"], t["I2"]))
    return dict(l1=l1, l2=l2, **{q: float(a[q]) for q in Q}, se_I1=t["I1_se"], se_I2=t["I2_se"], se_total=t["I12_se"], n_mc=n_mc)


def ar1_task(phi, rep, seed_seq):
    rng = np.random.default_rng(seed_seq); lags = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
    x = C.gen_ar([phi], 20000, rng)
    df = tpid.to_frame(tpid.tpid_gaussian(x, lags)); df["phi"] = phi; df["rep"] = rep
    return df[["phi", "rep", "l1", "l2", "I1", "I2", "total", "R", "S", "U1"]]


if __name__ == "__main__":
    t0 = time.time(); ss = np.random.SeedSequence(20261113); s_ar, s_scan = ss.spawn(2)
    # ------------------------------------------------------------------ T5
    tasks = [(phi, r, s) for phi, sq in zip((0.5, 0.9, 0.99), s_ar.spawn(3)) for r, s in enumerate(sq.spawn(20))]
    raw = pd.concat([ar1_task(*t) for t in tasks], ignore_index=True)
    g = raw.groupby(["phi", "l1", "l2"])[["I1", "I2", "total", "R", "S", "U1"]].agg(["mean", "std"])
    g.columns = [f"{'mean' if s == 'mean' else 'sd'}_{q}" for q, s in g.columns]; g = g.reset_index()
    g["theory_I_l1"] = -0.5 * np.log2(1 - g.phi ** (2 * g.l1)); g["theory_I_l2"] = -0.5 * np.log2(1 - g.phi ** (2 * g.l2))
    g["rho_l1"], g["rho_l2"] = g.phi ** g.l1, g.phi ** g.l2
    g["n_rep"], g["n_samples"] = 20, 20000
    g.to_csv(os.path.join(OUT, "step3_ar1_scaling.csv"), index=False)

    # ------------------------------------------------------------------ T6 analytic maps
    LAG = list(range(1, 41))
    acfs = {"sine": theory.noisy_sine_acf(T, SD ** 2, 40), "ar2_osc": theory.ar_acf(C.AR2_OSC, 40)}
    maps = []
    for name, rho in acfs.items():
        df = C.gaussian_atoms_from_acf(rho, LAG); df["process"] = name; maps.append(df)
    maps = pd.concat(maps, ignore_index=True); maps.to_csv(os.path.join(OUT, "step3_osc_maps_analytic.csv"), index=False)
    pd.DataFrame({"lag": np.arange(41), "acf_sine": acfs["sine"], "acf_ar2_osc": acfs["ar2_osc"]}).to_csv(os.path.join(OUT, "step3_osc_acf.csv"), index=False)

    # ------------------------------------------------------------------ T6 tau scan (tau, 2 tau)
    tasks = [(nm, r, s) for nm, sq in zip(("sine", "ar2_osc"), s_scan.spawn(2)) for r, s in enumerate(sq.spawn(20))]
    raw = pd.concat(C.pmap("toy_v2_step3_data", "scan_task", tasks, 4, "scan"), ignore_index=True)
    sc = raw.groupby(["process", "estimator", "tau"])[Q].agg(["mean", "std", "count"])
    sc.columns = [f"{ {'mean': 'mean', 'std': 'sd', 'count': 'n'}[s]}_{q}" for q, s in sc.columns]; sc = sc.reset_index()
    sc["n_rep"] = sc["n_I1"]; sc = sc.drop(columns=[c for c in sc.columns if c.startswith("n_") and c != "n_rep"])
    an = maps[maps.l2 == 2 * maps.l1].rename(columns={"l1": "tau"}); an = an[an.tau <= 20]
    an = an[["process", "tau"] + Q].rename(columns={q: f"mean_{q}" for q in Q}); an["estimator"] = "analytic_gaussian_acf"
    tr = pd.DataFrame(C.pmap("toy_v2_step3_data", "truth_map_task", [(tau, 2 * tau, 200000) for tau in range(1, 21)], 4, "trscan"))
    trs = tr.rename(columns={"l1": "tau"})[["tau"] + Q + ["se_total"]].rename(columns={q: f"mean_{q}" for q in Q}); trs["process"] = "sine"; trs["estimator"] = "exact_mixture"
    pd.concat([sc, an, trs], ignore_index=True).to_csv(os.path.join(OUT, "step3_osc_tauscan.csv"), index=False)
    print("scan done", round(time.time() - t0)); sys.stdout.flush()

    # ------------------------------------------------------------------ exact map of the sinusoid, lags 1..20
    pairs = tpid.lag_pairs(range(1, 21))
    tm = pd.DataFrame(C.pmap("toy_v2_step3_data", "truth_map_task", [(a, b, 50000) for a, b in pairs], 4, "trmap"))
    tm.to_csv(os.path.join(OUT, "step3_sine_truth_map.csv"), index=False)

    # ------------------------------------------------------------------ noise sets the scale
    rec = []
    for sd in (0.05, 0.1, 0.2, 0.4, 0.8):
        rho = theory.noisy_sine_acf(T, sd ** 2, 40); a = rho[1] / np.cos(2 * np.pi / T)
        df = C.gaussian_atoms_from_acf(rho, LAG).set_index(["l1", "l2"])
        pk = df.S.idxmax()
        for lab, pr in (("generic pair (3,8)", (3, 8)), ("pair (5,10): l1 = T/4", (5, 10)), ("collinear sources (5,15): l2-l1 = T/2", (5, 15)),
                        ("collinear sources (2,12): l2-l1 = T/2", (2, 12)), (f"pair of maximal S", pk)):
            r = df.loc[pr]
            rec.append(dict(noise_sd=sd, snr=0.5 / sd ** 2, a=a, half_log2_1_plus_snr=0.5 * np.log2(1 + 0.5 / sd ** 2), pair_label=lab, l1=pr[0], l2=pr[1],
                            I1=r.I1, I2=r.I2, total=r.total, R=r.R, S=r.S, r12=r.r12))
    pd.DataFrame(rec).to_csv(os.path.join(OUT, "step3_sine_noise_scale.csv"), index=False)

    # ------------------------------------------------------------------ PhiID note (response letter)
    rho = theory.noisy_sine_acf(T, SD ** 2, 80); rec = []
    x = C.gen_sine(15000, T, SD, np.random.default_rng(42)); rho_c = tpid.acf(tpid.copnorm(x), 80)
    for model, r_ in (("raw Gaussian, theoretical ACF", rho), ("Gaussian copula, one realisation N=15000", rho_c)):
        for tau in range(1, 21):
            idx = np.arange(4) * tau; Cm = r_[np.abs(idx[:, None] - idx[None, :])]
            at = C.phiid_mmi_atoms(Cm)
            rec.append(dict(model=model, tau=tau, rho_tau=r_[tau], rho_2tau=r_[2 * tau], rho_3tau=r_[3 * tau], det_cov=np.linalg.det(Cm),
                            cond_cov=np.linalg.cond(Cm), **{k + "_bits": v for k, v in at.items()}, **{k + "_nats": v * np.log(2) for k, v in at.items()}))
    pd.DataFrame(rec).to_csv(os.path.join(OUT, "step3_phiid_sine_scan.csv"), index=False)

    # ------------------------------------------------------------------ T4: ACF / PACF / maps
    K = 30
    procs = {"AR(1), phi = 0.9": 0.9 ** np.arange(0, K + 1.0), "AR(2) oscillator (period 20, pole modulus 0.95)": theory.ar_acf(C.AR2_OSC, K),
             "1/f noise (exponent 1, knee 0.002 cycles/sample)": C.powerlaw_acf(1.0, 0.002, K)}
    cur, mp = [], []
    for name, r_ in procs.items():
        pac = pacf_from_acf(r_, K)
        cur.append(pd.DataFrame({"process": name, "lag": np.arange(K + 1), "acf": r_, "pacf": pac}))
        df = C.gaussian_atoms_from_acf(r_, list(range(1, K + 1))); df["process"] = name; mp.append(df)
    pd.concat(cur).to_csv(os.path.join(OUT, "step3_acf_pacf_curves.csv"), index=False)
    pd.concat(mp).to_csv(os.path.join(OUT, "step3_acf_pacf_maps.csv"), index=False)
    # simulation check of the 1/f closed form
    rng = np.random.default_rng(7); chk = []
    for rep in range(10):
        x = C.gen_powerlaw(50000, 1.0, 0.002, rng)
        chk.append(tpid.to_frame(tpid.tpid_gaussian(x, [1, 2, 4, 8, 16, 30])).assign(rep=rep))
    chk = pd.concat(chk).groupby(["l1", "l2"])[["total", "R", "S"]].agg(["mean", "std"]); chk.columns = [f"sim_{s}_{q}" for q, s in chk.columns]
    th = C.gaussian_atoms_from_acf(procs["1/f noise (exponent 1, knee 0.002 cycles/sample)"], [1, 2, 4, 8, 16, 30]).set_index(["l1", "l2"])[["total", "R", "S"]]
    chk.join(th.add_prefix("theory_")).reset_index().assign(n_rep=10, n_samples=50000).to_csv(os.path.join(OUT, "step3_powerlaw_check.csv"), index=False)
    print("done", round(time.time() - t0), "s")
