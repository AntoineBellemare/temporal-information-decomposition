"""Toy v2, step 1: propositions confirmed numerically and audit of the v1 toy numbers.

Outputs (results/paper_v2/toy/): step1_prop1_markov.csv, step1_prop2_gaussian.csv, step1_coinfo_oinfo.csv,
step1_stationarity.csv, step1_v1_audit.csv, step1_v1_hier_compare.csv, step1_v1_ar2_compare.csv,
step1_headline_synergy_vs_acf.csv
"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy_v2_common as C
import tpid
from tpid import theory

OUT = C.OUT
LAGS8 = list(range(1, 9))
PAIRS8 = tpid.lag_pairs(LAGS8)

# =============================================================================== Proposition 1
rows = []
def add(proc, kind, order, vals, n=None):
    v = pd.DataFrame(vals)
    rows.append(dict(process=proc, markov_order=order, method=kind, n_samples=n, n_pairs=len(v),
                     max_S=v.S.max(), max_U2=v.U2.max(), max_abs_cmi_far_given_near=np.abs(v.cmi).max(),
                     min_total=v.total.min(), max_total=v.total.max()))

# (a) exact binary chains
pb_copy = C.block_pmf(lambda past: 0.95 if past[0] else 0.05, 1, 9)
ex = [C.exact_discrete_atoms(pb_copy, *p) for p in PAIRS8]
add("noisy COPY p=0.05", "exact pmf (MMI)", 1, [dict(S=e["S"], U2=e["U2"], cmi=e["cmi_far_given_near"], total=e["total"]) for e in ex])
add("noisy COPY p=0.05", "exact pmf (I_min)", 1, [dict(S=e["S_imin"], U2=e["U2_imin"], cmi=e["cmi_far_given_near"], total=e["total"]) for e in ex])
pb_asym = C.block_pmf(lambda past: 0.9 if past[0] else 0.3, 1, 9)           # asymmetric binary chain
ex = [C.exact_discrete_atoms(pb_asym, *p) for p in PAIRS8]
add("asymmetric binary chain (P11=0.9, P01=0.3)", "exact pmf (MMI)", 1, [dict(S=e["S"], U2=e["U2"], cmi=e["cmi_far_given_near"], total=e["total"]) for e in ex])
add("asymmetric binary chain (P11=0.9, P01=0.3)", "exact pmf (I_min)", 1, [dict(S=e["S_imin"], U2=e["U2_imin"], cmi=e["cmi_far_given_near"], total=e["total"]) for e in ex])

# (b) exact random non-reversible 4-state chain
rng = np.random.default_rng(11)
P = rng.dirichlet(np.ones(4) * 0.5, size=4)
w, v = np.linalg.eig(P.T); pi = np.real(v[:, np.argmin(np.abs(w - 1))]); pi /= pi.sum()
vals = []
for l1, l2 in PAIRS8:
    Pa, Pb = np.linalg.matrix_power(P, l2 - l1), np.linalg.matrix_power(P, l1)
    p_far_near_y = pi[:, None, None] * Pa[:, :, None] * Pb[None, :, :]       # (far, near, y)
    q = C.triplet_info(np.transpose(p_far_near_y, (1, 0, 2)))
    a = tpid.mmi_atoms(q["I1"], q["I2"], q["I12"])
    vals.append(dict(S=float(a["S"]), U2=float(a["U2"]), cmi=q["cmi_y_s2_given_s1"], total=q["I12"]))
add("random 4-state chain (non-reversible)", "exact pmf (MMI)", 1, vals)

# (c) Gaussian AR(1): closed form
for phi in (0.5, 0.9, 0.99):
    df = C.gaussian_atoms_from_acf(phi ** np.arange(0, 9.0), LAGS8)
    cmi = -0.5 * np.log2(1 - df.pc_far_given_near ** 2)
    add(f"AR(1) phi={phi}", "closed form (Gaussian MMI)", 1, dict(S=df.S, U2=df.U2, cmi=cmi, total=df.total))

# (d) simulation checks, N = 1e6
N = 1_000_000
x = C.gen_copy(N, 0.05, np.random.default_rng(1))
vals = [tpid.discrete_tpid(x, l1, l2, 2) for l1, l2 in PAIRS8]
add("noisy COPY p=0.05", "simulation, plug-in", 1, [dict(S=float(a["S"]), U2=float(a["U2"]), cmi=float(a["total"] - a["I1"]), total=float(a["total"])) for a in vals], N)
x = C.gen_ar([0.9], N, np.random.default_rng(2))
df = tpid.to_frame(tpid.tpid_gaussian(x, LAGS8))
add("AR(1) phi=0.9", "simulation, Gaussian copula", 1, dict(S=df.S, U2=df.U2, cmi=df.total - df.I1, total=df.total), N)

# (e) counter-examples of order 2 (the proposition must fail)
pb_xor = C.block_pmf(lambda past: 0.95 if (past[0] ^ past[1]) else 0.05, 2, 9)
ex = [C.exact_discrete_atoms(pb_xor, *p) for p in PAIRS8]
add("noisy XOR p=0.05", "exact pmf (MMI)", 2, [dict(S=e["S"], U2=e["U2"], cmi=e["cmi_far_given_near"], total=e["total"]) for e in ex])
a_osc = theory.ar2_from_oscillation(20, 0.95)
df = C.gaussian_atoms_from_acf(theory.ar_acf(a_osc, 8), LAGS8)
add("AR(2) oscillator (period 20, r=0.95)", "closed form (Gaussian MMI)", 2,
    dict(S=df.S, U2=df.U2, cmi=-0.5 * np.log2(1 - df.pc_far_given_near ** 2), total=df.total))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "step1_prop1_markov.csv"), index=False)

# =============================================================================== Proposition 2
rng = np.random.default_rng(5)
rec = []
for i in range(20000):
    A = rng.standard_normal((3, 3)); Cm = A @ A.T; d = np.sqrt(np.diag(Cm)); Cm = Cm / np.outer(d, d)   # order (S1, S2, T)
    r1, r2, r12 = Cm[0, 2], Cm[1, 2], Cm[0, 1]
    i1, i2, i12 = (float(v) for v in tpid.gaussian_triplet_mi(r1, r2, r12))
    a = tpid.mmi_atoms(i1, i2, i12)
    ld = lambda idx: np.linalg.slogdet(Cm[np.ix_(idx, idx)])[1] / np.log(2)
    i12_det = 0.5 * (ld([0, 1]) + ld([2]) - ld([0, 1, 2]))                  # independent log-det route
    pc_far, pc_near = C.partial_corr(r2, r1, r12), C.partial_corr(r1, r2, r12)
    s_formula = -0.5 * np.log2(1 - pc_far ** 2) if i1 >= i2 else -0.5 * np.log2(1 - pc_near ** 2)
    rec.append(dict(r1=r1, r2=r2, r12=r12, near_dominant=i1 >= i2, S_mmi=float(a["S"]), S_partial_corr=s_formula,
                    I12_closed=i12, I12_logdet=i12_det))
p2 = pd.DataFrame(rec)
cap = 0.5 * np.log2(1.0 / tpid.core.EPS)                       # tpid clips 1 - R^2 at EPS = 1e-12, i.e. MI <= 19.93 bits
ok = p2.I12_logdet < cap - 0.01
summ2 = dict(n_random_triplets=len(p2), n_capped_by_tpid_clip=int((~ok).sum()), tpid_mi_cap_bits=float(cap),
             n_near_dominant=int(p2.near_dominant[ok].sum()), n_far_dominant=int((~p2.near_dominant[ok]).sum()),
             max_abs_S_minus_partialcorr_formula=float(np.abs(p2.S_mmi - p2.S_partial_corr)[ok].max()),
             max_abs_I12_closed_minus_logdet=float(np.abs(p2.I12_closed - p2.I12_logdet)[ok].max()),
             max_abs_err_near_dominant=float(np.abs(p2.S_mmi - p2.S_partial_corr)[ok & p2.near_dominant].max()),
             max_abs_err_far_dominant=float(np.abs(p2.S_mmi - p2.S_partial_corr)[ok & ~p2.near_dominant].max()),
             max_I12_logdet_bits=float(p2.I12_logdet.max()))
# AR(2): S(1,2) equals -1/2 log2(1 - pacf(2)^2) with pacf(2) = a2 whenever |rho1| >= |rho2|
ar2chk = []
for a1, a2 in [(0.7, 0.1), (0.5, 0.3), (0.3, 0.5), (0.1, 0.7), (0.4, 0.4), tuple(a_osc)]:
    rho = theory.ar_acf([a1, a2], 2)
    d = C.gaussian_atoms_from_acf(rho, [1, 2]).iloc[0]
    ar2chk.append(dict(a1=a1, a2=a2, rho1=rho[1], rho2=rho[2], near_dominant=bool(d.I1 >= d.I2), S=d.S,
                       S_from_pacf2=-0.5 * np.log2(1 - a2 ** 2), pc_far_given_near=d.pc_far_given_near, pc_near_given_far=d.pc_near_given_far,
                       S_from_swapped=-0.5 * np.log2(1 - d.pc_near_given_far ** 2)))
pd.DataFrame(ar2chk).to_csv(os.path.join(OUT, "step1_prop2_ar2_pacf.csv"), index=False)
pd.DataFrame([summ2]).to_csv(os.path.join(OUT, "step1_prop2_gaussian.csv"), index=False)

# =============================================================================== co-information / O-information
rec = []
procs_g = {"AR(1) phi=0.9": 0.9 ** np.arange(0, 9.0), "AR(2) oscillator": theory.ar_acf(a_osc, 8),
           "noisy sinusoid (ACF)": theory.noisy_sine_acf(20, 0.04, 8)}
for name, rho in procs_g.items():
    df = C.gaussian_atoms_from_acf(rho, LAGS8)
    o2 = np.array([tpid.multilag_info(rho, [a, b])["oinfo"] for a, b in zip(df.l1, df.l2)])
    rec.append(dict(process=name, model="Gaussian closed form", n_pairs=len(df),
                    max_abs_coinfo_minus_R_minus_S=float(np.abs(df.coinfo - (df.R - df.S)).max()),
                    max_abs_coinfo_minus_oinfo=float(np.abs(df.coinfo - o2).max())))
for name, pb in {"noisy COPY": pb_copy, "noisy XOR": pb_xor}.items():
    ex = [C.exact_discrete_atoms(pb, *p) for p in PAIRS8]
    o2 = [C.exact_discrete_multilag(pb, p)["oinfo"] for p in PAIRS8]
    rec.append(dict(process=name, model="exact pmf", n_pairs=len(ex),
                    max_abs_coinfo_minus_R_minus_S=max(abs(e["coinfo"] - (e["R"] - e["S"])) for e in ex),
                    max_abs_coinfo_minus_oinfo=max(abs(e["coinfo"] - o) for e, o in zip(ex, o2)),
                    max_abs_coinfo_minus_R_minus_S_imin=max(abs(e["coinfo"] - (e["R_imin"] - e["S_imin"])) for e in ex)))
pd.DataFrame(rec).to_csv(os.path.join(OUT, "step1_coinfo_oinfo.csv"), index=False)

# =============================================================================== stationarity
rec = []
x = C.gen_ar(a_osc, 200000, np.random.default_rng(3)); xc = tpid.copnorm(x); rho_hat = tpid.acf(xc, 8)
errs = []
for l1, l2 in PAIRS8:
    s1, s2, y = tpid.lagged_triplet(xc, l1, l2)
    Cm = np.corrcoef(np.vstack([s1, s2, y]))
    errs.append(max(abs(Cm[0, 2] - rho_hat[l1]), abs(Cm[1, 2] - rho_hat[l2]), abs(Cm[0, 1] - rho_hat[l2 - l1])))
rec.append(dict(check="triplet correlations equal ACF at (l1, l2, l2-l1); AR(2) oscillator, N=200000, 28 pairs",
                value=float(max(errs)), note="max abs difference between directly computed triplet correlations and sample ACF"))
for name, rho in procs_g.items():
    df = C.gaussian_atoms_from_acf(rho, LAGS8).set_index(["l1", "l2"])
    d = [abs(df.loc[(l1, l2), "coinfo"] - df.loc[(l2 - l1, l2), "coinfo"]) for l1, l2 in PAIRS8 if l2 - l1 != l1 and (l2 - l1, l2) in df.index]
    dS = [abs(df.loc[(l1, l2), "S"] - df.loc[(l2 - l1, l2), "S"]) for l1, l2 in PAIRS8 if l2 - l1 != l1 and (l2 - l1, l2) in df.index]
    rec.append(dict(check=f"Gaussian co-information symmetric under l1 -> l2-l1; {name}", value=float(max(d)),
                    note=f"max abs difference over {len(d)} pairs; the same comparison for S gives {max(dS):.4f} bits (S is not symmetric)"))
pd.DataFrame(rec).to_csv(os.path.join(OUT, "step1_stationarity.csv"), index=False)

# =============================================================================== v1 audit
def v1_noisy_copy(n, noise_prob, seed=42):            # verbatim logic of v1 generate_noisy_copy_process
    np.random.seed(seed); x = np.zeros(n, dtype=int); x[0] = np.random.randint(2)
    for t in range(1, n):
        x[t] = 1 - x[t - 1] if np.random.rand() < noise_prob else x[t - 1]
    return x
def v1_copy(n, seed=42):                              # v1 generate_copy_process (5% re-draw, i.e. 2.5% flips)
    np.random.seed(seed); x = np.zeros(n, dtype=int); x[0] = np.random.randint(2)
    for t in range(1, n):
        x[t] = np.random.randint(2) if np.random.rand() < 0.05 else x[t - 1]
    return x
def v1_xor(n, seed=42):                               # v1 generate_xor_process (no noise term)
    np.random.seed(seed); x = np.zeros(n, dtype=int); x[0] = np.random.randint(2); x[1] = np.random.randint(2)
    for t in range(2, n):
        x[t] = x[t - 1] ^ x[t - 2]
    return x
def v1_hier(n=20000, seed=42):
    np.random.seed(seed); x = np.zeros(n, dtype=int)
    for i in range(7):
        x[i] = np.random.randint(2)
    for t in range(7, n):
        r = np.random.rand()
        if r < 0.6: x[t] = x[t - 1]
        elif r < 0.9: x[t] = x[t - 5] ^ x[t - 6]
        else: x[t] = np.random.randint(2)
    return x
def v1_ar2(n, a1, a2, noise_std=0.5, seed=42):
    np.random.seed(seed); x = np.zeros(n); x[0] = np.random.randn(); x[1] = np.random.randn()
    for t in range(2, n):
        x[t] = a1 * x[t - 1] + a2 * x[t - 2] + noise_std * np.random.randn()
    return x
def v1_discretize(x, n_bins=4):
    bins = np.percentile(x, np.linspace(0, 100, n_bins + 1)); bins[0] -= 1e-10; bins[-1] += 1e-10
    return np.digitize(x, bins[1:-1])
A = lambda d: {k: float(d[k]) for k in ("R", "U1", "U2", "S", "total", "I1", "I2")}

V1 = pd.read_csv(os.path.join(C.REPO, "results", "pid", "toy_systems", "logic_gates.csv")).set_index("process")
audit = []
# --- COPY
ex = C.exact_discrete_atoms(pb_copy, 1, 2)
rep = A(tpid.discrete_tpid(v1_noisy_copy(10000, 0.05), 1, 2, 2))
sims = pd.DataFrame([A(tpid.discrete_tpid(C.gen_copy(10000, 0.05, r), 1, 2, 2)) for r in C.seeds(500, 101)])
audit.append(dict(item="COPY, 5% flips, lags (1,2), N=10000", v1_R=V1.loc["copy_noise_0.05", "redundancy"], v1_U1=V1.loc["copy_noise_0.05", "unique_0"],
                  v1_U2=V1.loc["copy_noise_0.05", "unique_1"], v1_S=V1.loc["copy_noise_0.05", "synergy"],
                  exact_R=ex["R"], exact_U1=ex["U1"], exact_U2=ex["U2"], exact_S=ex["S"],
                  reproduced_R=rep["R"], reproduced_S=rep["S"], sim_mean_R=sims.R.mean(), sim_sd_R=sims.R.std(ddof=1),
                  sim_mean_S=sims.S.mean(), sim_sd_S=sims.S.std(ddof=1), n_sim=len(sims),
                  verdict="agrees with theory within sampling error",
                  reason=f"v1 R is {(V1.loc['copy_noise_0.05','redundancy'] - sims.R.mean()) / sims.R.std(ddof=1):+.2f} SD from the mean of 500 simulated realisations; exact I1 = 1-H(0.05), I2 = 1-H(0.095)"))
pb_c2 = C.block_pmf(lambda past: 0.975 if past[0] else 0.025, 1, 3); ex = C.exact_discrete_atoms(pb_c2, 1, 2)
rep = A(tpid.discrete_tpid(v1_copy(10000), 1, 2, 2))
audit.append(dict(item="'copy_noisy' (v1 generate_copy_process), lags (1,2), N=10000", v1_R=V1.loc["copy_noisy", "redundancy"], v1_U1=V1.loc["copy_noisy", "unique_0"],
                  v1_U2=V1.loc["copy_noisy", "unique_1"], v1_S=V1.loc["copy_noisy", "synergy"],
                  exact_R=ex["R"], exact_U1=ex["U1"], exact_U2=ex["U2"], exact_S=ex["S"], reproduced_R=rep["R"], reproduced_S=rep["S"],
                  verdict="agrees with theory; label is inaccurate",
                  reason="the generator re-draws the bit with probability 0.05, which is a flip probability of 0.025, not '95% copy / 5% flip'; exact values use p=0.025"))
# --- XOR
rep = A(tpid.discrete_tpid(v1_xor(10000), 1, 2, 2)); xx = v1_xor(10000)
ex = C.exact_discrete_atoms(pb_xor, 1, 2)
p3 = np.zeros((2, 2, 2)); 
for s1, s2, y in [(1, 0, 1), (1, 1, 0), (0, 1, 1)]:      # the three triples visited by the period-3 orbit 0,1,1,...
    p3[s1, s2, y] = 1 / 3
q = C.triplet_info(p3); det = tpid.mmi_atoms(q["I1"], q["I2"], q["I12"])
sims = pd.DataFrame([A(tpid.discrete_tpid(C.gen_xor(10000, 0.05, r), 1, 2, 2)) for r in C.seeds(200, 102)])
audit.append(dict(item="XOR 'with 5% noise', lags (1,2), N=10000", v1_R=V1.loc["xor", "redundancy"], v1_U1=V1.loc["xor", "unique_0"],
                  v1_U2=V1.loc["xor", "unique_1"], v1_S=V1.loc["xor", "synergy"],
                  exact_R=ex["R"], exact_U1=ex["U1"], exact_U2=ex["U2"], exact_S=ex["S"],
                  reproduced_R=rep["R"], reproduced_S=rep["S"], sim_mean_R=sims.R.mean(), sim_sd_R=sims.R.std(ddof=1),
                  sim_mean_S=sims.S.mean(), sim_sd_S=sims.S.std(ddof=1), n_sim=len(sims),
                  verdict="CONFLICT: v1 numbers are those of the noise-free process",
                  reason=(f"v1 generate_xor_process has no noise term; the deterministic recurrence falls on the period-3 orbit (0,1,1) "
                          f"(first 9 symbols with seed 42: {''.join(map(str, xx[:9]))}), which visits 3 of 4 source states; its exact atoms are "
                          f"R = log2(3) - 4/3 = {float(det['R']):.4f}, S = 2/3 = {float(det['S']):.4f}. With any flip probability p > 0 the chain "
                          f"is ergodic with a uniform stationary distribution, so I1 = I2 = 0, R = 0 and S = 1 - H(p) = {ex['S']:.4f} for p = 0.05. "
                          f"The v1 text 'adding 5% noise partially corrects this, leaving spurious redundancy (0.25 bits)' is therefore wrong.")))
e13 = C.exact_discrete_atoms(pb_xor, 1, 3)
audit.append(dict(item="XOR claim: 'knowing either past point alone provides no information' / 'creates no pairwise correlations'",
                  exact_R=e13["R"], exact_U1=e13["U1"], exact_U2=e13["U2"], exact_S=e13["S"],
                  verdict="CONFLICT for lag 3 and its multiples",
                  reason=(f"x_t = x_(t-3) XOR b_t XOR b_(t-1): the noisy XOR process has pairwise correlation (1-2p)^2 = {0.9 ** 2:.2f} and "
                          f"I(x_t; x_(t-3)) = 1 - H(2p(1-p)) = {e13['I2']:.4f} bits at lag 3 (exact atoms shown are for lags (1,3)); the claim holds only for lags 1 and 2")))
# --- hierarchical
V1h = pd.read_csv(os.path.join(C.REPO, "results", "pid", "toy_systems", "hierarchical_timescales.csv"))
pb_h = C.block_pmf(C.hier_p1, 6, 8)
xh = v1_hier()
sims = []
for r in C.seeds(200, 103):
    xs = C.gen_hier(20000, r)
    sims.append({(l1, l2): A(tpid.discrete_tpid(xs, l1, l2, 2)) for l1, l2 in tpid.lag_pairs(range(1, 8))})
hrows = []
for _, r in V1h.iterrows():
    l1, l2 = int(r.lag1), int(r.lag2); ex = C.exact_discrete_atoms(pb_h, l1, l2); rp = A(tpid.discrete_tpid(xh, l1, l2, 2))
    sd = {k: np.std([s[(l1, l2)][k] for s in sims], ddof=1) for k in ("R", "S", "U1")}
    mn = {k: np.mean([s[(l1, l2)][k] for s in sims]) for k in ("R", "S", "U1")}
    hrows.append(dict(l1=l1, l2=l2, v1_R=r.redundancy, v1_U1=r.unique_0, v1_U2=r.unique_1, v1_S=r.synergy,
                      exact_R=ex["R"], exact_U1=ex["U1"], exact_U2=ex["U2"], exact_S=ex["S"], exact_I1=ex["I1"], exact_I2=ex["I2"], exact_total=ex["total"],
                      exact_coinfo=ex["coinfo"], reproduced_R=rp["R"], reproduced_S=rp["S"],
                      sim_mean_R=mn["R"], sim_sd_R=sd["R"], sim_mean_S=mn["S"], sim_sd_S=sd["S"], n_sim=len(sims),
                      z_R=(r.redundancy - ex["R"]) / sd["R"], z_S=(r.synergy - ex["S"]) / sd["S"]))
H = pd.DataFrame(hrows); H.to_csv(os.path.join(OUT, "step1_v1_hier_compare.csv"), index=False)
pk_R, pk_S = H.loc[H.exact_R.idxmax()], H.loc[H.exact_S.idxmax()]
audit.append(dict(item="Hierarchical process, 21 lag pairs, N=20000", v1_R=0.0929, v1_S=0.0370, exact_R=pk_R.exact_R, exact_S=pk_S.exact_S,
                  verdict="numbers agree with theory; interpretation of the redundancy map needs qualification",
                  reason=(f"exact peaks: R = {pk_R.exact_R:.4f} at ({int(pk_R.l1)},{int(pk_R.l2)}), S = {pk_S.exact_S:.4f} at ({int(pk_S.l1)},{int(pk_S.l2)}); "
                          f"max |v1 - exact| = {np.abs(H.v1_R - H.exact_R).max():.4f} (R), {np.abs(H.v1_S - H.exact_S).max():.4f} (S); "
                          f"max |z| = {np.abs(H.z_R).max():.2f} (R), {np.abs(H.z_S).max():.2f} (S) against the SD of 200 simulated realisations. "
                          f"Under MMI, R(l1,l2) = min(I1,I2) = I(x_t; x_(t-l2)) for every pair here, so the 'redundancy map' is the pairwise "
                          f"auto-mutual-information at the far lag and carries no pair-specific information; exact S is non-zero at pairs other than (5,6) "
                          f"(e.g. S(5,7) = {float(H[(H.l1 == 5) & (H.l2 == 7)].exact_S.iloc[0]):.4f}, S(4,6) = {float(H[(H.l1 == 4) & (H.l2 == 6)].exact_S.iloc[0]):.4f}).")))
# seed check: distribution of the far-lag auto-MI over 300 seeds of the v1 generator
sv = np.array([[float(tpid.discrete_tpid(v1_hier(seed=sd), 1, l, 2)["I2"]) for l in (2, 5, 6, 7)] for sd in range(300)])
pd.DataFrame(sv, columns=["I_lag2", "I_lag5", "I_lag6", "I_lag7"]).assign(seed=range(300)).to_csv(os.path.join(OUT, "step1_v1_hier_seed_check.csv"), index=False)
audit.append(dict(item="Hierarchical process: v1 redundancy at far lags (single realisation, seed 42)", v1_R=0.0132, exact_R=float(H[(H.l1 == 5) & (H.l2 == 6)].exact_R.iloc[0]),
                  sim_mean_R=sv[:, 2].mean(), sim_sd_R=sv[:, 2].std(ddof=1), n_sim=300,
                  verdict="does not reproduce across seeds (single-seed outlier, not a bias)",
                  reason=(f"I(x_t; x_(t-6)) = R(.,6): v1 0.0132 vs exact {float(H[(H.l1 == 5) & (H.l2 == 6)].exact_R.iloc[0]):.4f}; over 300 seeds of the v1 generator the mean is "
                          f"{sv[:, 2].mean():.4f} (SD {sv[:, 2].std(ddof=1):.4f}) and seed 42 ranks {int((sv[:, 2] < sv[42, 2]).sum()) + 1} of 300 from the bottom "
                          f"(lag 5: rank {int((sv[:, 1] < sv[42, 1]).sum()) + 1}; lag 7: rank {int((sv[:, 3] < sv[42, 3]).sum()) + 1}). v1 reported single realisations without error bars.")))
# --- AR(2) sweep
V1a = pd.read_csv(os.path.join(C.REPO, "results", "pid", "toy_systems", "ar_processes.csv"))
arows = []
for _, r in V1a.iterrows():
    a1, a2 = r.a1, r.a2
    g = C.gaussian_atoms_from_acf(theory.ar_acf([a1, a2], 2), [1, 2]).iloc[0]
    rp = A(tpid.discrete_tpid(v1_discretize(v1_ar2(10000, a1, a2)), 1, 2, 4))
    big = A(tpid.binned_tpid(C.gen_ar([a1, a2], 4_000_000, np.random.default_rng(int(1000 * a1 + 10 * a2))), 1, 2, 4, correction="none"))
    sm = pd.DataFrame([A(tpid.binned_tpid(C.gen_ar([a1, a2], 10000, rr), 1, 2, 4, correction="none")) for rr in C.seeds(100, int(7000 + 100 * a1 + a2 * 10))])
    arows.append(dict(a1=a1, a2=a2, rho1=g.r1, rho2=g.r2, v1_R=r.redundancy, v1_U1=r.unique_0, v1_U2=r.unique_1, v1_S=r.synergy,
                      v1_total=r.redundancy + r.unique_0 + r.unique_1 + r.synergy,
                      reproduced_R=rp["R"], reproduced_S=rp["S"],
                      gauss_R=g.R, gauss_U1=g.U1, gauss_U2=g.U2, gauss_S=g.S, gauss_total=g.total,
                      bin4_asym_R=big["R"], bin4_asym_U1=big["U1"], bin4_asym_U2=big["U2"], bin4_asym_S=big["S"], bin4_asym_total=big["total"],
                      bin4_N1e4_mean_S=sm.S.mean(), bin4_N1e4_sd_S=sm.S.std(ddof=1), bin4_N1e4_mean_R=sm.R.mean(), bin4_N1e4_sd_R=sm.R.std(ddof=1),
                      bin4_N1e4_mean_total=sm.total.mean(), n_sim=len(sm)))
AR = pd.DataFrame(arows); AR.to_csv(os.path.join(OUT, "step1_v1_ar2_compare.csv"), index=False)
audit.append(dict(item="AR(2) coefficient sweep (4 quantile bins, lags (1,2), N=10000)",
                  verdict="qualitative claim holds; magnitudes are estimator-specific and understate the information",
                  reason=(f"which unique atom is non-zero follows sign(|rho1|-|rho2|) = sign(a1-a2) for a1,a2>0, a1+a2<1 "
                          f"(rho2-rho1 = (a2-a1)(1-a1-a2)/(1-a2)); under MMI one of U1,U2 is always exactly 0, so 'balanced unique contributions' at a1=a2 means both are 0. "
                          f"4-bin totals are {100 * (AR.bin4_asym_total / AR.gauss_total).min():.0f}-{100 * (AR.bin4_asym_total / AR.gauss_total).max():.0f}% of the Gaussian closed-form totals "
                          f"(asymptotic 4-bin value from N=4e6); v1 S ranges {AR.v1_S.min():.3f}-{AR.v1_S.max():.3f} vs closed-form {AR.gauss_S.min():.3f}-{AR.gauss_S.max():.3f} bits; "
                          f"closed form: S(1,2) = -1/2 log2(1-a2^2) when |rho1| >= |rho2|.")))
audit.append(dict(item="Headline 'temporal synergy is independent of (linear) autocorrelation' (v1 abstract, Sec. 3.5, conclusion)",
                  verdict="CONFLICT with theory as worded",
                  reason=("For a Gaussian process (and for any Gaussian-copula estimate, which is what v1 used for the sinusoid) every atom is a closed-form function "
                          "of the autocorrelation function at lags l1, l2 and l2-l1 (Proposition 2). Synergy can be large where the autocorrelation at ONE lag is zero, "
                          "but it is zero when the target is uncorrelated with both sources, and it is fully determined by the ACF. The v1 value sts = 1.95 bits equals "
                          "2 x I(x_t; x_(t+T/2)) under MMI double counting (see step3_phiid_note.md).")))
audit.append(dict(item="Logistic map: 'discrete estimation reveals richer dynamics' / recommendation 'use discrete estimation for nonlinear claims'",
                  verdict="CONFLICT with Proposition 1 for the undiscretised process",
                  reason=("The logistic map is a deterministic first-order Markov process: x_t is a function of x_(t-1), so I(x_t; x_(t-l2) | x_(t-l1)) = 0 and S = U2 = 0 "
                          "for every lag pair. Synergy measured after coarse binning belongs to the binned (non-Markov) symbol sequence; see step2 binned-resolution table.")))
pd.DataFrame(audit).to_csv(os.path.join(OUT, "step1_v1_audit.csv"), index=False)

# =============================================================================== headline: S versus single-lag autocorrelation
rec = []
LAG = list(range(1, 41))
cases = {"noisy sinusoid (T=20, sd 0.2; Gaussian ACF model)": theory.noisy_sine_acf(20, 0.04, 40),
         "AR(2) oscillator (T=20, r=0.95)": theory.ar_acf(a_osc, 40),
         "1/f noise (beta=1, knee 0.002)": C.powerlaw_acf(1.0, 0.002, 40),
         "AR(1) phi=0.9": 0.9 ** np.arange(0, 41.0)}
for name, rho in cases.items():
    df = C.gaussian_atoms_from_acf(rho, LAG)
    sp = lambda a, b: float(pd.Series(a).corr(pd.Series(b), method="spearman")) if np.std(a) > 0 and np.std(b) > 0 else np.nan
    pe = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else np.nan
    zero1 = df[np.abs(df.r1) < 1e-9]
    rec.append(dict(process=name, n_pairs=len(df), max_S=df.S.max(),
                    pearson_S_r1=pe(df.S, df.r1), pearson_S_r2=pe(df.S, df.r2), pearson_S_r12=pe(df.S, df.r12),
                    pearson_S_abs_r1=pe(df.S, np.abs(df.r1)), pearson_S_abs_r2=pe(df.S, np.abs(df.r2)), pearson_S_abs_r12=pe(df.S, np.abs(df.r12)),
                    spearman_S_abs_r1=sp(df.S, np.abs(df.r1)), spearman_S_abs_r2=sp(df.S, np.abs(df.r2)),
                    n_pairs_r1_zero=len(zero1), max_S_where_r1_zero=zero1.S.max() if len(zero1) else np.nan,
                    max_total_where_r1_and_r2_zero=df[(np.abs(df.r1) < 1e-9) & (np.abs(df.r2) < 1e-9)].total.max()))
pd.DataFrame(rec).to_csv(os.path.join(OUT, "step1_headline_synergy_vs_acf.csv"), index=False)
print("step 1 done")
