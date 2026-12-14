"""PhiID assessment, step 2: theory tests for the single-tau Takens PhiID (Gaussian estimator, MMI redundancy).

All Gaussian results use the exact Toeplitz covariance (a = rho(tau), b = rho(2tau), c = rho(3tau)); units bits.
 A  symmetries: X<->Y swap versus time reversal combined with the swap; v1 test cases; finite-sample check;
    exact discrete check with a reversible and an irreversible binary process
 B  degrees of freedom: rank, exact linear relations, principal components, Jacobian rank, structural zeros
 C  sign of atoms and of the proposed aggregate metrics
 D  first-order Markov closed form (Gaussian AR(1), exact binary chain, random 3-state chains), AR(2) scans, v1 statements
 E  identities with the two-lag temporal PID and how much of each atom the temporal PID atoms / ACF values explain linearly
Random triples: 200,000 uniform draws in [-1, 1]^3 (seed 1), kept if the Toeplitz matrix is positive definite with margin 1e-3.
Outputs: results/paper_v2/phiid/theory_*.csv
"""
import os, sys, itertools
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phiid_assess_common as PC
import tpid

O = lambda name: os.path.join(PC.OUT, name)
TAU_SCAN = np.arange(1, 41)


def random_triples(n=200_000, seed=1, margin=1e-3):
    T = np.random.default_rng(seed).uniform(-1, 1, (n, 3))
    return T[PC.admissible(T[:, 0], T[:, 1], T[:, 2], margin)]


def amat(at):
    return np.stack([np.asarray(at[k], float) for k in PC.ATOMS], 1)


def part_a(T):
    at = PC.atoms_from_acf(*T.T); n = len(T)
    rows = []
    for k in PC.ATOMS:
        d_rs = np.abs(at[k] - at[PC.REV_SWAP[k]]); d_sw = np.abs(at[k] - at[PC.SWAP[k]])
        rows.append(dict(atom=k, reversal_swap_partner=PC.REV_SWAP[k], max_abs_diff_reversal_swap_bits=d_rs.max(),
                         swap_partner=PC.SWAP[k], median_abs_diff_swap_bits=np.median(d_sw), max_abs_diff_swap_bits=d_sw.max(),
                         frac_triples_swap_violated=np.mean(d_sw > 1e-6), n_triples=n))
    pd.DataFrame(rows).to_csv(O("theory_symmetry_random.csv"), index=False)

    cases = []
    acfs = PC.process_acfs(60)
    pairs = [("xtx", "yty"), ("xty", "ytx"), ("rtx", "rty"), ("xts", "yts"), ("stx", "sty"), ("xtr", "ytr")]   # v1 Fig. 9
    def add(label, atoms, unit, n_samples=np.nan, seed=np.nan):
        for p, q in pairs:
            cases.append(dict(case=label, kind="swap_pair_v1", pair=f"{p}/{q}", abs_diff=abs(atoms[p] - atoms[q]), unit=unit, n_samples=n_samples, seed=seed))
        cases.append(dict(case=label, kind="max_over_reversal_swap_pairs", pair="all",
                          abs_diff=max(abs(atoms[k] - atoms[PC.REV_SWAP[k]]) for k in PC.ATOMS), unit=unit, n_samples=n_samples, seed=seed))
    for name in ("ar1_0.9", "sine_T20", "ar2_osc", "ar2_v1", "powerlaw"):
        r = acfs[name]; add(f"exact_{name}_tau5", {k: float(v) for k, v in PC.atoms_from_acf(r[5], r[10], r[15]).items()}, "bits")
    add("exact_iid_tau5", {k: 0.0 for k in PC.ATOMS}, "bits")
    # finite-sample replication of the v1 symmetry test (scripts/validation/methodological_validation.py: N = 15000, seed 42, tau = 5)
    N = 15000; np.random.seed(42)
    iid = np.random.randn(N); ar1 = np.zeros(N); ar1[0] = np.random.randn()
    for t in range(1, N):
        ar1[t] = 0.9 * ar1[t - 1] + np.sqrt(1 - 0.81) * np.random.randn()
    sine = np.sin(2 * np.pi * np.arange(N) / 20) + 0.2 * np.random.randn(N)
    for name, x in (("iid", iid), ("ar1_0.9", ar1), ("sine_T20", sine)):
        a_, _ = PC.phyid_internal(x, 5); add(f"phyid_v1_replication_{name}_tau5", a_, "nats (as returned by phyid)", N, 42)
    # exact discrete: reversible binary Markov chain vs irreversible binary process (4-state cyclic hidden chain, labels 1,0,1,0,
    # stay probabilities 0.3, 0.8, 0.95, 0.5; equal stay probabilities within each label pair would make it reversible up to a symbol flip)
    Pc, ec = PC.copy_chain(0.1)
    stay = [0.3, 0.8, 0.95, 0.5]; Pi = np.zeros((4, 4))
    for i in range(4):
        Pi[i, i] = stay[i]; Pi[i, (i + 1) % 4] = 1 - stay[i]
    for label, (P, e) in {"binary_markov_reversible": (Pc, ec), "binary_hidden_cycle_irreversible": (Pi, [1, 0, 1, 0])}.items():
        for tau in (1, 2):
            I = PC.discrete_mis_from_pmf(PC.pmf4_from_hmm(P, e, tau)); a_ = {k: float(v) for k, v in PC.mmi_lattice(I).items()}
            add(f"exact_discrete_{label}_tau{tau}", a_, "bits")
            cases.append(dict(case=f"exact_discrete_{label}_tau{tau}", kind="stationarity_only", pair="I_xta - I_ytb", abs_diff=abs(I["I_xta"] - I["I_ytb"]), unit="bits"))
            cases.append(dict(case=f"exact_discrete_{label}_tau{tau}", kind="needs_reversibility", pair="I_xyta - I_ytab", abs_diff=abs(I["I_xyta"] - I["I_ytab"]), unit="bits"))
            cases.append(dict(case=f"exact_discrete_{label}_tau{tau}", kind="needs_reversibility", pair="I_xytb - I_xtab", abs_diff=abs(I["I_xytb"] - I["I_xtab"]), unit="bits"))
            cases.append(dict(case=f"exact_discrete_{label}_tau{tau}", kind="total", pair="I_xytab", abs_diff=I["I_xytab"], unit="bits"))
    pd.DataFrame(cases).to_csv(O("theory_symmetry_cases.csv"), index=False)
    return at


def part_b(T, at):
    A = amat(at); n = len(A)
    # exact zeros / equalities
    zero_frac = {k: float(np.mean(np.abs(at[k]) < 1e-12)) for k in PC.ATOMS}
    nz_per_triple = (np.abs(A) > 1e-12).sum(1)
    sv = np.linalg.svd(A, compute_uv=False); rank = int(np.sum(sv > 1e-9 * sv[0]))
    Ac = A - A.mean(0); svc = np.linalg.svd(Ac, compute_uv=False); ev = svc ** 2 / np.sum(svc ** 2)
    Z = Ac / Ac.std(0); svz = np.linalg.svd(Z, compute_uv=False); evz = svz ** 2 / np.sum(svz ** 2)
    rows = [dict(component=i + 1, singular_value_raw=sv[i], var_explained_cov=ev[i], cum_var_cov=ev[:i + 1].sum(),
                 var_explained_corr=evz[i], cum_var_corr=evz[:i + 1].sum(), n_triples=n, linear_rank=rank) for i in range(16)]
    pd.DataFrame(rows).to_csv(O("theory_dof_pca_random.csv"), index=False)
    # exact linear relations = null space of A
    w_, V_ = np.linalg.eigh(A.T @ A)                     # 16 x 16; eigenvalues ascending
    null = V_[:, :16 - rank].T
    rel = []
    for (p, q) in [o for o in PC.ORBITS if len(o) == 2]:
        v = np.zeros(16); v[PC.ATOMS.index(p)] = 1; v[PC.ATOMS.index(q)] = -1
        resid = np.linalg.norm(v - null.T @ (null @ v))
        rel.append(dict(relation=f"{p} - {q} = 0", in_null_space=bool(resid < 1e-8), max_abs_violation_bits=float(np.max(np.abs(A @ v)))))
    rel.append(dict(relation="null-space dimension", in_null_space=True, max_abs_violation_bits=float(16 - rank)))
    v = np.zeros(16)
    for k, sgn in (("rts", 1), ("xts", 1), ("yts", 1), ("str", -1), ("stx", -1), ("sty", -1)):
        v[PC.ATOMS.index(k)] = sgn
    rel.append(dict(relation="net_integration_balance = (rts+xts+yts) - (str+stx+sty) = 0", in_null_space=True, max_abs_violation_bits=float(np.max(np.abs(A @ v)))))
    v = np.zeros(16)
    for k, sgn in (("xtr", 1), ("ytr", 1), ("str", 1), ("rtx", -1), ("rty", -1), ("rts", -1)):
        v[PC.ATOMS.index(k)] = sgn
    rel.append(dict(relation="broadcast (xtr+ytr+str) - (rtx+rty+rts) = 0", in_null_space=True, max_abs_violation_bits=float(np.max(np.abs(A @ v)))))
    pd.DataFrame(rel).to_csv(O("theory_dof_relations.csv"), index=False)
    # Jacobian rank with respect to (a, b, c): local dimension of the atom manifold
    rng = np.random.default_rng(2); idx = rng.choice(n, 2000, replace=False); h = 1e-6; ranks = []
    for i in idx:
        t = T[i]; J = np.zeros((16, 3))
        for j in range(3):
            tp, tm = t.copy(), t.copy(); tp[j] += h; tm[j] -= h
            J[:, j] = (amat(PC.atoms_from_acf(*tp[:, None]))[0] - amat(PC.atoms_from_acf(*tm[:, None]))[0]) / (2 * h)
        s_ = np.linalg.svd(J, compute_uv=False); ranks.append(int(np.sum(s_ > 1e-6 * max(s_[0], 1e-12))))
    # branches of the min() operations: which of the pairwise informations is smallest, and ordering of the candidates
    I = PC.mis_closed_form(*T.T)
    order = np.argsort(np.stack([I["I_yta"], I["I_xta"], I["I_xtb"]], 1), 1)          # ordering of i(a), i(b), i(c)
    code = order[:, 0] * 100 + order[:, 1] * 10 + order[:, 2] + 1000 * (I["I_xyta"] < I["I_xytb"])
    branch_rows = []
    for cval in np.unique(code):
        m = code == cval; Ab = A[m]
        sb = np.linalg.svd(Ab, compute_uv=False)
        branch_rows.append(dict(branch_code=int(cval), frac_triples=float(m.mean()), n_triples=int(m.sum()), linear_rank=int(np.sum(sb > 1e-9 * sb[0])),
                                n_atoms_identically_zero=int(np.sum(np.abs(Ab).max(0) < 1e-12)),
                                atoms_identically_zero=" ".join(k for j, k in enumerate(PC.ATOMS) if np.abs(Ab[:, j]).max() < 1e-12)))
    pd.DataFrame(branch_rows).to_csv(O("theory_dof_branches.csv"), index=False)
    summ = [dict(quantity="linear rank of the 16 atoms over random triples", value=rank),
            dict(quantity="number of reversal+swap orbits", value=len(PC.ORBITS)),
            dict(quantity="Jacobian rank wrt (a,b,c): max over 2000 points", value=int(np.max(ranks))),
            dict(quantity="Jacobian rank wrt (a,b,c): fraction of points with rank 3", value=float(np.mean(np.array(ranks) == 3))),
            dict(quantity="principal components for 95% variance (covariance PCA)", value=int(np.searchsorted(np.cumsum(ev), 0.95) + 1)),
            dict(quantity="principal components for 99% variance (covariance PCA)", value=int(np.searchsorted(np.cumsum(ev), 0.99) + 1)),
            dict(quantity="principal components for 99% variance (correlation PCA)", value=int(np.searchsorted(np.cumsum(evz), 0.99) + 1)),
            dict(quantity="mean number of atoms that are exactly zero per triple", value=float(16 - nz_per_triple.mean())),
            dict(quantity="min number of exactly-zero atoms per triple", value=int(16 - nz_per_triple.max())),
            dict(quantity="number of min() branches visited", value=len(branch_rows)),
            dict(quantity="max linear rank within one branch", value=max(r["linear_rank"] for r in branch_rows)),
            dict(quantity="n random admissible triples", value=n)]
    for k in PC.ATOMS:
        summ.append(dict(quantity=f"fraction of triples with {k} exactly zero", value=zero_frac[k]))
    pd.DataFrame(summ).to_csv(O("theory_dof_summary.csv"), index=False)


def scans():
    acfs = PC.process_acfs(3 * TAU_SCAN.max())
    long, dof = [], []
    for name, r in acfs.items():
        a, b, c = r[TAU_SCAN], r[2 * TAU_SCAN], r[3 * TAU_SCAN]
        ok = PC.admissible(a, b, c, 1e-9)
        I = PC.mis_closed_form(a, b, c); at = PC.mmi_lattice(I); m = PC.metrics(at); tp = PC.tpid_three_pairs(a, b, c)
        A = amat(at)[ok]
        sv = np.linalg.svd(A, compute_uv=False); Ac = A - A.mean(0); svc = np.linalg.svd(Ac, compute_uv=False); ev = svc ** 2 / np.sum(svc ** 2)
        dof.append(dict(process=name, n_tau=int(ok.sum()), linear_rank=int(np.sum(sv > 1e-9 * sv[0])),
                        pcs_for_99pct_var=int(np.searchsorted(np.cumsum(ev), 0.99) + 1),
                        n_atoms_identically_zero=int(np.sum(np.abs(A).max(0) < 1e-10)),
                        atoms_nonzero=" ".join(k for j, k in enumerate(PC.ATOMS) if np.abs(A[:, j]).max() >= 1e-10),
                        atoms_ever_negative=" ".join(k for j, k in enumerate(PC.ATOMS) if A[:, j].min() < -1e-9),
                        frac_tau_with_negative_atom=float(np.mean(A.min(1) < -1e-9)),
                        max_abs_net_integration_balance=float(np.max(np.abs(m["net_integration_balance"][ok])))))
        for i, tau in enumerate(TAU_SCAN):
            row = dict(process=name, tau=int(tau), admissible=bool(ok[i]), rho_tau=a[i], rho_2tau=b[i], rho_3tau=c[i])
            row.update({k: float(I[k][i]) for k in PC.MI_KEYS}); row.update({k: float(at[k][i]) for k in PC.ATOMS})
            row.update({k: float(m[k][i]) for k in PC.METRIC_NAMES}); row.update({k: float(v[i]) for k, v in tp.items()})
            long.append(row)
    pd.DataFrame(long).to_csv(O("theory_tau_scans.csv"), index=False)
    pd.DataFrame(dof).to_csv(O("theory_dof_scans.csv"), index=False)


def part_c(T, at):
    A = amat(at); n = len(A); I = PC.mis_closed_form(*T.T); tot = I["I_xytab"]; m = PC.metrics(at)
    rows = [dict(quantity=k, kind="atom", frac_negative=float(np.mean(at[k] < -1e-9)), min_bits=float(np.min(at[k])),
                 median_bits=float(np.median(at[k])), frac_exceeding_total=float(np.mean(at[k] > tot + 1e-9)), n_triples=n) for k in PC.ATOMS]
    for k in PC.METRIC_NAMES:
        rows.append(dict(quantity=k, kind="metric", frac_negative=float(np.mean(m[k] < -1e-9)), min_bits=float(np.min(m[k])),
                         median_bits=float(np.median(m[k])), frac_exceeding_total=float(np.mean(m[k] > tot + 1e-9)), n_triples=n))
    canc = np.abs(A).sum(1) / tot
    rows.append(dict(quantity="any atom negative", kind="summary", frac_negative=float(np.mean(A.min(1) < -1e-9)), n_triples=n))
    rows.append(dict(quantity="sum|atoms| / total information", kind="summary", median_bits=float(np.median(canc)),
                     min_bits=float(np.min(canc)), frac_exceeding_total=float(np.mean(canc > 1 + 1e-9)), n_triples=n))
    rows.append(dict(quantity="sum|atoms| / total information: 95th percentile", kind="summary", median_bits=float(np.percentile(canc, 95)), n_triples=n))
    pd.DataFrame(rows).to_csv(O("theory_sign.csv"), index=False)


def part_d():
    rows = []
    taus = np.arange(1, 51)
    for phi in (0.5, 0.9, 0.95, 0.99):
        a, b, c = phi ** taus, phi ** (2 * taus), phi ** (3 * taus)
        at = PC.atoms_from_acf(a, b, c); i1, i2, i3 = PC.i_of_r(a), PC.i_of_r(b), PC.i_of_r(c)
        cf = PC.markov1_atoms(i1, i2, i3)
        err = max(float(np.max(np.abs(at[k] - cf[k]))) for k in PC.ATOMS)
        for tau in (1, 2, 5, 10, 20, 50):
            j = tau - 1
            rows.append(dict(process=f"gaussian_ar1_{phi}", tau=tau, I1_bits=i1[j], I2_bits=i2[j], I3_bits=i3[j], rtr_bits=float(at["rtr"][j]),
                             rtr_nats=float(at["rtr"][j]) * PC.LN2, v1_claim_i_of_rho_2tau_bits=i2[j], rtr_over_v1_claim=float(at["rtr"][j]) / i2[j] if i2[j] > 0 else np.nan,
                             rtx_bits=float(at["rtx"][j]), ytr_bits=float(at["ytr"][j]), ytx_bits=float(at["ytx"][j]), xty_bits=float(at["xty"][j]),
                             total_bits=i1[j], share_rtr=i3[j] / i1[j], share_rtx_plus_ytr=2 * (i2[j] - i3[j]) / i1[j], share_ytx=(i1[j] - 2 * i2[j] + i3[j]) / i1[j],
                             max_abs_dev_from_markov_closed_form_all_tau_bits=err, max_abs_other_12_atoms_bits=max(float(np.max(np.abs(at[k]))) for k in PC.ATOMS if k not in ("rtr", "rtx", "ytr", "ytx"))))
    # exact binary Markov chain (v1 'Markov p=0.9'): estimator-independent closed form
    for stay in (0.9, 0.7):
        P, e = PC.copy_chain(1 - stay)
        for tau in (1, 2, 5):
            I = PC.discrete_mis_from_pmf(PC.pmf4_from_hmm(P, e, tau)); at = PC.mmi_lattice(I)
            i1, i2, i3 = I["I_yta"], I["I_xta"], I["I_xtb"]; cf = PC.markov1_atoms(i1, i2, i3)
            rows.append(dict(process=f"binary_markov_stay_{stay}", tau=tau, I1_bits=i1, I2_bits=i2, I3_bits=i3, rtr_bits=float(at["rtr"]), rtr_nats=float(at["rtr"]) * PC.LN2,
                             v1_claim_i_of_rho_2tau_bits=i2, rtr_over_v1_claim=float(at["rtr"]) / i2, rtx_bits=float(at["rtx"]), ytr_bits=float(at["ytr"]),
                             ytx_bits=float(at["ytx"]), xty_bits=float(at["xty"]), total_bits=I["I_xytab"], share_rtr=i3 / i1, share_rtx_plus_ytr=2 * (i2 - i3) / i1,
                             share_ytx=(i1 - 2 * i2 + i3) / i1, max_abs_dev_from_markov_closed_form_all_tau_bits=max(abs(float(at[k]) - float(cf[k])) for k in PC.ATOMS),
                             max_abs_other_12_atoms_bits=max(abs(float(at[k])) for k in PC.ATOMS if k not in ("rtr", "rtx", "ytr", "ytx"))))
    pd.DataFrame(rows).to_csv(O("theory_markov_check.csv"), index=False)
    # random first-order chains with 3 states: does the closed form hold, can ytx = I1 - 2 I2 + I3 be negative?
    rng = np.random.default_rng(3); n_chain = 20000; dev = []; ytx = []
    for _ in range(n_chain):
        P = rng.dirichlet(np.ones(3) * rng.choice([0.2, 1.0, 5.0]), size=3)
        I = PC.discrete_mis_from_pmf(PC.pmf4_from_hmm(P, [0, 1, 2], 1)); at = PC.mmi_lattice(I)
        cf = PC.markov1_atoms(I["I_yta"], I["I_xta"], I["I_xtb"])
        dev.append(max(abs(float(at[k]) - float(cf[k])) for k in PC.ATOMS)); ytx.append(float(at["ytx"]))
    pd.DataFrame([dict(test="random 3-state first-order Markov chains (exact pmf)", n_chains=n_chain, seed=3,
                       max_abs_dev_from_markov_closed_form_bits=max(dev), frac_ytx_negative=float(np.mean(np.array(ytx) < -1e-12)),
                       min_ytx_bits=float(np.min(ytx)))]).to_csv(O("theory_markov_random_chains.csv"), index=False)


def part_e(T, at):
    tp = PC.tpid_three_pairs(*T.T)
    ident = {"rtr+rtx": "p12_R", "xtr+xtx": "p12_U2", "ytr+ytx": "p12_U1", "str+stx": "p12_S",       # (Xp,Yp) -> Xf : lags (tau, 2tau)
             "rtr+rty": "p23_R", "xtr+xty": "p23_U2", "ytr+yty": "p23_U1", "str+sty": "p23_S",       # (Xp,Yp) -> Yf : lags (2tau, 3tau)
             "rtr+xtr": "p23_R", "rtx+xtx": "p23_U1", "rty+xty": "p23_U2", "rts+xts": "p23_S",       # (Xf,Yf) -> Xp (time-reversed)
             "rtr+ytr": "p12_R", "rtx+ytx": "p12_U1", "rty+yty": "p12_U2", "rts+yts": "p12_S"}       # (Xf,Yf) -> Yp (time-reversed)
    rows = [dict(phiid_sum=lhs, temporal_pid_atom=rhs, max_abs_diff_bits=float(np.max(np.abs(sum(at[k] for k in lhs.split("+")) - tp[rhs]))), n_triples=len(T))
            for lhs, rhs in ident.items()]
    pd.DataFrame(rows).to_csv(O("theory_tpid_identities.csv"), index=False)
    # linear R^2 of each atom / metric from (i) the 8 temporal PID atoms at (tau,2tau),(2tau,3tau), (ii) all 12 incl. (tau,3tau),
    # (iii) the three pairwise informations, (iv) the six distinct mutual informations
    I = PC.mis_closed_form(*T.T); m = PC.metrics(at)
    F = {"tpid_p12_p23": np.stack([tp[f"{p}_{k}"] for p in ("p12", "p23") for k in ("R", "U1", "U2", "S")], 1),
         "tpid_p12_p23_p13": np.stack([tp[f"{p}_{k}"] for p in ("p12", "p23", "p13") for k in ("R", "U1", "U2", "S")], 1),
         "pairwise_info_3": np.stack([I["I_yta"], I["I_xta"], I["I_xtb"]], 1),
         "six_mutual_infos": np.stack([I["I_yta"], I["I_xta"], I["I_xtb"], I["I_xyta"], I["I_xytb"], I["I_xytab"]], 1)}
    keep = I["I_xytab"] < np.percentile(I["I_xytab"], 99)          # drop the near-singular 1 % so that R^2 is not set by a few huge values
    rows = []
    for name, y in list(at.items()) + list(m.items()):
        y = np.asarray(y)[keep]; row = dict(quantity=name, n_triples=int(keep.sum()), sd_bits=float(y.std()))
        for fn, X in F.items():
            X1 = np.c_[np.ones(keep.sum()), X[keep]]
            if y.std() < 1e-12:
                row[f"r2_linear_{fn}"] = np.nan; continue
            beta = np.linalg.lstsq(X1, y, rcond=None)[0]; row[f"r2_linear_{fn}"] = 1 - np.var(y - X1 @ beta) / np.var(y)
        rows.append(row)
    pd.DataFrame(rows).to_csv(O("theory_r2_from_tpid_and_mi.csv"), index=False)


def simple_cases():
    """Metric values in the simple cases used in the verdict table."""
    rows = []
    acfs = PC.process_acfs(60)
    cases = {"ar1_0.9_tau1": ("ar1_0.9", 1), "ar1_0.9_tau5": ("ar1_0.9", 5), "ar1_0.99_tau5": ("ar1_0.99", 5), "sine_T20_tau5_quarter_period": ("sine_T20", 5),
             "sine_T20_tau10_half_period": ("sine_T20", 10), "sine_T20_tau1": ("sine_T20", 1), "ar2_osc_tau5_quarter_period": ("ar2_osc", 5),
             "ar2_osc_tau10_half_period": ("ar2_osc", 10), "ar2_osc_tau2": ("ar2_osc", 2), "ar2_v1_tau1": ("ar2_v1", 1)}
    for label, (p, tau) in cases.items():
        r = acfs[p]; I = PC.mis_closed_form(r[tau], r[2 * tau], r[3 * tau]); at = PC.mmi_lattice(I); m = PC.metrics(at)
        row = dict(case=label, rho_tau=r[tau], rho_2tau=r[2 * tau], rho_3tau=r[3 * tau], total_bits=float(I["I_xytab"]),
                   i_rho_tau=float(I["I_yta"]), i_rho_2tau=float(I["I_xta"]), i_rho_3tau=float(I["I_xtb"]))
        row.update({k: float(at[k]) for k in PC.ATOMS}); row.update({k: float(m[k]) for k in PC.METRIC_NAMES}); rows.append(row)
    pd.DataFrame(rows).to_csv(O("theory_simple_cases.csv"), index=False)


if __name__ == "__main__":
    T = random_triples()
    at = part_a(T); part_b(T, at); scans(); part_c(T, at); part_d(); part_e(T, at); simple_cases()
