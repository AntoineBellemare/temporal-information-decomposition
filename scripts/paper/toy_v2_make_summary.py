"""Toy v2: assemble toy_v2_summary.md from the result CSVs (every number is read from a file written by the step scripts).

Usage: python toy_v2_make_summary.py [markers.json]   (markers.json maps file names to artifact link targets; optional)
"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy_v2_common as C

OUT = C.OUT
R = lambda f: pd.read_csv(os.path.join(OUT, f))
MARK = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else {}
L = lambda name: f"[{name}]({MARK[name]})" if name in MARK else f"`{name}`"
IMG = lambda name, cap: f"![{cap}]({MARK[name]})" if name in MARK else f"(figure file: `figures/{name}`)"
f3 = lambda v: f"{v:.3f}"
f4 = lambda v: f"{v:.4f}"
e1 = lambda v: f"{v:.1e}"

P1 = R("step1_prop1_markov.csv"); P2 = R("step1_prop2_gaussian.csv").iloc[0]; P2a = R("step1_prop2_ar2_pacf.csv"); CO = R("step1_coinfo_oinfo.csv")
ST = R("step1_stationarity.csv"); AU = R("step1_v1_audit.csv"); HL = R("step1_headline_synergy_vs_acf.csv"); HC = R("step1_v1_hier_compare.csv"); A2 = R("step1_v1_ar2_compare.csv")
SU = R("step2_suite_maps.csv"); B = R("step2_benchmark_long.csv"); AS = R("step2_benchmark_asymptote.csv"); V = R("step2_v1config_null.csv")
RS = R("step2_binned_resolution.csv"); KD = R("step2_ksg_deterministic.csv"); NL = R("step2_nonlinear_check.csv"); ML = R("step2_multilag.csv")
AR1 = R("step3_ar1_scaling.csv"); TS = R("step3_osc_tauscan.csv"); OM = R("step3_osc_maps_analytic.csv"); TM = R("step3_sine_truth_map.csv"); NS = R("step3_sine_noise_scale.csv")
PH = R("step3_phiid_sine_scan.csv"); PW = R("step3_powerlaw_check.csv")
REF = R("ref_v1_bias_audit_summary_copy.csv")
S4 = R("step4_families_summary.csv"); MP = R("step4_matched_params.csv"); DI = R("step4_discriminability.csv"); MT = R("step4_matched_spectrum_tests.csv"); SI = R("step4_surrogate_identity_check.csv")

md = []
A = md.append

# ============================================================================================ header
A("# Temporal PID toy analysis v2: summary\n")
A("Track: toy models (temporal PID only). Units: bits. Lags: samples, l1 < l2, source 1 = near lag. PID: minimum mutual information (MMI) unless stated. "
  "All numbers below are read from the CSV files named beside them (folder `results/paper_v2/toy/` in the repository); scripts are in `scripts/paper/toy_v2_*.py`.\n")
A("## 0. Scope, deviations and issues to know first\n")
A("1. All four plan steps were run in full. Sample sizes and repetition counts are stated with every table. No analysis was dropped.\n"
  "2. `joblib` workers cannot start in this sandbox (named pipes are refused), so parallel work was sharded over plain subprocesses (`toy_v2_common.pmap`); results do not depend on this.\n"
  "3. KSG is not defined for binary sequences; for COPY, XOR and the hierarchical process the model-free estimator is the plug-in estimator on the symbols.\n"
  "4. Noise-free logistic and Henon maps have no finite ground truth (the mutual information of a deterministic continuous map diverges). They were run as specified, and versions with 5% observation noise were added so that a finite quantity exists.\n"
  "5. The surrogate comparison prescribed in the brief (KSG on data versus KSG on `tpid.gaussianized_surrogate`) produces false positives for strongly predictable linear Gaussian processes; a difference statistic that removes them is reported next to the prescribed one (Section 5; Section 10, issue 1).\n"
  "6. O-information for non-Gaussian continuous processes was computed with the Gaussian-copula model and with a median-binarised plug-in estimator only; KSG was used for predictive information only.\n")

# ============================================================================================ propositions
A("## 1. Propositions (T1, T2, T3)\n")
A("Notation: T = X[t], S1 = X[t-l1], S2 = X[t-l2], I1 = I(T;S1), I2 = I(T;S2), I12 = I(T;S1,S2). Any PID satisfies the consistency equations "
  "I1 = R + U1, I2 = R + U2, I12 = R + U1 + U2 + S.\n")
r_copy = P1[(P1.process.str.startswith("noisy COPY")) & (P1.method == "exact pmf (MMI)")].iloc[0]
r_4 = P1[P1.process.str.startswith("random 4-state")].iloc[0]
r_sim_c = P1[(P1.method == "simulation, plug-in")].iloc[0]; r_sim_a = P1[(P1.method == "simulation, Gaussian copula")].iloc[0]
r_xor = P1[P1.process.str.startswith("noisy XOR")].iloc[0]; r_osc = P1[P1.process.str.startswith("AR(2) oscillator")].iloc[0]
A("**Proposition 1 (first-order Markov processes have no temporal synergy).** Let X be a first-order Markov process (stationarity is not needed). For every pair of lags 0 < l1 < l2 and every PID with non-negative atoms, "
  "S = 0 and U2 = 0; hence I12 = I1, R = I2 and U1 = I1 - I2. All atoms are then fixed by the pairwise auto-mutual-information function l -> I(X[t];X[t-l]).\n")
A("*Proof.* The Markov property gives the chain S2 -> S1 -> T, so I(T;S2|S1) = 0. The consistency equations give I(T;S2|S1) = I12 - I1 = U2 + S. Two non-negative numbers that sum to zero are both zero. "
  "The remaining atoms follow from I2 = R + U2 = R and I1 = R + U1. QED. "
  "This is the temporal instance of the result that Markov chains carry no synergistic information (Rosas, Ntranos, Ellison, Pollin & Verhelst, Entropy 18(2):38, 2016, Section on Markov chains). "
  "Corollary: a deterministic first-order map such as the logistic map x[t] = f(x[t-1]) has zero temporal synergy for every lag pair at the level of the undiscretised state.\n")
A(f"*Numerical confirmation* ({L('step1_prop1_markov.csv')}; 28 lag pairs from lags 1-8 per process). Exact pmf: noisy COPY max S = {e1(r_copy.max_S)}, max U2 = {e1(r_copy.max_U2)} (MMI and Williams-Beer I_min give the same zeros); "
  f"a random non-reversible 4-state chain: max S = {e1(r_4.max_S)}, max |I(T;S2|S1)| = {e1(r_4.max_abs_cmi_far_given_near)}. Gaussian closed form, AR(1) with phi = 0.5, 0.9, 0.99: max S <= {e1(P1[P1.method.str.startswith('closed form') & (P1.markov_order == 1)].max_S.max())}. "
  f"Simulation, N = 1,000,000: COPY plug-in max S = {e1(r_sim_c.max_S)}; AR(1) phi = 0.9 Gaussian-copula max S = {e1(r_sim_a.max_S)}. "
  f"Order-2 counter-examples, where the proposition must fail: noisy XOR max S = {f4(r_xor.max_S)}, AR(2) oscillator max S = {f4(r_osc.max_S)} bits.\n")
A("**Proposition 2 (Gaussian closed form).** Let (S1,S2,T) be jointly Gaussian with unit variances and correlations r1 = corr(S1,T), r2 = corr(S2,T), r12 = corr(S1,S2). For a stationary Gaussian process r1 = rho(l1), r2 = rho(l2), r12 = rho(l2-l1). Then\n\n"
  "- I1 = -1/2 log2(1 - r1^2), I2 = -1/2 log2(1 - r2^2), I12 = -1/2 log2(1 - Q), with Q = (r1^2 + r2^2 - 2 r1 r2 r12)/(1 - r12^2);\n"
  "- under MMI, if I1 >= I2: R = I2, U1 = I1 - I2, U2 = 0 and S = I12 - I1 = I(T;S2|S1) = -1/2 log2(1 - p^2), where p = (r2 - r1 r12)/sqrt((1 - r1^2)(1 - r12^2)) is the partial correlation of T and S2 given S1;\n"
  "- if I2 > I1 the roles swap: R = I1, U2 = I2 - I1, U1 = 0, S = I(T;S1|S2) = -1/2 log2(1 - q^2), q = (r1 - r2 r12)/sqrt((1 - r2^2)(1 - r12^2)).\n\n"
  "So every Gaussian atom is a closed-form function of the autocorrelation function (equivalently of the power spectrum) at the three lags l1, l2, l2-l1, and Gaussian synergy is a generalised partial autocorrelation expressed in bits. "
  "For (l1,l2) = (1,2) with |rho(1)| >= |rho(2)| it is exactly -1/2 log2(1 - pacf(2)^2). For a scalar Gaussian target the MMI PID coincides with the PIDs of Harder et al., Griffith & Koch and Bertschinger et al. (Barrett, Phys. Rev. E 91:052802, 2015), so the choice among these PIDs is immaterial here.\n")
A("*Proof.* The MI formulas are the standard Gaussian ones (Q is the squared multiple correlation of T on (S1,S2)). The identity 1 - Q = (1 - r1^2)(1 - p^2) follows by expanding "
  "(1 - r1^2)(1 - r12^2) - (r2 - r1 r12)^2 = 1 - r1^2 - r2^2 - r12^2 + 2 r1 r2 r12 = (1 - r12^2)(1 - Q). Taking -1/2 log2 gives I12 = I1 - 1/2 log2(1 - p^2), i.e. I12 - I1 = I(T;S2|S1). "
  "MMI sets R = min(I1,I2) and S = I12 - max(I1,I2); the swapped case is identical with indices exchanged. QED.\n")
A(f"*Numerical confirmation* ({L('step1_prop2_gaussian.csv')}, {L('step1_prop2_ar2_pacf.csv')}). Over {int(P2.n_random_triplets)} random 3x3 correlation matrices the MMI synergy from `tpid` and the partial-correlation formula differ by at most "
  f"{e1(P2.max_abs_S_minus_partialcorr_formula)} bits ({int(P2.n_near_dominant)} near-dominant, {int(P2.n_far_dominant)} far-dominant cases), and I12 agrees with an independent log-determinant computation to {e1(P2.max_abs_I12_closed_minus_logdet)} bits. "
  f"{int(P2.n_capped_by_tpid_clip)} near-singular matrix (I12 = {P2.max_I12_logdet_bits:.2f} bits) was excluded because `tpid` clips 1 - Q at 1e-12, which caps any MI at {P2.tpid_mi_cap_bits:.2f} bits. "
  f"AR(2) processes: S(1,2) equals -1/2 log2(1 - a2^2) in all {int(P2a.near_dominant.sum())} near-dominant cases and the swapped formula in the {int((~P2a.near_dominant).sum())} far-dominant cases (max abs difference "
  f"{e1(max(np.abs(P2a.S - np.where(P2a.near_dominant, P2a.S_from_pacf2, P2a.S_from_swapped))))} bits).\n")
A("**Proposition 3 (what needs no PID; T1).** (i) Co-information: for every PID, I1 + I2 - I12 = R - S. The left side is the co-information (interaction information) of the triplet and equals its O-information; it is positive when redundancy dominates and negative when synergy dominates. "
  "(ii) Conditional mutual information: I(T;S2|S1) = U2 + S and I(T;S1|S2) = U1 + S for every PID; both are Shannon observables. (iii) For k lags L = {l1,...,lk}: the predictive information I(X[t]; X[t-l1],...,X[t-lk]), "
  "its increments I(X[t]; X[t-lk] | X[t-l1],...,X[t-l(k-1)]) (zero beyond the Markov order), and the O-information Omega = TC - DTC of the k+1 variables are defined without a PID and for any number of lags.\n")
A("*Proof.* (i) Substitute the consistency equations: I1 + I2 - I12 = (R + U1) + (R + U2) - (R + U1 + U2 + S) = R - S. For three variables TC - DTC = I(S1;S2) - I(S1;S2|T), which is the co-information. (ii) Chain rule plus the consistency equations. QED.\n")
A(f"*Numerical confirmation* ({L('step1_coinfo_oinfo.csv')}): max |coinfo - (R - S)| = {e1(CO.max_abs_coinfo_minus_R_minus_S.max())} bits and max |coinfo - Omega| = {e1(CO.max_abs_coinfo_minus_oinfo.max())} bits over 28 lag pairs for each of "
  f"{len(CO)} processes (Gaussian closed form and exact pmf; the identity also holds with I_min redundancy, max error {e1(CO.max_abs_coinfo_minus_R_minus_S_imin.max())}).\n")
st0 = ST.iloc[0]; st_sine = ST[ST.check.str.contains("noisy sinusoid")].iloc[0]
A("**Stationarity and the lag-pair map (T3, one sentence for the paper).** Under stationarity the distribution of (X[t-l2], X[t-l1], X[t]) does not depend on t, its three pairwise marginals are the lag-l1, lag-l2 and lag-(l2-l1) bivariate laws of the same process, "
  "and in the Gaussian case the whole triplet depends only on rho(l1), rho(l2), rho(l2-l1); the map is therefore defined on the triangle l1 < l2 and, for time-reversible (e.g. Gaussian) processes, the co-information map is symmetric under l1 -> l2 - l1 while the synergy map is not.\n")
A(f"*Numerical confirmation* ({L('step1_stationarity.csv')}): triplet correlations computed directly equal the sample ACF at (l1, l2, l2-l1) to {e1(st0.value)} (AR(2) oscillator, N = 200,000, 28 pairs); "
  f"Gaussian co-information is symmetric under l1 -> l2-l1 to {e1(ST.iloc[1:].value.max())} bits, whereas S differs by up to {st_sine.note.split('gives ')[1].split(' bits')[0]} bits for the sinusoid ACF.\n")

# ============================================================================================ v1 audit
A("## 2. Audit of the v1 toy numbers against theory\n")
A(f"Source: {L('step1_v1_audit.csv')}, {L('step1_v1_hier_compare.csv')}, {L('step1_v1_ar2_compare.csv')}, {L('step1_v1_hier_seed_check.csv')}. "
  "Every v1 PID number was reproduced exactly from the v1 generators with their legacy seed (columns `reproduced_*`), then compared with exact or closed-form values.\n")
A("| # | v1 item | v1 value | theory / exact | verdict | reason |\n|---|---|---|---|---|---|")
for i, r in AU.iterrows():
    v1 = "; ".join(f"{k[3:]}={r[k]:.4f}" for k in ("v1_R", "v1_U1", "v1_U2", "v1_S") if pd.notna(r.get(k)))
    ex = "; ".join(f"{k[6:]}={r[k]:.4f}" for k in ("exact_R", "exact_U1", "exact_U2", "exact_S") if pd.notna(r.get(k)))
    A(f"| {i + 1} | {r['item']} | {v1 or '-'} | {ex or '-'} | {r['verdict']} | {r['reason']} |")
A("")
hs = HL[HL.process.str.startswith("noisy sinusoid")].iloc[0]; ho = HL[HL.process.str.startswith("AR(2)")].iloc[0]
A("### Assessment of the v1 headline and proposed wording\n")
A(f"v1 claimed that \"temporal synergy exists independently of linear autocorrelation\". For the Gaussian model of the noisy sinusoid (780 lag pairs from lags 1-40; {L('step1_headline_synergy_vs_acf.csv')}) "
  f"synergy is indeed uncorrelated, to zero order, with the autocorrelation at any single lag: Pearson r between S and rho(l1), rho(l2), rho(l2-l1) is {hs.pearson_S_r1:+.3f}, {hs.pearson_S_r2:+.3f}, {hs.pearson_S_r12:+.3f} "
  f"(with |rho|: {hs.pearson_S_abs_r1:+.3f}, {hs.pearson_S_abs_r2:+.3f}, {hs.pearson_S_abs_r12:+.3f}), and at the {int(hs.n_pairs_r1_zero)} pairs where rho(l1) = 0 exactly, S reaches {hs.max_S_where_r1_zero:.3f} bits. "
  f"Yet S is a deterministic function of (rho(l1), rho(l2), rho(l2-l1)) (Proposition 2), and where the target is uncorrelated with both sources the total information is {abs(hs.max_total_where_r1_and_r2_zero):.3f} bits. "
  f"For the AR(2) oscillator the single-lag correlations of S with rho are {ho.pearson_S_r1:+.3f}, {ho.pearson_S_r2:+.3f}, {ho.pearson_S_r12:+.3f}.\n")
A("**Wording proposed for the paper:** \"Temporal synergy is not a function of the autocorrelation at any single lag: it can be large at a lag pair where one source is linearly uncorrelated with the present. "
  "For Gaussian processes, however, it is fully determined by the autocorrelation function at the three lags l1, l2 and l2 - l1, where it equals a partial autocorrelation expressed in bits; it vanishes for every first-order Markov process. "
  "Structure beyond the autocorrelation function can be claimed only with a model-free estimator tested against spectrum-matched surrogates.\"\n")

# ============================================================================================ suite
A("## 3. Toy suite with three estimators (step 2)\n")
n_rep = int(SU.n_rep.dropna().iloc[0]); n_s = int(SU.n_samples.dropna().iloc[0])
A(f"Source: {L('step2_suite_maps.csv')} (14 processes; {n_rep} realisations of N = {n_s} samples each; binary processes: all 28 pairs of lags 1-8; continuous processes: all 55 pairs of lags 1,2,3,4,5,6,8,10,12,15,20; "
  "columns `mean_*`, `sd_*` across realisations; rows with estimator = truth hold the ground truth). The XOR-gated variance process is the designed zero-autocorrelation process: x[t] = g[t] e[t], e ~ N(0,1) i.i.d., "
  "g[t] = 0.5 if sign(x[t-1]) = sign(x[t-2]) else 2. Its autocorrelation is zero at every lag, x[t] is independent of each single past value, and its exact atoms are S(1,2) = I12(1,2), S(1,3) = I12(1,3), all other atoms zero (numerical integration).\n")
def cell(p, l1, l2, e, q):
    d = SU[(SU.process == p) & (SU.l1 == l1) & (SU.l2 == l2) & (SU.estimator == e)]
    if len(d) == 0:
        return "n/a"
    d = d.iloc[0]
    return f"{d['mean_' + q]:.3f}" + (f" ± {d['sd_' + q]:.3f}" if e != "truth" else "")
key = [("iid", 1, 2), ("copy", 1, 2), ("xor", 1, 2), ("xor", 1, 3), ("hier", 1, 2), ("hier", 5, 6), ("ar1_0.5", 1, 2), ("ar1_0.9", 1, 2), ("ar1_0.99", 1, 2), ("ar2_osc", 1, 2), ("ar2_osc", 5, 10),
       ("sine", 1, 2), ("sine", 3, 6), ("sine", 5, 10), ("xgv", 1, 2), ("xgv", 1, 3), ("xgv", 2, 3), ("logistic", 1, 2), ("henon", 1, 2), ("logistic_noise", 1, 2), ("henon_noise", 1, 2)]
for q, name in (("S", "Synergy S"), ("R", "Redundancy R"), ("total", "Total information I12")):
    A(f"**{name}** (mean ± SD over {n_rep} realisations, bits)\n")
    A("| process | pair | truth | Gaussian copula | KSG (k=4) | binned 4 / plug-in | + Miller-Madow |\n|---|---|---|---|---|---|---|")
    for p, a, b in key:
        binary = p in ("copy", "xor", "hier")
        A(f"| {p} | ({a},{b}) | {cell(p, a, b, 'truth', q)} | {cell(p, a, b, 'gaussian_copula', q)} | {cell(p, a, b, 'ksg', q)} | {cell(p, a, b, 'plugin' if binary else 'binned4', q)} | {cell(p, a, b, 'plugin_mm' if binary else 'binned4_mm', q)} |")
    A("")
g = lambda p, a, b, e, q: float(SU[(SU.process == p) & (SU.l1 == a) & (SU.l2 == b) & (SU.estimator == e)]["mean_" + q].iloc[0])
A("Reading of the table. (i) Each estimator recovers the ground truth only inside its domain. The plug-in estimator is exact for symbol sequences (XOR S = "
  f"{g('xor', 1, 2, 'plugin', 'S'):.3f} vs {g('xor', 1, 2, 'truth', 'S'):.3f}). The Gaussian-copula estimator is accurate for Gaussian processes (AR(2) oscillator S = {g('ar2_osc', 1, 2, 'gaussian_copula', 'S'):.3f} vs {g('ar2_osc', 1, 2, 'truth', 'S'):.3f}), "
  f"returns {g('xor', 1, 2, 'gaussian_copula', 'total'):.3f} bits of total information for XOR and {g('xgv', 1, 2, 'gaussian_copula', 'total'):.3f} for the XOR-gated variance process, overestimates the binary COPY chain "
  f"(total {g('copy', 1, 2, 'gaussian_copula', 'total'):.3f} vs {g('copy', 1, 2, 'truth', 'total'):.3f}) and underestimates the phase-coherent sinusoid (S(3,6) = {g('sine', 3, 6, 'gaussian_copula', 'S'):.3f} vs {g('sine', 3, 6, 'truth', 'S'):.3f}). "
  f"KSG is within {max(abs(g(p, a, b, 'ksg', 'S') - g(p, a, b, 'truth', 'S')) for p, a, b in [('ar1_0.9', 1, 2), ('ar2_osc', 1, 2), ('sine', 1, 2), ('sine', 3, 6), ('sine', 5, 10), ('xgv', 1, 2), ('xgv', 1, 3)]):.3f} bits of the true S for every continuous process with a finite truth listed above. "
  f"(ii) Binning to 4 levels loses most of the information of smooth processes (AR(2) oscillator total {g('ar2_osc', 1, 2, 'binned4', 'total'):.3f} vs {g('ar2_osc', 1, 2, 'truth', 'total'):.3f}, S {g('ar2_osc', 1, 2, 'binned4', 'S'):.3f} vs {g('ar2_osc', 1, 2, 'truth', 'S'):.3f}) "
  f"and creates synergy in first-order Markov processes (AR(1) phi = 0.99: S = {g('ar1_0.99', 1, 2, 'binned4', 'S'):.3f} vs 0). "
  f"(iii) For the noise-free logistic map the Gaussian-copula estimator reports S(1,2) = {g('logistic', 1, 2, 'gaussian_copula', 'S'):.3f} bits although the true synergy is zero by Proposition 1, and KSG returns a negative value ({g('logistic', 1, 2, 'ksg', 'S'):.3f}) because both I12 and I1 diverge. "
  f"For the Henon map, which is genuinely second order, the Gaussian-copula S is {g('henon', 1, 2, 'gaussian_copula', 'S'):.3f} while KSG gives {g('henon', 1, 2, 'ksg', 'S'):.3f} (divergent with N) and {g('henon_noise', 1, 2, 'ksg', 'S'):.3f} with 5% observation noise.\n")
A(IMG("fig_suite_truth_vs_estimators.png", "Toy suite: estimators against ground truth") + "\n")
A(IMG("fig_suite_synergy_maps.png", "Synergy maps: ground truth and estimate") + "\n")

# ============================================================================================ benchmark
A("## 4. Estimator benchmark (T7)\n")
A(f"Source: {L('step2_benchmark_long.csv')} (9 Gaussian processes: AR(1) with phi = 0, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, AR(2) with coefficients (0.5, 0.3), AR(2) oscillator; lags (1,2); "
  f"N = 250, 500, 1000, 2000, 4000, 8000, 16000; {int(B.n_rep.iloc[0])} realisations per cell; truth = Gaussian closed form), {L('step2_benchmark_asymptote.csv')} (binned estimators at N = 4,000,000).\n")
def bb(p, n, e, q, col="bias"):
    return float(B[(B.process == p) & (B.n_samples == n) & (B.estimator == e) & (B.quantity == q)][col].iloc[0])
A("Bias of synergy S (bits; SD across 100 realisations in parentheses):\n")
A("| process (true S) | N | Gaussian copula | KSG | binned 4 | binned 4 + MM | binned 8 + MM |\n|---|---|---|---|---|---|---|")
for p in ("ar1_0.0", "ar1_0.9", "ar1_0.99", "ar2_mild", "ar2_osc"):
    tr = float(B[(B.process == p) & (B.quantity == "S")].truth.iloc[0])
    for n in (250, 1000, 4000, 16000):
        A(f"| {p} ({tr:.3f}) | {n} | " + " | ".join(f"{bb(p, n, e, 'S'):+.3f} ({bb(p, n, e, 'S', 'sd'):.3f})" for e in ("gaussian_copula", "ksg", "binned4", "binned4_mm", "binned8_mm")) + " |")
A("")
asy = lambda p, e, q: float(AS[(AS.process == p) & (AS.estimator == e)][q].iloc[0])
A(f"Findings. (i) The binned estimator has a discretisation bias that no sample size and no Miller-Madow correction removes: at N = 4,000,000 with 4 bins the AR(2) oscillator gives S = {asy('ar2_osc', 'binned4', 'S'):.3f} (truth {asy('ar2_osc', 'binned4', 'truth_S'):.3f}) and total {asy('ar2_osc', 'binned4', 'total'):.3f} (truth {asy('ar2_osc', 'binned4', 'truth_total'):.3f}); "
  f"AR(1) processes acquire spurious synergy that grows with autocorrelation (phi = 0.9: {asy('ar1_0.9', 'binned4', 'S'):.3f}; phi = 0.99: {asy('ar1_0.99', 'binned4', 'S'):.3f} bits; truth 0). "
  f"(ii) The Gaussian-copula estimator is consistent but biased downwards in short, strongly autocorrelated series: total information bias {bb('ar1_0.99', 250, 'gaussian_copula', 'total'):+.3f} bits at N = 250 and {bb('ar1_0.99', 4000, 'gaussian_copula', 'total'):+.3f} at N = 4000 for phi = 0.99; "
  f"S bias for the AR(2) oscillator {bb('ar2_osc', 250, 'gaussian_copula', 'S'):+.3f} (N = 250), {bb('ar2_osc', 1000, 'gaussian_copula', 'S'):+.3f} (N = 1000), {bb('ar2_osc', 8000, 'gaussian_copula', 'S'):+.3f} (N = 8000). "
  f"(iii) KSG has a similar small-N profile (AR(2) oscillator S bias {bb('ar2_osc', 250, 'ksg', 'S'):+.3f} at N = 250, {bb('ar2_osc', 8000, 'ksg', 'S'):+.3f} at N = 8000) and a small negative bias for independent data ({bb('ar1_0.0', 250, 'ksg', 'S'):+.3f} at N = 250, {bb('ar1_0.0', 16000, 'ksg', 'S'):+.3f} at N = 16000). "
  f"(iv) Where S is truly zero the Gaussian-copula estimate of S stays below {max(abs(bb(p, n, 'gaussian_copula', 'S')) for p in ('ar1_0.0', 'ar1_0.3', 'ar1_0.5', 'ar1_0.7', 'ar1_0.9', 'ar1_0.95', 'ar1_0.99') for n in (250, 500, 1000, 2000, 4000, 8000, 16000)):.4f} bits in every cell.\n")
A(IMG("fig_T7_estimator_benchmark.png", "Estimator benchmark") + "\n")
A("### The v1 sleep configuration in controlled form\n")
def vv(phi, n, e, q, col="mean"):
    return float(V[(V.phi == phi) & (V.n_samples == n) & (V.estimator == e) & (V.quantity == q)][col].iloc[0])
A(f"Source: {L('step2_v1config_null.csv')} (three mutually independent AR(1) series used as source 1, source 2 and target, sample-aligned; 6 quantile bins; {int(V.n_rep.iloc[0])} realisations per cell; the true value of every atom is 0).\n")
A("| N | AR(1) coefficient | plug-in R | plug-in S | S/R | first-order i.i.d. formula R / S | same with Bartlett N_eff R / S | Gaussian copula R / S | KSG R / S |\n|---|---|---|---|---|---|---|---|---|")
for n in (256, 7680):
    for phi in (0.0, 0.5, 0.9, 0.99, 0.999):
        A(f"| {n} | {phi:g} | {vv(phi, n, 'binned6', 'R'):.4f} | {vv(phi, n, 'binned6', 'S'):.4f} | {vv(phi, n, 'binned6', 'S') / vv(phi, n, 'binned6', 'R'):.1f} | "
          f"{vv(phi, n, 'binned6', 'R', 'predicted_bias_iid'):.4f} / {vv(phi, n, 'binned6', 'S', 'predicted_bias_iid'):.4f} | {vv(phi, n, 'binned6', 'R', 'predicted_bias_neff'):.3f} / {vv(phi, n, 'binned6', 'S', 'predicted_bias_neff'):.3f} | "
          f"{vv(phi, n, 'gaussian_copula', 'R'):.4f} / {vv(phi, n, 'gaussian_copula', 'S'):.4f} | {vv(phi, n, 'ksg', 'R'):.4f} / {vv(phi, n, 'ksg', 'S'):.4f} |")
A("")
imp = lambda phi, n: n * vv(phi, n, 'binned6', 'I1', 'predicted_bias_iid') / vv(phi, n, 'binned6', 'I1')
A(f"Findings. (i) With no dependence at all, the v1 estimator returns S = {vv(0.0, 256, 'binned6', 'S'):.2f}-{max(vv(p, 256, 'binned6', 'S') for p in (0.0, 0.5, 0.9, 0.99, 0.999)):.2f} bits at N = 256 for every autocorrelation level, "
  f"and at N = 7680 it returns R = {vv(0.99, 7680, 'binned6', 'R'):.4f}, S = {vv(0.99, 7680, 'binned6', 'S'):.4f} (S/R = {vv(0.99, 7680, 'binned6', 'S') / vv(0.99, 7680, 'binned6', 'R'):.1f}) for independent AR(1) series with phi = 0.99. "
  f"These are the magnitudes that v1 reported for sleep (copy of the lead's audit table, `ref_v1_bias_audit_summary_copy.csv`: 30-s windows, N3, n = {int(REF[(REF.win_sec == 30) & (REF.stage == 'N3')].n_subj.iloc[0])} subjects, observed R = {float(REF[(REF.win_sec == 30) & (REF.stage == 'N3')].R_obs.iloc[0]):.4f}, S = {float(REF[(REF.win_sec == 30) & (REF.stage == 'N3')].S_obs.iloc[0]):.4f}; "
  f"Wake, n = {int(REF[(REF.win_sec == 30) & (REF.stage == 'Wake')].n_subj.iloc[0])}, R = {float(REF[(REF.win_sec == 30) & (REF.stage == 'Wake')].R_obs.iloc[0]):.4f}, S = {float(REF[(REF.win_sec == 30) & (REF.stage == 'Wake')].S_obs.iloc[0]):.4f}, close to the phi = 0.9 row: R = {vv(0.9, 7680, 'binned6', 'R'):.4f}, S = {vv(0.9, 7680, 'binned6', 'S'):.4f}). Smoother signals give larger 'atoms', which is how a stage effect arises without any dependence. "
  f"(ii) Prediction. For i.i.d. samples the first-order plug-in formula (`tpid.plugin_bias_iid`) is accurate at N = 7680 (S {vv(0.0, 7680, 'binned6', 'S', 'predicted_bias_iid'):.4f} predicted, {vv(0.0, 7680, 'binned6', 'S'):.4f} observed) and too low at N = 256 ({vv(0.0, 256, 'binned6', 'S', 'predicted_bias_iid'):.3f} vs {vv(0.0, 256, 'binned6', 'S'):.3f}), where 216 states are filled by 256 samples. "
  f"Replacing N by the Bartlett effective sample size (`tpid.effective_n`) overpredicts the plug-in bias by a factor {vv(0.9, 7680, 'binned6', 'I1', 'predicted_bias_neff') / vv(0.9, 7680, 'binned6', 'I1'):.1f} (phi = 0.9) to {vv(0.99, 7680, 'binned6', 'I1', 'predicted_bias_neff') / vv(0.99, 7680, 'binned6', 'I1'):.1f} (phi = 0.99) for the pairwise MI at N = 7680: "
  f"the effective sample size implied by the observed pairwise bias is {imp(0.9, 7680):.0f} and {imp(0.99, 7680):.0f}, against Bartlett values of {vv(0.9, 7680, 'binned6', 'I1', 'n_eff_bartlett'):.0f} and {vv(0.99, 7680, 'binned6', 'I1', 'n_eff_bartlett'):.0f} (quantile-bin indicators decorrelate faster than the signal). "
  f"For the Gaussian-copula estimator the Bartlett-corrected formula (`tpid.gaussian_mi_bias`) predicts the pairwise MI bias well when N_eff is at least a few tens (N = 7680: phi = 0.9 predicted {vv(0.9, 7680, 'gaussian_copula', 'I1', 'predicted_bias_neff'):.4f}, observed {vv(0.9, 7680, 'gaussian_copula', 'I1'):.4f}; phi = 0.99 predicted {vv(0.99, 7680, 'gaussian_copula', 'I1', 'predicted_bias_neff'):.4f}, observed {vv(0.99, 7680, 'gaussian_copula', 'I1'):.4f}; "
  f"phi = 0.999, N_eff = {vv(0.999, 7680, 'gaussian_copula', 'I1', 'n_eff_bartlett'):.1f}: predicted {vv(0.999, 7680, 'gaussian_copula', 'I1', 'predicted_bias_neff'):.4f}, observed {vv(0.999, 7680, 'gaussian_copula', 'I1'):.4f}); the predictions for R and S separately are upper bounds, because R is a minimum of two noisy estimates "
  f"(observed R is {vv(0.9, 7680, 'gaussian_copula', 'R') / vv(0.9, 7680, 'gaussian_copula', 'R', 'predicted_bias_neff'):.2f} of the predicted value at phi = 0.9). "
  f"(iii) KSG without a Theiler window is not safe in this configuration: for independent series with phi = 0.99 and N = 7680 it returns S = {vv(0.99, 7680, 'ksg', 'S'):.3f} bits, more than the plug-in estimator.\n")
A(IMG("fig_v1_bias_mechanism.png", "v1 bias mechanism") + "\n")
A("### Resolution dependence of binned estimates, and KSG on deterministic maps\n")
rr = lambda p, b, q, c="none": float(RS[(RS.process == p) & (RS.n_bins == b) & (RS.correction == c)][q].iloc[0])
A(f"Source: {L('step2_binned_resolution.csv')} (one realisation of N = 4,000,000 per process, lags (1,2), plug-in), {L('step2_ksg_deterministic.csv')} (10 realisations per N).\n")
A("| bins | logistic S | logistic I1 | Henon S | AR(1) 0.9 S (truth 0) | AR(2) oscillator S (truth " + f"{rr('ar2_osc', 2, 'truth_S'):.3f}" + ") |\n|---|---|---|---|---|---|")
for b in (2, 4, 8, 16, 32, 64):
    A(f"| {b} | {rr('logistic', b, 'S'):.3f} | {rr('logistic', b, 'I1'):.3f} | {rr('henon', b, 'S'):.3f} | {rr('ar1_0.9', b, 'S', 'mm'):.3f} | {rr('ar2_osc', b, 'S', 'mm'):.3f} |")
A("")
kd = lambda p, n, q: float(KD[(KD.process == p) & (KD.n_samples == n)][q].iloc[0])
A(f"The binned logistic map shows 'synergy' of {min(rr('logistic', b, 'S') for b in (2, 4, 8, 16, 32, 64)):.2f}-{max(rr('logistic', b, 'S') for b in (2, 4, 8, 16, 32, 64)):.2f} bits at every resolution from 2 to 64 bins, although its true synergy is zero (Proposition 1); the pairwise information grows by about one bit per doubling of the bin count, as expected for a deterministic map. "
  f"The binned synergy of the AR(2) oscillator approaches its true value only slowly ({rr('ar2_osc', 4, 'S', 'mm'):.3f} with 4 bins, {rr('ar2_osc', 64, 'S', 'mm'):.3f} with 64). "
  f"KSG on the noise-free maps does not converge: logistic I1 = {kd('logistic', 1000, 'mean_I1'):.2f}, {kd('logistic', 4000, 'mean_I1'):.2f}, {kd('logistic', 16000, 'mean_I1'):.2f}, {kd('logistic', 64000, 'mean_I1'):.2f} bits at N = 1000, 4000, 16000, 64000 (two bits per fourfold N) with S = {kd('logistic', 64000, 'mean_S'):.2f}; "
  f"Henon S = {kd('henon', 1000, 'mean_S'):.2f} -> {kd('henon', 64000, 'mean_S'):.2f}. With 5% observation noise the estimates converge: logistic S = {kd('logistic_noise', 16000, 'mean_S'):.3f} and {kd('logistic_noise', 64000, 'mean_S'):.3f} at N = 16000 and 64000; Henon S = {kd('henon_noise', 16000, 'mean_S'):.3f} and {kd('henon_noise', 64000, 'mean_S'):.3f}.\n")

# ============================================================================================ nonlinear check
A("## 5. Nonlinear check: KSG on data versus gaussianized surrogates\n")
nr, nsur, nsm = int(NL.n_realisations.iloc[0]), int(NL.n_surrogates.iloc[0]), int(NL.n_samples.iloc[0])
A(f"Source: {L('step2_nonlinear_check.csv')}, {L('step2_nonlinear_check_raw.csv')} ({nr} realisations per process, N = {nsm}, {nsur} surrogates per realisation from `tpid.gaussianized_surrogate`, KSG k = 4, lag pairs (1,2), (1,3), (2,3), (2,4), (5,10)). "
  f"Entries are the fraction of the {nr} realisations in which the data value exceeds all {nsur} surrogates (one-sided rank p = 1/{nsur + 1} = {1 / (nsur + 1):.3f} per realisation). "
  "'KSG' compares KSG values directly, as prescribed. 'KSG - GC' compares the difference between the KSG and the Gaussian-copula estimate computed on the same series.\n")
def nf(p, a, b, q, col="frac_real_data_above_all_surr"):
    return float(NL[(NL.process == p) & (NL.l1 == a) & (NL.l2 == b) & (NL.quantity == q)][col].iloc[0])
A("| process | pair | total: KSG | total: KSG - GC | S: KSG | S: KSG - GC | data / surrogate mean of KSG total | data / surrogate mean of KSG S |\n|---|---|---|---|---|---|---|---|")
for p in ("iid", "ar1_0.9", "ar2_osc", "ar2_cubed", "sine", "logistic", "logistic_noise", "henon", "henon_noise", "xgv"):
    for a, b in ((1, 2), (2, 3), (5, 10)):
        A(f"| {p} | ({a},{b}) | {nf(p, a, b, 'total'):.1f} | {nf(p, a, b, 'total_minus_gc'):.1f} | {nf(p, a, b, 'S'):.1f} | {nf(p, a, b, 'S_minus_gc'):.1f} | "
          f"{nf(p, a, b, 'total', 'data_mean'):.3f} / {nf(p, a, b, 'total', 'surrogate_mean'):.3f} | {nf(p, a, b, 'S', 'data_mean'):.3f} / {nf(p, a, b, 'S', 'surrogate_mean'):.3f} |")
A("")
lin = [("ar1_0.9", a, b) for a, b in ((1, 2), (1, 3), (2, 3), (2, 4), (5, 10))] + [("ar2_osc", a, b) for a, b in ((1, 2), (1, 3), (2, 3), (2, 4), (5, 10))] + [("ar2_cubed", a, b) for a, b in ((1, 2), (1, 3), (2, 3), (2, 4), (5, 10))] + [("iid", a, b) for a, b in ((1, 2), (1, 3), (2, 3), (2, 4), (5, 10))]
A(f"Findings. (i) Where the data do not exceed the surrogates: i.i.d. noise, AR(1), the AR(2) oscillator and its cubed version (a static monotone nonlinearity, invisible to any copula-based estimate) under the difference statistic: "
  f"the mean exceedance fraction over these {len(lin)} process-pair cells is {np.mean([nf(p, a, b, 'total_minus_gc') for p, a, b in lin]):.3f} for total and {np.mean([nf(p, a, b, 'S_minus_gc') for p, a, b in lin]):.3f} for S (nominal {1 / (nsur + 1):.3f}). "
  f"(ii) The direct KSG comparison is not valid for strongly predictable linear processes: the Gaussian AR(2) oscillator 'exceeds' all surrogates in {nf('ar2_osc', 1, 2, 'total'):.1f} of realisations for total and {nf('ar2_osc', 1, 2, 'S'):.1f} for S at lags (1,2), "
  f"and the cubed version in {nf('ar2_cubed', 1, 2, 'total'):.1f} and {nf('ar2_cubed', 1, 2, 'S'):.1f}. The cause is that the surrogates do not reproduce the Gaussian-copula tPID of the data exactly (the Gaussian-copula total of the data exceeds all surrogates in {nf('ar2_osc', 1, 2, 'gc_total'):.1f} of realisations; Section 10, issue 1). "
  f"(iii) Where the data exceed the surrogates under both statistics: the logistic and Henon maps with and without observation noise (total information at all three pairs in {min(nf(p, a, b, 'total_minus_gc') for p in ('logistic', 'henon', 'logistic_noise', 'henon_noise') for a, b in ((1, 2), (2, 3), (5, 10))):.1f} of realisations), "
  f"the noisy sinusoid (total), and the XOR-gated variance process at exactly the two pairs with non-zero ground truth, (1,2) and (1,3) (S: {nf('xgv', 1, 2, 'S_minus_gc'):.1f} and {nf('xgv', 1, 3, 'S_minus_gc'):.1f}; at (2,3), (2,4), (5,10): {nf('xgv', 2, 3, 'S_minus_gc'):.1f}, {nf('xgv', 2, 4, 'S_minus_gc'):.1f}, {nf('xgv', 5, 10, 'S_minus_gc'):.1f}), which localises the dependence to the correct lag pairs. "
  f"(iv) Synergy specifically: Henon exceeds at (1,2), (1,3), (2,3), (2,4) (fractions {nf('henon', 1, 2, 'S_minus_gc'):.1f}, {nf('henon', 1, 3, 'S_minus_gc'):.1f}, {nf('henon', 2, 3, 'S_minus_gc'):.1f}, {nf('henon', 2, 4, 'S_minus_gc'):.1f}) and falls below all surrogates at (5,10) ({nf('henon', 5, 10, 'S_minus_gc', 'frac_real_data_below_all_surr'):.1f}); "
  f"the logistic map's KSG synergy is below every surrogate at all five pairs (smallest fraction {min(nf('logistic', a, b, 'S_minus_gc', 'frac_real_data_below_all_surr') for a, b in ((1, 2), (1, 3), (2, 3), (2, 4), (5, 10))):.1f}; negative values, an estimator artefact of deterministic dependence); "
  f"with observation noise the logistic map exceeds in S at (2,3) ({nf('logistic_noise', 2, 3, 'S_minus_gc'):.1f}) but not at (1,2) ({nf('logistic_noise', 1, 2, 'S_minus_gc'):.1f}).\n")

# ============================================================================================ multilag
A("## 6. Multi-lag Shannon observables (T1)\n")
A(f"Source: {L('step2_multilag.csv')}. Predictive information I(X[t]; lags) and O-information of (X[t], lags), without any PID. Gaussian processes: closed form; binary processes: exact pmf; "
  "nonlinear continuous processes: Gaussian copula (N = 200,000), median-binarised plug-in (N = 1,000,000) and, for predictive information only, KSG (N = 10,000).\n")
def mlv(p, m, lags, q):
    d = ML[(ML.process == p) & (ML.method.str.startswith(m)) & (ML.lags == lags)]
    return float(d[q].iloc[0])
LS = ["(1, 2)", "(1, 2, 3)", "(1, 2, 3, 4)", "(1, 2, 3, 4, 5)", "(1, 2, 3, 4, 5, 6)", "(1, 2, 5, 6)"]
A("| process (method) | quantity | lags 1-2 | 1-3 | 1-4 | 1-5 | 1-6 | (1,2,5,6) |\n|---|---|---|---|---|---|---|---|")
for p, m in (("ar1_0.9", "Gaussian closed"), ("ar2_osc", "Gaussian closed"), ("powerlaw_beta1", "Gaussian closed"), ("copy", "exact"), ("xor", "exact"), ("hier", "exact"),
             ("henon_noise", "median"), ("xgv", "median")):
    for q, nm in (("pred_info", "predictive information"), ("oinfo", "O-information")):
        A(f"| {p} ({ML[(ML.process == p) & (ML.method.str.startswith(m))].method.iloc[0]}) | {nm} | " + " | ".join(f"{mlv(p, m, l, q):.3f}" for l in LS) + " |")
for p in ("xgv", "henon_noise", "logistic_noise"):
    A(f"| {p} (KSG k=4, N=10000) | predictive information | " + " | ".join(f"{mlv(p, 'KSG', l, 'pred_info'):.3f}" for l in LS) + " |")
A("")
A(f"Findings. (i) Predictive information saturates at the Markov order: AR(1) {mlv('ar1_0.9', 'Gaussian closed', LS[0], 'pred_info'):.3f} bits for every lag set containing lag 1; AR(2) oscillator {mlv('ar2_osc', 'Gaussian closed', LS[0], 'pred_info'):.3f} from two lags on; "
  f"the hierarchical process stays at {mlv('hier', 'exact', LS[0], 'pred_info'):.3f}-{mlv('hier', 'exact', LS[3], 'pred_info'):.3f} bits until lag 6 enters ({mlv('hier', 'exact', LS[4], 'pred_info'):.3f}; the same value with lags (1,2,5,6): {mlv('hier', 'exact', LS[5], 'pred_info'):.3f}). "
  "The increment of predictive information when a lag is added is a conditional mutual information, a Shannon observable that locates higher-order memory without a PID. "
  f"(ii) O-information of two lags is the co-information R - S (XOR {mlv('xor', 'exact', LS[0], 'oinfo'):.3f}, AR(2) oscillator {mlv('ar2_osc', 'Gaussian closed', LS[0], 'oinfo'):.3f}: synergy-dominated; AR(1) {mlv('ar1_0.9', 'Gaussian closed', LS[0], 'oinfo'):.3f}: redundancy-dominated). "
  f"With more adjacent lags it turns positive for every process with pairwise memory (AR(2) oscillator {mlv('ar2_osc', 'Gaussian closed', LS[1], 'oinfo'):+.3f} with 3 lags, {mlv('ar2_osc', 'Gaussian closed', LS[4], 'oinfo'):+.3f} with 6; XOR {mlv('xor', 'exact', LS[1], 'oinfo'):+.3f} with 3, {mlv('xor', 'exact', LS[2], 'oinfo'):+.3f} with 4), "
  "because each added neighbouring lag adds redundancy among the sources. The sign of the O-information is therefore a property of the lag set and must be reported with it. "
  f"(iii) Estimator limits: the KSG predictive information of the XOR-gated variance process falls from {mlv('xgv', 'KSG', LS[0], 'pred_info'):.3f} (2 lags) to {mlv('xgv', 'KSG', LS[4], 'pred_info'):.3f} bits (6 lags) although the true value cannot decrease when lags are added (exact value with lags (1,2): {float(SU[(SU.process == 'xgv') & (SU.l1 == 1) & (SU.l2 == 2) & (SU.estimator == 'truth')].mean_total.iloc[0]):.3f}); "
  f"median binarisation removes this process's dependence entirely ({abs(mlv('xgv', 'median', LS[0], 'pred_info')):.3f} bits).\n")

# ============================================================================================ autocorrelation contrast
A("## 7. Contrast with autocorrelation (T4, T5, T6)\n")
A("### T5: AR(1) scaling against -1/2 log2(1 - rho^2)\n")
ok2 = AR1[AR1.theory_I_l2 > 1e-3]; ok1 = AR1[AR1.theory_I_l1 > 1e-3]
A(f"Source: {L('step3_ar1_scaling.csv')} (phi = 0.5, 0.9, 0.99; 45 pairs of lags 1,2,3,4,6,8,12,16,24,32; {int(AR1.n_rep.iloc[0])} realisations of N = {int(AR1.n_samples.iloc[0])}; Gaussian-copula estimator). "
  f"By Proposition 1, R = I(l2) = -1/2 log2(1 - phi^(2 l2)) and total = I(l1). For the {len(ok2)} of {len(AR1)} process-pair cells with a theoretical value above 0.001 bits the estimated redundancy is within a factor "
  f"{2 ** np.abs(np.log2(ok2.mean_R / ok2.theory_I_l2)).max():.3f} of the identity line, and total information ({len(ok1)} cells) within a factor {2 ** np.abs(np.log2(ok1.mean_total / ok1.theory_I_l1)).max():.3f}; "
  f"the largest deviations are at phi = 0.99 (estimated/true redundancy {float((AR1[AR1.phi == 0.99].mean_R / AR1[AR1.phi == 0.99].theory_I_l2).min()):.3f}-{float((AR1[AR1.phi == 0.99].mean_R / AR1[AR1.phi == 0.99].theory_I_l2).max()):.3f}, the small-sample bias of Section 4). "
  f"Below about 1e-4 bits the estimates sit on the estimator floor (1/(2N ln 2) = {1 / (2 * 20000 * np.log(2)):.1e} bits). Maximum estimated synergy over all cells: {AR1.mean_S.max():.1e} bits.\n")
A(IMG("fig_T5_ar1_scaling.png", "AR(1) scaling") + "\n")
A("### T6: oscillatory processes, where synergy comes from\n")
sv = lambda p, e, tau, q: float(TS[(TS.process == p) & (TS.estimator == e) & (TS.tau == tau)]["mean_" + q].iloc[0])
om_s = OM[OM.process == "sine"]; pk = om_s.loc[om_s.S.idxmax()]; om_a = OM[OM.process == "ar2_osc"]; pka = om_a.loc[om_a.S.idxmax()]
tmk = TM.loc[TM.S.idxmax()]
nsv = lambda sd, lab, q: float(NS[(NS.noise_sd == sd) & (NS.pair_label.str.startswith(lab))][q].iloc[0])
A(f"Source: {L('step3_osc_maps_analytic.csv')}, {L('step3_osc_tauscan.csv')}, {L('step3_sine_truth_map.csv')}, {L('step3_sine_noise_scale.csv')}. Processes: x[t] = sin(2 pi t/T) + N(0, 0.2^2), T = 20 (the v1 sinusoid), and a Gaussian AR(2) oscillator with period 20 and pole modulus 0.95.\n")
A("**Gaussian model of the sinusoid.** Its ACF is rho(k) = a cos(w k), w = 2 pi/T, a = P/(P + s^2) with signal power P = 1/2 and noise variance s^2, so 1/(1 - a) = 1 + SNR. With c1 = cos(w l1), c2 = cos(w l2), cd = cos(w (l2 - l1)):\n\n"
  "- I1 = -1/2 log2(1 - a^2 c1^2), I2 = -1/2 log2(1 - a^2 c2^2);\n"
  "- I12 = 1/2 log2[(1 - a^2 cd^2) / ((1 - a)(1 + a - 2 a^2 c1 c2 cd))], using c1^2 + c2^2 + cd^2 = 1 + 2 c1 c2 cd (the three cosines come from a rank-2 process);\n"
  "- S = I12 - max(I1, I2), R = min(I1, I2).\n")
A("Consequences. (1) *Period T/2.* All atoms depend on the lags only through squared cosines and the product c1 c2 cd, which are unchanged when either lag is shifted by T/2; the lag-pair map therefore repeats with period T/2 in each lag, twice as fast as the ACF. "
  "(2) *Where synergy peaks.* Two noisy samples of a sinusoid that are not half a period apart determine its amplitude and phase, so I12 is large (of order 1/2 log2(1 + SNR)) for every pair with sin(w (l2 - l1)) != 0, while each single lag carries at most -1/2 log2(1 - a^2). "
  f"Synergy is the gap between the two. It is largest where the two lags sit symmetrically about a quarter period (modulo T/2), so that neither single-lag correlation is large and the sources are far from collinear: the maximum over lags 1-40 is {pk.S:.3f} bits at ({int(pk.l1)},{int(pk.l2)}), where rho(l1) = {pk.r1:+.3f}, rho(l2) = {pk.r2:+.3f}, rho(l2-l1) = {pk.r12:+.3f}. "
  f"(3) *Degenerate pairs.* If l2 - l1 is a multiple of T/2 the sources are collinear (rho(l2-l1) = ±a) and the second source only averages noise: S({int(NS[(NS.noise_sd == 0.2) & NS.pair_label.str.startswith('collinear sources (2,12)')].l1.iloc[0])},{int(NS[(NS.noise_sd == 0.2) & NS.pair_label.str.startswith('collinear sources (2,12)')].l2.iloc[0])}) = {nsv(0.2, 'collinear sources (2,12)', 'S'):.3f} bits. "
  f"If one lag is at a quarter period and the other at a half period, e.g. (5,10), then rho(l1) = 0 and rho(l2-l1) = 0, the near source adds nothing and S = {nsv(0.2, 'pair (5,10)', 'S'):.3f}. "
  f"(4) *The noise level sets the scale.* At a pair with uncorrelated sources, (3,8), I12 = {nsv(0.05, 'generic pair', 'total'):.2f}, {nsv(0.1, 'generic pair', 'total'):.2f}, {nsv(0.2, 'generic pair', 'total'):.2f}, {nsv(0.4, 'generic pair', 'total'):.2f}, {nsv(0.8, 'generic pair', 'total'):.2f} bits "
  f"and S = {nsv(0.05, 'generic pair', 'S'):.2f}, {nsv(0.1, 'generic pair', 'S'):.2f}, {nsv(0.2, 'generic pair', 'S'):.2f}, {nsv(0.4, 'generic pair', 'S'):.2f}, {nsv(0.8, 'generic pair', 'S'):.2f} bits for noise SD 0.05, 0.1, 0.2, 0.4, 0.8 "
  f"(1/2 log2(1 + SNR) = {nsv(0.05, 'generic pair', 'half_log2_1_plus_snr'):.2f}, {nsv(0.1, 'generic pair', 'half_log2_1_plus_snr'):.2f}, {nsv(0.2, 'generic pair', 'half_log2_1_plus_snr'):.2f}, {nsv(0.4, 'generic pair', 'half_log2_1_plus_snr'):.2f}, {nsv(0.8, 'generic pair', 'half_log2_1_plus_snr'):.2f}). "
  "As the noise vanishes the 3x3 covariance becomes singular and synergy diverges: for a noisy sinusoid, the size of the synergy atom measures the signal-to-noise ratio, not a property of the oscillation.\n")
A(f"**Along the v1-like scan (l1 = tau, l2 = 2 tau)** the Gaussian closed form gives S = {sv('sine', 'analytic_gaussian_acf', 3, 'S'):.3f} bits at tau = 3 and 7, {sv('sine', 'analytic_gaussian_acf', 5, 'S'):.3f} at tau = T/4 and {sv('sine', 'analytic_gaussian_acf', 10, 'S'):.3f} at tau = T/2; "
  f"simulated Gaussian estimates on the raw series agree (tau = 3: {sv('sine', 'gaussian_raw', 3, 'S'):.3f}; 20 realisations, N = 10,000).\n")
A(f"**The sinusoid is not a Gaussian process.** Its exact atoms (equal-weight mixture over the 20 phases, Monte-Carlo integration of the exact density, standard error of I12 <= {TS[TS.estimator == 'exact_mixture'].se_total.max():.4f} bits) differ from the Gaussian model: "
  f"at a quarter period the true pairwise information is {sv('sine', 'exact_mixture', 5, 'I1'):.3f} bits, not 0, because x[t-T/4] determines |x[t]|. KSG recovers the exact values (max abs error over tau = 1..20: S {np.abs(TS[(TS.process == 'sine') & (TS.estimator == 'ksg')].sort_values('tau').mean_S.values - TS[(TS.process == 'sine') & (TS.estimator == 'exact_mixture')].sort_values('tau').mean_S.values).max():.3f}, "
  f"I1 {np.abs(TS[(TS.process == 'sine') & (TS.estimator == 'ksg')].sort_values('tau').mean_I1.values - TS[(TS.process == 'sine') & (TS.estimator == 'exact_mixture')].sort_values('tau').mean_I1.values).max():.3f} bits; 10 realisations, N = 10,000), "
  f"whereas the Gaussian-copula estimator is far too low (tau = 3: S = {sv('sine', 'gaussian_copula', 3, 'S'):.3f} vs exact {sv('sine', 'exact_mixture', 3, 'S'):.3f}; I(T/2) = {sv('sine', 'gaussian_copula', 10, 'I1'):.3f} vs {sv('sine', 'exact_mixture', 10, 'I1'):.3f}). "
  f"The exact synergy map over lags 1-20 peaks at ({int(tmk.l1)},{int(tmk.l2)}) with {tmk.S:.3f} bits ({L('step3_sine_truth_map.csv')}).\n")
A(f"**AR(2) oscillator (exactly Gaussian).** S(1,2) = -1/2 log2(1 - a2^2) = {pka.S:.3f} bits is the global maximum of the map (pair ({int(pka.l1)},{int(pka.l2)})); synergy decays with both lags and is modulated at period T/2 "
  f"(scan values: tau = 5: {sv('ar2_osc', 'analytic_gaussian_acf', 5, 'S'):.3f}, tau = 7: {sv('ar2_osc', 'analytic_gaussian_acf', 7, 'S'):.3f}, tau = 10: {sv('ar2_osc', 'analytic_gaussian_acf', 10, 'S'):.3f}). "
  f"Gaussian-copula estimates agree with the closed form (tau = 1: {sv('ar2_osc', 'gaussian_copula', 1, 'S'):.3f} vs {sv('ar2_osc', 'analytic_gaussian_acf', 1, 'S'):.3f}; tau = 7: {sv('ar2_osc', 'gaussian_copula', 7, 'S'):.3f} vs {sv('ar2_osc', 'analytic_gaussian_acf', 7, 'S'):.3f}); "
  f"KSG carries a positive offset of about {np.mean([sv('ar2_osc', 'ksg', t, 'S') - sv('ar2_osc', 'analytic_gaussian_acf', t, 'S') for t in range(9, 21)]):.3f} bits where the true synergy is below 0.05 bits (tau = 9..20).\n")
A(IMG("fig_T6_oscillator_lagpairs.png", "Oscillators: ACF, atoms along the scan, synergy map") + "\n")
A(IMG("fig_T6_supp_sinusoid_estimators.png", "Noisy sinusoid: exact values and estimators") + "\n")
A("### T4: the ACF, the partial ACF and the Gaussian tPID map side by side\n")
pw = PW
_apm = R('step3_acf_pacf_maps.csv'); pl_max_S = float(_apm[_apm.process.str.startswith('1/f')].S.max())
A(f"Source: {L('step3_acf_pacf_curves.csv')}, {L('step3_acf_pacf_maps.csv')}, {L('step3_powerlaw_check.csv')}. For AR(1) the partial ACF is zero beyond lag 1 and S = 0 for every pair; the redundancy map is the far-lag mutual information. "
  f"For the AR(2) oscillator pacf(2) = a2 = {C.AR2_OSC[1]:.4f} gives S(1,2) = {pka.S:.3f} bits. For 1/f noise (exponent 1, knee at 0.002 cycles/sample) the partial ACF decays slowly and the synergy map is small but non-zero everywhere "
  f"(maximum {pl_max_S:.3f} bits over lags 1-30); the closed form was checked by simulation "
  f"(max abs difference of S over 15 pairs: {np.abs(pw.sim_mean_S - pw.theory_S).max():.4f} bits; total: {np.abs(pw.sim_mean_total - pw.theory_total).max():.4f} bits; {int(pw.n_rep.iloc[0])} realisations, N = {int(pw.n_samples.iloc[0])}).\n")
A(IMG("fig_T4_acf_pacf_vs_tpid.png", "ACF, partial ACF and Gaussian tPID maps") + "\n")

# ============================================================================================ PhiID note
ph = PH[PH.model.str.startswith("raw")].set_index("tau")
PC = R("step3_phiid_phyid_check.csv"); pcv = lambda tau, atom, col: float(PC[(PC.tau == tau) & (PC.atom == atom)][col].iloc[0])
sts_list = ", ".join("%.2f" % ph.loc[t, "sts_nats"] for t in range(1, 11))
A("## 8. Note for the response letter (not for the paper): the 'wide oscillations' and the ±0.98 / 1.95 values of v1 Fig. 4 and Fig. 6\n")
A(f"Source: {L('step3_phiid_sine_scan.csv')} (MMI PhiID atoms from the 4x4 Gaussian covariance of (x[t], x[t+tau], x[t+2tau], x[t+3tau]) built from the theoretical ACF; own implementation of the MMI double-redundancy lattice, checked against `phyid` on the v1 series (" + f"{L('step3_phiid_phyid_check.csv')}: `phyid` returns xtx = {pcv(5, 'xtx', 'phyid_value'):.3f}, sts = {pcv(5, 'sts', 'phyid_value'):.3f} at tau = T/4 for seed 42, N = 12,000; own lattice {pcv(5, 'xtx', 'own_lattice_nats'):.3f} and {pcv(5, 'sts', 'own_lattice_nats'):.3f} nats).\n")
A(f"1. *Units.* `phyid` evaluates Gaussian entropies with natural logarithms, so the v1 Gaussian PhiID values are in nats although they were labelled bits (the discrete estimator uses log2, so v1 Fig. 8 compared nats with bits). In bits the tau = T/4 values are {ph.loc[5, 'xtx_bits']:.3f} and {ph.loc[5, 'sts_bits']:.3f}; in nats {ph.loc[5, 'xtx_nats']:.3f} and {ph.loc[5, 'sts_nats']:.3f}, which are the v1 numbers 0.98 and 1.95.\n"
  f"2. *What 0.98 is.* At tau = T/4, rho(tau) = rho(3 tau) = 0 and rho(2 tau) = -a = {ph.loc[5, 'rho_2tau']:.3f}. The embedding splits into two mutually uncorrelated antiphase pairs, (x[t], x[t+T/2]) and (x[t+T/4], x[t+3T/4]). Each pair carries I = -1/2 ln(1 - a^2) = {ph.loc[5, 'xtx_nats']:.3f} nats ({ph.loc[5, 'xtx_bits']:.3f} bits). "
  "This number is the mutual information implied by the autocorrelation at lag 2 tau = T/2; it is set by the noise level (a -> 1 makes each pair collinear and the value diverges). The 4-point covariance is not singular there "
  f"(determinant {ph.loc[5, 'det_cov']:.3f}, condition number {ph.loc[5, 'cond_cov']:.0f}); it is block-diagonal with two nearly collinear blocks.\n"
  f"3. *What 1.95 is.* The total past-future information is the sum of the two independent channels, 2 I = {ph.loc[5, 'tdmi_nats']:.3f} nats. Under the MMI redundancy, two independent sources that each inform a joint target are assigned redundancy min(I, I) = I and, by the lattice arithmetic, synergy; "
  "this is the known double counting of MMI for independent channels. Solving the 16-atom lattice gives xtx = yty = I, rts = str = I, xts = yts = stx = sty = -I and sts = 2 I: the ±0.98 entries cancel pairwise and the only non-cancelling content is xtx + yty = 2 I. "
  "So 'sts = 1.95' is twice the lag-T/2 autocorrelation information, produced by MMI double counting; it is not information 'that no proper subset can provide', and it is not independent of autocorrelation.\n"
  f"4. *The oscillations with tau.* Across tau the synergistic-storage atom takes the values {sts_list} nats for tau = 1..10 and repeats with period T/2. It jumps between regimes because the min() operations of MMI switch branches as the squared correlations rho(tau)^2, rho(2 tau)^2, rho(3 tau)^2 cross each other: "
  f"at tau = T/2 all four points are collinear and the redundancy atom dominates (rtr = {ph.loc[10, 'rtr_nats']:.3f} of {ph.loc[10, 'tdmi_nats']:.3f} nats; the v1 value 0.97), at tau = T/4 the two-channel configuration above occurs, and in between the atoms are differences of large, noise-controlled terms. The same ACF explains every value; no higher-order structure is involved.\n")

# ============================================================================================ families
A("## 9. Toy families separating temporal PID from standard metrics (step 4)\n")
nrep4, ns4 = int(S4.n_rep.iloc[0]), int(S4.n_samples.iloc[0])
A(f"Source: {L('step4_families_summary.csv')}, {L('step4_families_raw.csv')}, {L('step4_matched_params.csv')}, {L('step4_discriminability.csv')}, {L('step4_matched_spectrum_tests.csv')}, {L('step4_surrogate_identity_check.csv')}. "
  f"{nrep4} realisations of N = {ns4} samples per family member; a sampling rate of 250 Hz is assumed so that band power and the aperiodic exponent are defined (lag pairs (1,2), (2,4), (5,10), (10,20) = 4/8, 8/16, 20/40, 40/80 ms). "
  "tPID measures: Gaussian-copula total, R, S, S/(S+R), co-information per pair; multilag predictive information and O-information for lags 1-6. Standard metrics (`tpid.metrics`): tau_e, tau_int, LZc, aperiodic exponent (specparam, 1-45 Hz), relative band powers, linear predictive information / entropy rate (AR model, order by BIC).\n")
def fm(fam, member, col):
    return float(S4[(S4.family == fam) & (S4.member == member) & (S4.series == "data")][col].iloc[0])
def di(fam, m):
    return float(DI[(DI.family == fam) & (DI.measure == m)].range_over_sd.iloc[0])
A("**(i) AR(1), coefficient swept from 0.1 to 0.99.**\n")
A("| phi | tau_e (ms) | LZc | aperiodic exponent | relative alpha | linear pred. info (bits) | tPID total (1,2) | R (1,2) | S (1,2) |\n|---|---|---|---|---|---|---|---|---|")
for phi in (0.1, 0.5, 0.9, 0.99):
    m = f"phi={phi}"
    A(f"| {phi} | {fm('i_ar1', m, 'mean_tau_e_ms'):.1f} | {fm('i_ar1', m, 'mean_lzc'):.3f} | {fm('i_ar1', m, 'mean_exponent'):.2f} | {fm('i_ar1', m, 'mean_rel_alpha'):.3f} | {fm('i_ar1', m, 'mean_pred_info_ar'):.3f} | "
      f"{fm('i_ar1', m, 'mean_gc_total_1_2'):.3f} | {fm('i_ar1', m, 'mean_gc_R_1_2'):.3f} | {fm('i_ar1', m, 'mean_gc_S_1_2'):.4f} |")
A("")
ar1 = S4[S4.family == "i_ar1"]
A(f"Every standard metric moves (range across members divided by pooled within-member SD: tau_e {di('i_ar1', 'tau_e_ms'):.0f}, LZc {di('i_ar1', 'lzc'):.0f}, exponent {di('i_ar1', 'exponent'):.0f}, predictive information {di('i_ar1', 'pred_info_ar'):.0f}), and so do total information ({di('i_ar1', 'gc_total_1_2'):.0f}) and redundancy ({di('i_ar1', 'gc_R_1_2'):.0f}); "
  f"synergy stays at zero (largest member mean over the four lag pairs: {max(ar1[f'mean_gc_S_{a}_{b}'].max() for a, b in ((1, 2), (2, 4), (5, 10), (10, 20))):.4f} bits; range/SD {di('i_ar1', 'gc_S_1_2'):.1f}). "
  f"The tPID total at (1,2) equals the linear predictive information to within {np.abs(ar1.mean_gc_total_1_2 - ar1.mean_pred_info_ar).max():.3f} bits for every member: for an AR(1) process the total is the entropy-rate information, as Pedro's sleep comment anticipated. "
  f"Caveat: S/(S+R) is undefined when both atoms are at the estimator floor (it is then a ratio of two estimation errors); it is reported only where S + R > 0.01 bits "
  f"(for AR(1) phi = 0.1 the ratio at (1,2) is defined in {int(S4[(S4.family == 'i_ar1') & (S4.member == 'phi=0.1')].n_valid_gc_Sfrac_1_2.iloc[0])} of {nrep4} realisations).\n")
A("**(ii) AR(2) processes matched to AR(1) phi = 0.9 on one standard metric.** Closed-form parameters and theoretical values are in the matched-parameter file; measured values:\n")
A("| matched metric | a2 | a1 | matched metric, measured | S/(S+R) (1,2): theory | measured (mean ± SD) | S (1,2) | LZc | tau_e (ms) | exponent | linear pred. info |\n|---|---|---|---|---|---|---|---|---|---|---|")
for fam, col, nm in (("ii_a_match_acf1", "mean_acf_lag1", "lag-1 autocorrelation"), ("ii_b_match_predinfo", "mean_pred_info_ar", "linear predictive information"), ("ii_c_match_tau_e", "mean_tau_e_ms", "tau_e (ms)"), ("ii_d_match_lzc", "mean_lzc", "LZc")):
    for _, r in MP[MP.set == fam].sort_values("a2").iterrows():
        m = f"a2={r.a2}"
        A(f"| {nm} | {r.a2:g} | {r.a1:.4f} | {fm(fam, m, col):.3f} | {('%.3f' % r.theory_Sfrac_1_2) if pd.notna(r.theory_Sfrac_1_2) else 'undefined (S = R = 0)'} | {(('%.3f ± %.3f' % (fm(fam, m, 'mean_gc_Sfrac_1_2'), fm(fam, m, 'sd_gc_Sfrac_1_2'))) if pd.notna(fm(fam, m, 'mean_gc_Sfrac_1_2')) else 'undefined')} | {fm(fam, m, 'mean_gc_S_1_2'):.3f} | {fm(fam, m, 'mean_lzc'):.3f} | {fm(fam, m, 'mean_tau_e_ms'):.1f} | {fm(fam, m, 'mean_exponent'):.2f} | {fm(fam, m, 'mean_pred_info_ar'):.3f} |")
A("")
A(f"With the lag-1 autocorrelation fixed at 0.9 the synergy fraction ranges from {MP[MP.set == 'ii_a_match_acf1'].theory_Sfrac_1_2.min():.3f} to {MP[MP.set == 'ii_a_match_acf1'].theory_Sfrac_1_2.max():.3f}; with predictive information (entropy rate) fixed, from {MP[MP.set == 'ii_b_match_predinfo'].theory_Sfrac_1_2.min():.3f} to {MP[MP.set == 'ii_b_match_predinfo'].theory_Sfrac_1_2.max():.3f}; "
  f"with tau_e fixed, to {MP[MP.set == 'ii_c_match_tau_e'].theory_Sfrac_1_2.max():.3f}; with LZc fixed (measured {S4[S4.family == 'ii_d_match_lzc'].mean_lzc.min():.3f}-{S4[S4.family == 'ii_d_match_lzc'].mean_lzc.max():.3f}), to {MP[MP.set == 'ii_d_match_lzc'].theory_Sfrac_1_2.max():.3f}. "
  f"Range/SD of S/(S+R) at (1,2) in the four sets: {di('ii_a_match_acf1', 'gc_Sfrac_1_2'):.0f}, {di('ii_b_match_predinfo', 'gc_Sfrac_1_2'):.0f}, {di('ii_c_match_tau_e', 'gc_Sfrac_1_2'):.0f}, {di('ii_d_match_lzc', 'gc_Sfrac_1_2'):.0f}; of the matched metric: {di('ii_a_match_acf1', 'acf_lag1'):.1f}, {di('ii_b_match_predinfo', 'pred_info_ar'):.1f}, {di('ii_c_match_tau_e', 'tau_e_ms'):.1f}, {di('ii_d_match_lzc', 'lzc'):.1f}. "
  f"In the member with a1 = 0, a2 = -0.9 (two interleaved AR(1) chains) the lag-1 source is uninformative, S = R = 0 and the whole predictive information is unique to the far lag (U2 = {float(MP[(MP.set == 'ii_b_match_predinfo') & (MP.a2 == -0.9)].theory_U2_1_2.iloc[0]):.3f} bits); the ratio is undefined there. "
  "No single scalar summary of the ACF fixes the synergy-redundancy balance. In each set the other standard metrics also differ between members (table), because each set is matched on one metric only; a description of the whole spectrum would separate the members as well.\n")
A(IMG("fig_step4_ar1_and_matched_sets.png", "AR(1) sweep and matched sets") + "\n")
A("**(iii) 1/f^beta noise and (iv) 10-Hz oscillation on a 1/f^beta background.**\n")
A("| family | member | fitted exponent | relative alpha | S/(S+R) (1,2) theory / measured | S/(S+R) (5,10) theory / measured | S/(S+R) (10,20) theory / measured | total (1,2) theory / measured |\n|---|---|---|---|---|---|---|---|")
for fam in ("iii_powerlaw", "iv_a_osc_power", "iv_b_osc_exponent"):
    for _, r in S4[S4.family == fam].sort_values("x").iterrows():
        def pr(a, b):
            if pd.isna(r[f"theory_Sfrac_{a}_{b}"]) or pd.isna(r[f"mean_gc_Sfrac_{a}_{b}"]):
                return "floor"
            return f"{r[f'theory_Sfrac_{a}_{b}']:.3f} / {r[f'mean_gc_Sfrac_{a}_{b}']:.3f}" + ("†" if r[f"n_valid_gc_Sfrac_{a}_{b}"] < nrep4 else "")
        A(f"| {fam} | {r.member} | {r.mean_exponent:.2f} | {r.mean_rel_alpha:.3f} | {pr(1, 2)} | {pr(5, 10)} | {pr(10, 20)} | {r.theory_total_1_2:.3f} / {r.mean_gc_total_1_2:.3f} |")
A("")
A(f"('floor': S + R below 0.01 bits, ratio undefined; a dagger marks ratios defined in only some of the {nrep4} realisations; measured ratios are biased upwards where S + R is within a few times the floor, e.g. family iv_b, beta = 1.0, pair (5,10).) In pure 1/f noise the synergy fraction is small and non-monotonic in the exponent. Adding a 10-Hz oscillation at a fixed exponent (fitted exponent {S4[S4.family == 'iv_a_osc_power'].mean_exponent.min():.2f}-{S4[S4.family == 'iv_a_osc_power'].mean_exponent.max():.2f}) "
  f"raises the synergy fraction at lag pairs commensurate with the period, from {fm('iv_a_osc_power', 'w=0.0', 'theory_Sfrac_5_10'):.3f} to {fm('iv_a_osc_power', 'w=0.6', 'theory_Sfrac_5_10'):.3f} at (5,10) and from {fm('iv_a_osc_power', 'w=0.0', 'theory_Sfrac_10_20'):.3f} to {fm('iv_a_osc_power', 'w=0.4', 'theory_Sfrac_10_20'):.3f} at (10,20) for power fraction 0.4 (at 0.6 S + R falls below the floor there). "
  f"Changing the exponent at a fixed oscillatory power fraction of 0.2 (relative alpha {S4[S4.family == 'iv_b_osc_exponent'].mean_rel_alpha.min():.2f}-{S4[S4.family == 'iv_b_osc_exponent'].mean_rel_alpha.max():.2f}) changes the synergy fraction just as much "
  f"((1,2): {fm('iv_b_osc_exponent', 'beta=0.5', 'theory_Sfrac_1_2'):.3f}, {fm('iv_b_osc_exponent', 'beta=1.5', 'theory_Sfrac_1_2'):.3f}, {fm('iv_b_osc_exponent', 'beta=2.5', 'theory_Sfrac_1_2'):.3f} for beta = 0.5, 1.5, 2.5). "
  "The Gaussian synergy fraction therefore responds to both oscillatory power and aperiodic slope and is specific to neither. "
  f"Simulation follows the closed form except for very steep spectra, where the 60-s series is too short (beta = 3: S/(S+R) at (1,2) measured {fm('iii_powerlaw', 'beta=3.0', 'mean_gc_Sfrac_1_2'):.3f}, theory {fm('iii_powerlaw', 'beta=3.0', 'theory_Sfrac_1_2'):.3f}; total {fm('iii_powerlaw', 'beta=3.0', 'mean_gc_total_1_2'):.2f} vs {fm('iii_powerlaw', 'beta=3.0', 'theory_total_1_2'):.2f} bits).\n")
A(IMG("fig_step4_spectral_families.png", "Spectral families") + "\n")
A("**(v) Matched-spectrum pairs: copula-normalised nonlinear process versus its gaussianized (phase-randomised) surrogate.** Paired over 20 realisations; Wilcoxon signed-rank test, Holm correction within each process over all measures with a defined value (" + f"{int(MT.groupby('process').measure.count().min())}-{int(MT.groupby('process').measure.count().max())} measures).\n")
def mt(p, m, col):
    return float(MT[(MT.process == p) & (MT.measure == m)][col].iloc[0])
A("| measure | AR(2) cubed | noisy sinusoid | logistic | logistic + noise | Henon | Henon + noise | XOR-gated variance |\n|---|---|---|---|---|---|---|---|")
for m, nm in (("rel_alpha", "relative alpha power"), ("exponent", "aperiodic exponent"), ("tau_e_ms", "tau_e (ms)"), ("pred_info_ar", "linear predictive information"), ("gc_total_1_2", "tPID total (1,2), Gaussian copula"), ("gc_S_1_2", "tPID S (1,2), Gaussian copula"),
              ("lzc", "LZc"), ("ksg_total_1_2", "tPID total (1,2), KSG"), ("ksg_S_1_2", "tPID S (1,2), KSG"), ("ksg_pred3", "predictive information, 3 lags, KSG")):
    A(f"| {nm} | " + " | ".join(f"{mt(p, m, 'mean_data'):.3f} / {mt(p, m, 'mean_surrogate'):.3f}" + ("*" if mt(p, m, 'p_holm_within_process') < 0.05 else "") for p in ("ar2_cubed", "sine", "logistic", "logistic_noise", "henon", "henon_noise", "xgv")) + " |")
A("")
A("(Entries: mean over data / mean over surrogates; * Holm-corrected p < 0.05, n = 20 pairs.)\n")
si = lambda p, m, col: float(SI[(SI.process == p) & (SI.method == m)][col].iloc[0])
bands = [m for m in MT.measure.unique() if m.startswith("rel_")] + ["exponent"]
A(f"Findings. (1) Band powers and the aperiodic exponent do not differ between data and surrogate in any of the 7 processes (smallest Holm-corrected p over {len(bands)} measures x 7 processes: {MT[MT.measure.isin(bands)].p_holm_within_process.min():.2f}). "
  "(2) Gaussian tPID: by construction nothing can differ. The phase-randomised surrogate has exactly the circular autocorrelation of the copula-normalised data, so the Gaussian total and synergy computed from the circular ACF without re-normalisation are identical "
  f"(max abs difference {SI[SI.method == 'c_raw_circular'].max_abs_d_total.max():.1e} bits over 9 processes x 20 realisations). The differences marked * in the Gaussian rows are produced by the estimator pipeline, not by the processes: "
  f"`tpid.tpid_gaussian` uses the non-circular ACF and re-normalises the ranks of the surrogate, which lowers the surrogate's total by {si('ar2_osc', 'a_copula_linear', 'rel_mean_d_total_pct'):.2f}% for the AR(2) oscillator, {si('ar2_cubed', 'a_copula_linear', 'rel_mean_d_total_pct'):.2f}% for its cubed version "
  f"and {si('sine', 'a_copula_linear', 'rel_mean_d_total_pct'):.1f}% for the sinusoid (whose phase-randomised line spectrum is not Gaussian), and by at most {max(abs(si(p, 'a_copula_linear', 'rel_mean_d_total_pct')) for p in ('logistic', 'henon', 'logistic_noise', 'henon_noise')):.2f}% for the maps. "
  f"(3) LZc differs for the maps (Henon {mt('henon', 'lzc', 'mean_data'):.3f} vs {mt('henon', 'lzc', 'mean_surrogate'):.3f}) and the sinusoid, but not for the XOR-gated variance process ({mt('xgv', 'lzc', 'mean_data'):.3f} vs {mt('xgv', 'lzc', 'mean_surrogate'):.3f}, Holm p = {mt('xgv', 'lzc', 'p_holm_within_process'):.2f}), whose sign sequence is i.i.d. "
  f"(4) KSG tPID differs for every process with nonlinear temporal dependence, including the XOR-gated variance process (total {mt('xgv', 'ksg_total_1_2', 'mean_data'):.3f} vs {mt('xgv', 'ksg_total_1_2', 'mean_surrogate'):.3f} bits, S {mt('xgv', 'ksg_S_1_2', 'mean_data'):.3f} vs {mt('xgv', 'ksg_S_1_2', 'mean_surrogate'):.3f}), "
  f"for which no standard metric and no Gaussian measure differs, and at lags (2,4) it does not differ for that process (total {mt('xgv', 'ksg_total_2_4', 'mean_data'):.3f} vs {mt('xgv', 'ksg_total_2_4', 'mean_surrogate'):.3f}): the dependence is localised to the generating lag pair. "
  f"It does not differ for the cubed AR(2) process (total {mt('ar2_cubed', 'ksg_total_1_2', 'mean_data'):.3f} vs {mt('ar2_cubed', 'ksg_total_1_2', 'mean_surrogate'):.3f}, Holm p = {mt('ar2_cubed', 'ksg_total_1_2', 'p_holm_within_process'):.2f}): a static monotone nonlinearity is invisible to copula-based estimates.\n")
A(IMG("fig_step4_matched_spectrum.png", "Matched-spectrum pairs") + "\n")
A("### Conclusions of step 4: what temporal PID adds and what it does not\n")
A("Redundant with standard metrics (Gaussian or Gaussian-copula estimator):\n\n"
  "1. Every Gaussian atom is a function of the ACF at three lags, hence of the power spectrum. On a spectrum-matched surrogate the Gaussian tPID is the same by construction; it cannot support any claim of structure beyond the spectrum.\n"
  "2. Total information at the shortest lag pair tracks linear predictive information / entropy rate (identical for AR(1)); it moves with LZc, tau_e and the aperiodic exponent in every family tested.\n"
  "3. Redundancy under MMI is the pairwise auto-mutual-information at the less informative lag, a one-lag quantity (-1/2 log2(1 - rho^2) for Gaussian data).\n"
  "4. The synergy fraction responds to oscillatory power and to the aperiodic exponent alike; it is not a selective marker of either.\n")
A("What temporal PID can support that the standard scalar metrics cannot:\n\n"
  "1. A lag-resolved statement of whether a second lag adds information beyond the first (conditional MI, S + U2), i.e. the order of the memory: zero for first-order Markov dynamics, non-zero for oscillatory or higher-order dynamics. Scalar metrics matched on lag-1 autocorrelation, tau_e, entropy rate or LZc do not fix it (family ii). For Gaussian data this is the partial-autocorrelation structure in bits: a re-parametrisation of the spectrum, not new information, but one that the usual scalar summaries do not expose.\n"
  "2. With a model-free estimator (KSG) and a spectrum-matched null, lag-specific nonlinear dependence that leaves the spectrum, the autocorrelation function and, in the XOR-gated variance example, LZc unchanged. This is the only setting in which 'beyond autocorrelation' is a valid claim, and it requires the difference statistic (KSG minus Gaussian-copula) or an equivalent control for surrogate mismatch.\n"
  "3. PID-free multi-lag summaries (predictive-information increments, co-information / O-information) that carry the same message without choosing a redundancy function.\n")

# ============================================================================================ issues
A("## 10. Issues found in the shared `tpid` package (not edited; worked around in the scripts)\n")
A(f"1. `gaussianized_surrogate` does not leave the Gaussian-copula tPID unchanged, contrary to its docstring. Phase randomisation preserves the circular ACF; `tpid_gaussian` uses the non-circular ACF and re-normalises ranks. The surrogate total at lags (1,2) is lower than the data value by {si('ar2_osc', 'a_copula_linear', 'mean_d_total'):.3f} bits (AR(2) oscillator), {si('ar1_0.9', 'a_copula_linear', 'mean_d_total'):.4f} bits (AR(1) 0.9) and {si('sine', 'a_copula_linear', 'mean_d_total'):.3f} bits (noisy sinusoid) at N = 15,000 ({L('step4_surrogate_identity_check.csv')}). "
  f"Consequence: a direct KSG data-versus-surrogate test rejects for linear Gaussian processes with high predictability ({nf('ar2_osc', 1, 2, 'total'):.1f} of realisations of the AR(2) oscillator at N = 5000). Workaround used here: compare KSG minus Gaussian-copula on the same series ({nf('ar2_osc', 1, 2, 'total_minus_gc'):.1f} of realisations). End-point matching of the segment did not remove the effect in a pilot (not saved).\n"
  f"2. `ksg_mi` has no Theiler window. In the within-series setting the bias is small at N >= 4000 (Section 4), but for independent smooth series it is large (S = {vv(0.99, 7680, 'ksg', 'S'):.3f} bits at phi = 0.99, N = 7680; {vv(0.999, 7680, 'ksg', 'S'):.3f} at phi = 0.999). KSG should not be used for a far-window floor without subsampling or a Theiler correction. KSG predictive information also decreases with the number of lags (Section 6).\n"
  f"3. `effective_n` (Bartlett) combined with `plugin_bias_iid` overpredicts the plug-in bias of binned autocorrelated data by a factor {vv(0.9, 7680, 'binned6', 'I1', 'predicted_bias_neff') / vv(0.9, 7680, 'binned6', 'I1'):.1f}-{vv(0.99, 7680, 'binned6', 'I1', 'predicted_bias_neff') / vv(0.99, 7680, 'binned6', 'I1'):.1f} (Section 4); combined with `gaussian_mi_bias` it is accurate for pairwise and joint MI when N_eff is at least a few tens; `gaussian_mi_bias` is undefined for N_eff <= 3 (digamma of a non-positive argument) and was not evaluated here for N_eff <= 4.\n"
  "4. `mmi_atoms` returns S_frac = S/(S+R) even when both atoms are at the estimator floor, where it is a ratio of two estimation errors. In step 4 the ratio is reported only where S + R > 0.01 bits; mask before averaging ratios.\n"
  f"5. `gaussian_triplet_mi` clips 1 - R^2 at 1e-12, capping MI at {P2.tpid_mi_cap_bits:.2f} bits (harmless for data).\n"
  f"6. The Gaussian-copula estimator is biased downwards for short, strongly autocorrelated series (total {bb('ar1_0.99', 1000, 'gaussian_copula', 'total'):+.2f} bits at N = 1000, {bb('ar1_0.99', 8000, 'gaussian_copula', 'total'):+.2f} at N = 8000 for phi = 0.99); relevant for epoch lengths in the sleep analysis.\n")

# ============================================================================================ figures
A("## 11. Figure list (PNG at 300 dpi and PDF in `results/paper_v2/toy/figures/`)\n")
_rat = lambda q: [vv(p, n, 'binned6', q) / vv(p, n, 'gaussian_copula', q) for p in (0.0, 0.5, 0.9, 0.99, 0.999) for n in (256, 7680)]
GC_RATIO = (min(_rat('S')), max(_rat('S')), min(_rat('R')), max(_rat('R')))
FIGS = [("fig_T5_ar1_scaling", "For AR(1) processes redundancy equals the far-lag and total information the near-lag mutual information -1/2 log2(1 - rho^2); simulated points lie on the identity line down to the estimator floor (T5)."),
        ("fig_T6_oscillator_lagpairs", "In oscillatory processes synergy is fixed by the autocorrelation function: it recurs with period T/2 in each lag, peaks where both sources are individually weakly informative but not collinear, and vanishes at collinear pairs (T6)."),
        ("fig_T6_supp_sinusoid_estimators", "For the phase-coherent noisy sinusoid the pairwise information at a quarter period is 0.42 bits, not zero; KSG tracks the exact values while Gaussian estimators miss the nonlinear part (T6, T7)."),
        ("fig_T4_acf_pacf_vs_tpid", "The Gaussian redundancy map is the far-lag ACF in bits and the synergy map is the partial-autocorrelation structure in bits, shown for AR(1), an AR(2) oscillator and 1/f noise (T4)."),
        ("fig_suite_truth_vs_estimators", "Each estimator recovers the known atoms only within its domain: plug-in for symbols, Gaussian copula for Gaussian processes, KSG for continuous processes; 4-bin plug-in is biased for all continuous processes (T7)."),
        ("fig_suite_synergy_maps", "Estimated synergy lag-pair maps reproduce the ground-truth maps for the hierarchical process (plug-in), the XOR-gated variance process and the sinusoid (KSG) and the AR(2) oscillator (Gaussian copula)."),
        ("fig_T7_estimator_benchmark", "Bias of synergy and total information versus sample size: binned estimators keep a discretisation bias at any N; Gaussian-copula and KSG converge but are biased downwards for short, strongly structured series (T7)."),
        ("fig_v1_bias_mechanism", f"With sources independent of the target, the v1 estimator (6 bins, plug-in) returns about 0.5 bits of 'synergy' at N = 256 and autocorrelation-dependent R and S at N = 7680; the Gaussian-copula floor is {GC_RATIO[0]:.0f} to {GC_RATIO[1]:.0f} times lower for S and {GC_RATIO[2]:.0f} to {GC_RATIO[3]:.0f} times lower for R."),
        ("fig_step4_ar1_and_matched_sets", "In AR(1) processes every standard metric moves while synergy stays zero; in AR(2) processes matched on one standard metric the synergy fraction still varies."),
        ("fig_step4_spectral_families", "The Gaussian synergy fraction responds both to oscillatory power at a fixed aperiodic exponent and to the exponent at fixed oscillatory power."),
        ("fig_step4_matched_spectrum", "Against spectrum-matched surrogates, spectral metrics do not differ, Gaussian tPID differs only through estimator mismatch, LZc differs for the maps but not for the XOR-gated variance process, and KSG tPID differs for every nonlinear process.")]
for nm, claim in FIGS:
    A(f"- {L(nm + '.png')} (+ `{nm}.pdf`): {claim}")
A("")

# ============================================================================================ methods
METHODS = (
 "Toy models. Temporal PID decomposes I(X[t-l1], X[t-l2]; X[t]) = R + U1 + U2 + S for lags l1 < l2 (samples), with the minimum-mutual-information redundancy R = min(I1, I2), S = I12 - max(I1, I2). "
 "Processes: i.i.d. Gaussian noise; binary noisy COPY x[t] = x[t-1] XOR b[t] and noisy XOR x[t] = x[t-1] XOR x[t-2] XOR b[t], b ~ Bernoulli(0.05); a hierarchical binary process (probability 0.6 copy of lag 1, 0.3 XOR of lags 5 and 6, 0.1 fair coin); "
 "Gaussian AR(1) with coefficient 0.5, 0.9, 0.99; a Gaussian AR(2) oscillator with period 20 samples and pole modulus 0.95 (coefficients 1.8070, -0.9025); a noisy sinusoid sin(2 pi t/20) + N(0, 0.2^2); the logistic map (r = 3.9) and the x-coordinate of the Henon map (a = 1.4, b = 0.3), "
 "noise-free and with additive Gaussian observation noise of 5% of the signal SD; and an XOR-gated variance process x[t] = g[t] e[t], e ~ N(0,1), g[t] = 0.5 if sign(x[t-1]) = sign(x[t-2]) and 2 otherwise, which has zero autocorrelation at all lags and synergy at lags (1,2). "
 "Ground truth: exact stationary block distributions for the binary chains; closed-form Gaussian atoms from the theoretical autocorrelation function for the Gaussian processes; Monte-Carlo integration (1e5-2e5 samples) of the exact mixture density over the 20 phases for the sinusoid; numerical integration for the XOR-gated variance process "
 "(I12 = 0.366 bits at lags (1,2), 0.140 bits at (1,3), zero elsewhere). The noise-free maps have no finite mutual information. "
 "Estimators: (i) Gaussian copula: rank-normalise the series, compute the biased sample autocorrelation, and evaluate the closed-form Gaussian atoms; (ii) Kraskov-Stoegbauer-Grassberger estimator (algorithm 1, k = 4, maximum norm) on rank-normalised lagged triplets; "
 "(iii) plug-in estimator on the symbols (binary processes) or on 4 equal-occupancy bins (continuous processes), without and with the Miller-Madow correction. Lag-pair maps used 20 realisations of 10,000 samples (all pairs of lags 1-8 for binary processes; lags 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20 for continuous ones). "
 "Estimator bias and SD were measured at lags (1,2) over 100 realisations for N = 250 to 16,000 on nine Gaussian processes (AR(1) with coefficient 0 to 0.99, two AR(2) processes), with 4 and 8 bins for the plug-in estimator; the asymptotic binned value was taken from one realisation of 4e6 samples. "
 "The v1 sleep configuration was emulated with three mutually independent AR(1) series as sources and target (6 bins, N = 256 and 7680, 200 realisations). "
 "Nonlinearity was tested by comparing, for each of 10 realisations (N = 5000), the difference between the KSG and the Gaussian-copula estimate on the data with the same difference on 39 surrogates obtained by phase-randomising the rank-normalised series (one-sided rank test, p = 0.025 per realisation); "
 "the difference is used because phase randomisation preserves the circular, not the linear, autocorrelation, which biases a direct comparison for highly predictable linear processes. "
 "PID-free measures for 2-6 lags were the predictive information and the O-information (closed form for Gaussian processes, exact for binary chains). "
 "Positioning against standard metrics used 20 realisations of 15,000 samples (60 s at a nominal 250 Hz) per family member: AR(1) with coefficient 0.1-0.99; AR(2) processes matched to AR(1) (0.9) on lag-1 autocorrelation, linear predictive information, 1/e autocorrelation time or Lempel-Ziv complexity "
 "(the last by bisection on simulated series); Gaussian noise with spectrum (f_k^2 + f^2)^(-beta/2), f_k = 0.002 cycles/sample, beta = 0-3; the same noise plus a 10-Hz AR(2) oscillation (pole modulus 0.97) with power fraction 0-0.6 at beta = 1.5, or beta = 0.5-2.5 at power fraction 0.2; "
 "and nonlinear processes paired with their phase-randomised rank-normalised surrogates; the synergy fraction S/(S+R) was computed only where S + R > 0.01 bits (paired Wilcoxon tests over realisations, Holm-corrected within process). Standard metrics: 1/e and integrated autocorrelation times, Lempel-Ziv complexity (LZ76, median binarisation), "
 "aperiodic exponent (specparam, fixed mode, 1-45 Hz, Welch spectrum with 4-s segments), relative band powers, and linear predictive information from an AR model with order chosen by BIC (maximum 40). "
 "Code: `tpid` package and `scripts/paper/toy_v2_*.py`; seeds are fixed in each script.")
A("## 12. Methods paragraph\n"); A(METHODS + "\n")
A("## 13. File index\n")
A("Scripts (`scripts/paper/`): toy_v2_common.py, toy_v2_step1_theory.py, toy_v2_step2_suite.py, toy_v2_step2_benchmark.py, toy_v2_step2_nonlinear_multilag.py, toy_v2_step2_figures.py, toy_v2_step3_data.py, toy_v2_step3_phyid_check.py, toy_v2_step3_figures.py, toy_v2_step4_families.py, toy_v2_step4_surrogate_check.py, toy_v2_step4_figures.py, toy_v2_make_summary.py.\n")
A("Result tables (`results/paper_v2/toy/`): " + ", ".join(sorted(f for f in os.listdir(OUT) if f.endswith(".csv"))) + ".\n")
txt = "\n".join(md)
open(os.path.join(OUT, "toy_v2_summary.md"), "w", encoding="utf-8").write(txt)
json.dump(dict(methods=METHODS, figures=FIGS), open(os.path.join(OUT, "toy_v2_summary_parts.json"), "w"), indent=1)
print("summary written", len(txt))
