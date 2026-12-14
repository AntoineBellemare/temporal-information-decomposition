# Temporal PID toy analysis v2: summary

Track: toy models (temporal PID only). Units: bits. Lags: samples, l1 < l2, source 1 = near lag. PID: minimum mutual information (MMI) unless stated. All numbers below are read from the CSV files named beside them (folder `results/paper_v2/toy/` in the repository); scripts are in `scripts/paper/toy_v2_*.py`.

## 0. Scope, deviations and issues to know first

1. All four plan steps were run in full. Sample sizes and repetition counts are stated with every table. No analysis was dropped.
2. `joblib` workers cannot start in this sandbox (named pipes are refused), so parallel work was sharded over plain subprocesses (`toy_v2_common.pmap`); results do not depend on this.
3. KSG is not defined for binary sequences; for COPY, XOR and the hierarchical process the model-free estimator is the plug-in estimator on the symbols.
4. Noise-free logistic and Henon maps have no finite ground truth (the mutual information of a deterministic continuous map diverges). They were run as specified, and versions with 5% observation noise were added so that a finite quantity exists.
5. The surrogate comparison prescribed in the brief (KSG on data versus KSG on `tpid.gaussianized_surrogate`) produces false positives for strongly predictable linear Gaussian processes; a difference statistic that removes them is reported next to the prescribed one (Section 5; Section 10, issue 1).
6. O-information for non-Gaussian continuous processes was computed with the Gaussian-copula model and with a median-binarised plug-in estimator only; KSG was used for predictive information only.

## 1. Propositions (T1, T2, T3)

Notation: T = X[t], S1 = X[t-l1], S2 = X[t-l2], I1 = I(T;S1), I2 = I(T;S2), I12 = I(T;S1,S2). Any PID satisfies the consistency equations I1 = R + U1, I2 = R + U2, I12 = R + U1 + U2 + S.

**Proposition 1 (first-order Markov processes have no temporal synergy).** Let X be a first-order Markov process (stationarity is not needed). For every pair of lags 0 < l1 < l2 and every PID with non-negative atoms, S = 0 and U2 = 0; hence I12 = I1, R = I2 and U1 = I1 - I2. All atoms are then fixed by the pairwise auto-mutual-information function l -> I(X[t];X[t-l]).

*Proof.* The Markov property gives the chain S2 -> S1 -> T, so I(T;S2|S1) = 0. The consistency equations give I(T;S2|S1) = I12 - I1 = U2 + S. Two non-negative numbers that sum to zero are both zero. The remaining atoms follow from I2 = R + U2 = R and I1 = R + U1. QED. This is the temporal instance of the result that Markov chains carry no synergistic information (Rosas, Ntranos, Ellison, Pollin & Verhelst, Entropy 18(2):38, 2016, Section on Markov chains). Corollary: a deterministic first-order map such as the logistic map x[t] = f(x[t-1]) has zero temporal synergy for every lag pair at the level of the undiscretised state.

*Numerical confirmation* (`step1_prop1_markov.csv`; 28 lag pairs from lags 1-8 per process). Exact pmf: noisy COPY max S = 4.4e-16, max U2 = 0.0e+00 (MMI and Williams-Beer I_min give the same zeros); a random non-reversible 4-state chain: max S = 4.4e-16, max |I(T;S2|S1)| = 1.3e-15. Gaussian closed form, AR(1) with phi = 0.5, 0.9, 0.99: max S <= 7.4e-14. Simulation, N = 1,000,000: COPY plug-in max S = 4.8e-06; AR(1) phi = 0.9 Gaussian-copula max S = 2.6e-06. Order-2 counter-examples, where the proposition must fail: noisy XOR max S = 0.7136, AR(2) oscillator max S = 1.2153 bits.

**Proposition 2 (Gaussian closed form).** Let (S1,S2,T) be jointly Gaussian with unit variances and correlations r1 = corr(S1,T), r2 = corr(S2,T), r12 = corr(S1,S2). For a stationary Gaussian process r1 = rho(l1), r2 = rho(l2), r12 = rho(l2-l1). Then

- I1 = -1/2 log2(1 - r1^2), I2 = -1/2 log2(1 - r2^2), I12 = -1/2 log2(1 - Q), with Q = (r1^2 + r2^2 - 2 r1 r2 r12)/(1 - r12^2);
- under MMI, if I1 >= I2: R = I2, U1 = I1 - I2, U2 = 0 and S = I12 - I1 = I(T;S2|S1) = -1/2 log2(1 - p^2), where p = (r2 - r1 r12)/sqrt((1 - r1^2)(1 - r12^2)) is the partial correlation of T and S2 given S1;
- if I2 > I1 the roles swap: R = I1, U2 = I2 - I1, U1 = 0, S = I(T;S1|S2) = -1/2 log2(1 - q^2), q = (r1 - r2 r12)/sqrt((1 - r2^2)(1 - r12^2)).

So every Gaussian atom is a closed-form function of the autocorrelation function (equivalently of the power spectrum) at the three lags l1, l2, l2-l1, and Gaussian synergy is a generalised partial autocorrelation expressed in bits. For (l1,l2) = (1,2) with |rho(1)| >= |rho(2)| it is exactly -1/2 log2(1 - pacf(2)^2). For a scalar Gaussian target the MMI PID coincides with the PIDs of Harder et al., Griffith & Koch and Bertschinger et al. (Barrett, Phys. Rev. E 91:052802, 2015), so the choice among these PIDs is immaterial here.

*Proof.* The MI formulas are the standard Gaussian ones (Q is the squared multiple correlation of T on (S1,S2)). The identity 1 - Q = (1 - r1^2)(1 - p^2) follows by expanding (1 - r1^2)(1 - r12^2) - (r2 - r1 r12)^2 = 1 - r1^2 - r2^2 - r12^2 + 2 r1 r2 r12 = (1 - r12^2)(1 - Q). Taking -1/2 log2 gives I12 = I1 - 1/2 log2(1 - p^2), i.e. I12 - I1 = I(T;S2|S1). MMI sets R = min(I1,I2) and S = I12 - max(I1,I2); the swapped case is identical with indices exchanged. QED.

*Numerical confirmation* (`step1_prop2_gaussian.csv`, `step1_prop2_ar2_pacf.csv`). Over 20000 random 3x3 correlation matrices the MMI synergy from `tpid` and the partial-correlation formula differ by at most 4.3e-08 bits (10131 near-dominant, 9868 far-dominant cases), and I12 agrees with an independent log-determinant computation to 1.2e-07 bits. 1 near-singular matrix (I12 = 21.34 bits) was excluded because `tpid` clips 1 - Q at 1e-12, which caps any MI at 19.93 bits. AR(2) processes: S(1,2) equals -1/2 log2(1 - a2^2) in all 4 near-dominant cases and the swapped formula in the 2 far-dominant cases (max abs difference 5.6e-14 bits).

**Proposition 3 (what needs no PID; T1).** (i) Co-information: for every PID, I1 + I2 - I12 = R - S. The left side is the co-information (interaction information) of the triplet and equals its O-information; it is positive when redundancy dominates and negative when synergy dominates. (ii) Conditional mutual information: I(T;S2|S1) = U2 + S and I(T;S1|S2) = U1 + S for every PID; both are Shannon observables. (iii) For k lags L = {l1,...,lk}: the predictive information I(X[t]; X[t-l1],...,X[t-lk]), its increments I(X[t]; X[t-lk] | X[t-l1],...,X[t-l(k-1)]) (zero beyond the Markov order), and the O-information Omega = TC - DTC of the k+1 variables are defined without a PID and for any number of lags.

*Proof.* (i) Substitute the consistency equations: I1 + I2 - I12 = (R + U1) + (R + U2) - (R + U1 + U2 + S) = R - S. For three variables TC - DTC = I(S1;S2) - I(S1;S2|T), which is the co-information. (ii) Chain rule plus the consistency equations. QED.

*Numerical confirmation* (`step1_coinfo_oinfo.csv`): max |coinfo - (R - S)| = 1.1e-16 bits and max |coinfo - Omega| = 9.8e-14 bits over 28 lag pairs for each of 5 processes (Gaussian closed form and exact pmf; the identity also holds with I_min redundancy, max error 4.9e-32).

**Stationarity and the lag-pair map (T3, one sentence for the paper).** Under stationarity the distribution of (X[t-l2], X[t-l1], X[t]) does not depend on t, its three pairwise marginals are the lag-l1, lag-l2 and lag-(l2-l1) bivariate laws of the same process, and in the Gaussian case the whole triplet depends only on rho(l1), rho(l2), rho(l2-l1); the map is therefore defined on the triangle l1 < l2 and, for time-reversible (e.g. Gaussian) processes, the co-information map is symmetric under l1 -> l2 - l1 while the synergy map is not.

*Numerical confirmation* (`step1_stationarity.csv`): triplet correlations computed directly equal the sample ACF at (l1, l2, l2-l1) to 2.2e-05 (AR(2) oscillator, N = 200,000, 28 pairs); Gaussian co-information is symmetric under l1 -> l2-l1 to 3.4e-15 bits, whereas S differs by up to 0.5325 bits for the sinusoid ACF.

## 2. Audit of the v1 toy numbers against theory

Source: `step1_v1_audit.csv`, `step1_v1_hier_compare.csv`, `step1_v1_ar2_compare.csv`, `step1_v1_hier_seed_check.csv`. Every v1 PID number was reproduced exactly from the v1 generators with their legacy seed (columns `reproduced_*`), then compared with exact or closed-form values.

| # | v1 item | v1 value | theory / exact | verdict | reason |
|---|---|---|---|---|---|
| 1 | COPY, 5% flips, lags (1,2), N=10000 | R=0.5288; U1=0.1695; U2=0.0000; S=0.0001 | R=0.5471; U1=0.1665; U2=0.0000; S=0.0000 | agrees with theory within sampling error | v1 R is -1.34 SD from the mean of 500 simulated realisations; exact I1 = 1-H(0.05), I2 = 1-H(0.095) |
| 2 | 'copy_noisy' (v1 generate_copy_process), lags (1,2), N=10000 | R=0.7007; U1=0.1189; U2=0.0000; S=0.0002 | R=0.7189; U1=0.1124; U2=0.0000; S=-0.0000 | agrees with theory; label is inaccurate | the generator re-draws the bit with probability 0.05, which is a flip probability of 0.025, not '95% copy / 5% flip'; exact values use p=0.025 |
| 3 | XOR 'with 5% noise', lags (1,2), N=10000 | R=0.2516; U1=0.0000; U2=0.0001; S=0.6666 | R=0.0000; U1=0.0000; U2=0.0000; S=0.7136 | CONFLICT: v1 numbers are those of the noise-free process | v1 generate_xor_process has no noise term; the deterministic recurrence falls on the period-3 orbit (0,1,1) (first 9 symbols with seed 42: 011011011), which visits 3 of 4 source states; its exact atoms are R = log2(3) - 4/3 = 0.2516, S = 2/3 = 0.6667. With any flip probability p > 0 the chain is ergodic with a uniform stationary distribution, so I1 = I2 = 0, R = 0 and S = 1 - H(p) = 0.7136 for p = 0.05. The v1 text 'adding 5% noise partially corrects this, leaving spurious redundancy (0.25 bits)' is therefore wrong. |
| 4 | XOR claim: 'knowing either past point alone provides no information' / 'creates no pairwise correlations' | - | R=0.0000; U1=0.0000; U2=0.5471; S=0.0000 | CONFLICT for lag 3 and its multiples | x_t = x_(t-3) XOR b_t XOR b_(t-1): the noisy XOR process has pairwise correlation (1-2p)^2 = 0.81 and I(x_t; x_(t-3)) = 1 - H(2p(1-p)) = 0.5471 bits at lag 3 (exact atoms shown are for lags (1,3)); the claim holds only for lags 1 and 2 |
| 5 | Hierarchical process, 21 lag pairs, N=20000 | R=0.0929; S=0.0370 | R=0.0978; S=0.0395 | numbers agree with theory; interpretation of the redundancy map needs qualification | exact peaks: R = 0.0978 at (1,2), S = 0.0395 at (5,6); max |v1 - exact| = 0.0071 (R), 0.0044 (S); max |z| = 2.99 (R), 2.57 (S) against the SD of 200 simulated realisations. Under MMI, R(l1,l2) = min(I1,I2) = I(x_t; x_(t-l2)) for every pair here, so the 'redundancy map' is the pairwise auto-mutual-information at the far lag and carries no pair-specific information; exact S is non-zero at pairs other than (5,6) (e.g. S(5,7) = 0.0308, S(4,6) = 0.0197). |
| 6 | Hierarchical process: v1 redundancy at far lags (single realisation, seed 42) | R=0.0132 | R=0.0199 | does not reproduce across seeds (single-seed outlier, not a bias) | I(x_t; x_(t-6)) = R(.,6): v1 0.0132 vs exact 0.0199; over 300 seeds of the v1 generator the mean is 0.0200 (SD 0.0022) and seed 42 ranks 1 of 300 from the bottom (lag 5: rank 1; lag 7: rank 2). v1 reported single realisations without error bars. |
| 7 | AR(2) coefficient sweep (4 quantile bins, lags (1,2), N=10000) | - | - | qualitative claim holds; magnitudes are estimator-specific and understate the information | which unique atom is non-zero follows sign(|rho1|-|rho2|) = sign(a1-a2) for a1,a2>0, a1+a2<1 (rho2-rho1 = (a2-a1)(1-a1-a2)/(1-a2)); under MMI one of U1,U2 is always exactly 0, so 'balanced unique contributions' at a1=a2 means both are 0. 4-bin totals are 71-74% of the Gaussian closed-form totals (asymptotic 4-bin value from N=4e6); v1 S ranges 0.014-0.098 vs closed-form 0.007-0.126 bits; closed form: S(1,2) = -1/2 log2(1-a2^2) when |rho1| >= |rho2|. |
| 8 | Headline 'temporal synergy is independent of (linear) autocorrelation' (v1 abstract, Sec. 3.5, conclusion) | - | - | CONFLICT with theory as worded | For a Gaussian process (and for any Gaussian-copula estimate, which is what v1 used for the sinusoid) every atom is a closed-form function of the autocorrelation function at lags l1, l2 and l2-l1 (Proposition 2). Synergy can be large where the autocorrelation at ONE lag is zero, but it is zero when the target is uncorrelated with both sources, and it is fully determined by the ACF. The v1 value sts = 1.95 bits equals 2 x I(x_t; x_(t+T/2)) under MMI double counting (see step3_phiid_note.md). |
| 9 | Logistic map: 'discrete estimation reveals richer dynamics' / recommendation 'use discrete estimation for nonlinear claims' | - | - | CONFLICT with Proposition 1 for the undiscretised process | The logistic map is a deterministic first-order Markov process: x_t is a function of x_(t-1), so I(x_t; x_(t-l2) | x_(t-l1)) = 0 and S = U2 = 0 for every lag pair. Synergy measured after coarse binning belongs to the binned (non-Markov) symbol sequence; see step2 binned-resolution table. |

### Assessment of the v1 headline and proposed wording

v1 claimed that "temporal synergy exists independently of linear autocorrelation". For the Gaussian model of the noisy sinusoid (780 lag pairs from lags 1-40; `step1_headline_synergy_vs_acf.csv`) synergy is indeed uncorrelated, to zero order, with the autocorrelation at any single lag: Pearson r between S and rho(l1), rho(l2), rho(l2-l1) is +0.035, -0.034, +0.035 (with |rho|: -0.151, -0.214, -0.419), and at the 80 pairs where rho(l1) = 0 exactly, S reaches 0.557 bits. Yet S is a deterministic function of (rho(l1), rho(l2), rho(l2-l1)) (Proposition 2), and where the target is uncorrelated with both sources the total information is 0.000 bits. For the AR(2) oscillator the single-lag correlations of S with rho are +0.303, +0.031, +0.259.

**Wording proposed for the paper:** "Temporal synergy is not a function of the autocorrelation at any single lag: it can be large at a lag pair where one source is linearly uncorrelated with the present. For Gaussian processes, however, it is fully determined by the autocorrelation function at the three lags l1, l2 and l2 - l1, where it equals a partial autocorrelation expressed in bits; it vanishes for every first-order Markov process. Structure beyond the autocorrelation function can be claimed only with a model-free estimator tested against spectrum-matched surrogates."

## 3. Toy suite with three estimators (step 2)

Source: `step2_suite_maps.csv` (14 processes; 20 realisations of N = 10000 samples each; binary processes: all 28 pairs of lags 1-8; continuous processes: all 55 pairs of lags 1,2,3,4,5,6,8,10,12,15,20; columns `mean_*`, `sd_*` across realisations; rows with estimator = truth hold the ground truth). The XOR-gated variance process is the designed zero-autocorrelation process: x[t] = g[t] e[t], e ~ N(0,1) i.i.d., g[t] = 0.5 if sign(x[t-1]) = sign(x[t-2]) else 2. Its autocorrelation is zero at every lag, x[t] is independent of each single past value, and its exact atoms are S(1,2) = I12(1,2), S(1,3) = I12(1,3), all other atoms zero (numerical integration).

**Synergy S** (mean ± SD over 20 realisations, bits)

| process | pair | truth | Gaussian copula | KSG (k=4) | binned 4 / plug-in | + Miller-Madow |
|---|---|---|---|---|---|---|
| iid | (1,2) | 0.000 | 0.000 ± 0.000 | -0.005 ± 0.012 | 0.003 ± 0.001 | 0.000 ± 0.001 |
| copy | (1,2) | 0.000 | 0.000 ± 0.000 | n/a | 0.000 ± 0.000 | -0.000 ± 0.000 |
| xor | (1,2) | 0.714 | 0.000 ± 0.000 | n/a | 0.713 ± 0.007 | 0.713 ± 0.007 |
| xor | (1,3) | 0.000 | 0.000 ± 0.000 | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 |
| hier | (1,2) | 0.000 | 0.000 ± 0.000 | n/a | 0.001 ± 0.000 | 0.000 ± 0.000 |
| hier | (5,6) | 0.040 | 0.004 ± 0.001 | n/a | 0.038 ± 0.004 | 0.037 ± 0.004 |
| ar1_0.5 | (1,2) | 0.000 | 0.000 ± 0.000 | 0.003 ± 0.013 | 0.004 ± 0.001 | 0.001 ± 0.001 |
| ar1_0.9 | (1,2) | 0.000 | 0.000 ± 0.000 | -0.001 ± 0.014 | 0.018 ± 0.002 | 0.016 ± 0.002 |
| ar1_0.99 | (1,2) | 0.000 | 0.000 ± 0.000 | 0.002 ± 0.010 | 0.044 ± 0.005 | 0.044 ± 0.005 |
| ar2_osc | (1,2) | 1.215 | 1.177 ± 0.035 | 1.186 ± 0.030 | 0.056 ± 0.002 | 0.055 ± 0.002 |
| ar2_osc | (5,10) | 0.045 | 0.044 ± 0.006 | 0.053 ± 0.017 | 0.030 ± 0.004 | 0.028 ± 0.004 |
| sine | (1,2) | 0.113 | 0.005 ± 0.001 | 0.129 ± 0.013 | 0.036 ± 0.003 | 0.034 ± 0.003 |
| sine | (3,6) | 0.783 | 0.337 ± 0.005 | 0.791 ± 0.013 | 0.581 ± 0.007 | 0.580 ± 0.007 |
| sine | (5,10) | 0.109 | 0.000 ± 0.000 | 0.119 ± 0.016 | 0.086 ± 0.002 | 0.085 ± 0.002 |
| xgv | (1,2) | 0.366 | 0.000 ± 0.000 | 0.333 ± 0.015 | 0.210 ± 0.009 | 0.207 ± 0.009 |
| xgv | (1,3) | 0.140 | 0.000 ± 0.000 | 0.128 ± 0.011 | 0.059 ± 0.006 | 0.056 ± 0.006 |
| xgv | (2,3) | 0.000 | 0.000 ± 0.000 | -0.006 ± 0.011 | 0.003 ± 0.001 | -0.000 ± 0.001 |
| logistic | (1,2) | n/a | 0.236 ± 0.004 | -0.737 ± 0.011 | 0.092 ± 0.007 | 0.091 ± 0.007 |
| henon | (1,2) | n/a | 0.003 ± 0.001 | 1.433 ± 0.018 | 0.394 ± 0.009 | 0.394 ± 0.009 |
| logistic_noise | (1,2) | n/a | 0.188 ± 0.005 | 0.204 ± 0.013 | 0.107 ± 0.004 | 0.106 ± 0.004 |
| henon_noise | (1,2) | n/a | 0.004 ± 0.001 | 0.943 ± 0.016 | 0.376 ± 0.009 | 0.376 ± 0.009 |

**Redundancy R** (mean ± SD over 20 realisations, bits)

| process | pair | truth | Gaussian copula | KSG (k=4) | binned 4 / plug-in | + Miller-Madow |
|---|---|---|---|---|---|---|
| iid | (1,2) | -0.000 | 0.000 ± 0.000 | -0.004 ± 0.008 | 0.001 ± 0.000 | -0.000 ± 0.000 |
| copy | (1,2) | 0.547 | 0.763 ± 0.036 | n/a | 0.543 ± 0.018 | 0.543 ± 0.018 |
| xor | (1,2) | 0.000 | 0.000 ± 0.000 | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 |
| xor | (1,3) | 0.000 | 0.001 ± 0.000 | n/a | 0.001 ± 0.000 | 0.000 ± 0.000 |
| hier | (1,2) | 0.098 | 0.122 ± 0.011 | n/a | 0.100 ± 0.008 | 0.100 ± 0.008 |
| hier | (5,6) | 0.020 | 0.022 ± 0.005 | n/a | 0.020 ± 0.004 | 0.020 ± 0.004 |
| ar1_0.5 | (1,2) | 0.047 | 0.047 ± 0.005 | 0.048 ± 0.012 | 0.035 ± 0.004 | 0.034 ± 0.004 |
| ar1_0.9 | (1,2) | 0.770 | 0.764 ± 0.021 | 0.767 ± 0.020 | 0.524 ± 0.015 | 0.523 ± 0.015 |
| ar1_0.99 | (1,2) | 2.333 | 2.245 ± 0.078 | 2.289 ± 0.077 | 1.249 ± 0.033 | 1.249 ± 0.033 |
| ar2_osc | (1,2) | 0.783 | 0.780 ± 0.007 | 0.785 ± 0.008 | 0.536 ± 0.006 | 0.535 ± 0.006 |
| ar2_osc | (5,10) | 0.011 | 0.011 ± 0.002 | 0.009 ± 0.010 | 0.009 ± 0.001 | 0.008 ± 0.001 |
| sine | (1,2) | 0.646 | 0.425 ± 0.003 | 0.657 ± 0.012 | 0.510 ± 0.006 | 0.510 ± 0.006 |
| sine | (3,6) | 0.443 | 0.045 ± 0.001 | 0.445 ± 0.012 | 0.257 ± 0.006 | 0.256 ± 0.006 |
| sine | (5,10) | 0.422 | 0.000 ± 0.000 | 0.427 ± 0.008 | 0.235 ± 0.006 | 0.234 ± 0.006 |
| xgv | (1,2) | 0.000 | 0.000 ± 0.000 | -0.005 ± 0.010 | 0.001 ± 0.000 | -0.000 ± 0.000 |
| xgv | (1,3) | 0.000 | 0.000 ± 0.000 | -0.007 ± 0.009 | 0.000 ± 0.000 | -0.000 ± 0.000 |
| xgv | (2,3) | 0.000 | 0.000 ± 0.000 | -0.003 ± 0.008 | 0.001 ± 0.000 | -0.000 ± 0.000 |
| logistic | (1,2) | n/a | 0.018 ± 0.001 | 8.019 ± 0.020 | 0.668 ± 0.010 | 0.667 ± 0.010 |
| henon | (1,2) | n/a | 0.042 ± 0.001 | 5.026 ± 0.043 | 0.458 ± 0.002 | 0.457 ± 0.002 |
| logistic_noise | (1,2) | n/a | 0.015 ± 0.002 | 2.242 ± 0.017 | 0.629 ± 0.007 | 0.629 ± 0.007 |
| henon_noise | (1,2) | n/a | 0.043 ± 0.001 | 1.826 ± 0.017 | 0.435 ± 0.004 | 0.435 ± 0.004 |

**Total information I12** (mean ± SD over 20 realisations, bits)

| process | pair | truth | Gaussian copula | KSG (k=4) | binned 4 / plug-in | + Miller-Madow |
|---|---|---|---|---|---|---|
| iid | (1,2) | -0.000 | 0.000 ± 0.000 | -0.002 ± 0.009 | 0.003 ± 0.001 | 0.000 ± 0.001 |
| copy | (1,2) | 0.714 | 1.190 ± 0.041 | n/a | 0.710 ± 0.014 | 0.709 ± 0.014 |
| xor | (1,2) | 0.714 | 0.001 ± 0.001 | n/a | 0.714 ± 0.007 | 0.714 ± 0.007 |
| xor | (1,3) | 0.547 | 0.773 ± 0.020 | n/a | 0.549 ± 0.010 | 0.548 ± 0.010 |
| hier | (1,2) | 0.244 | 0.348 ± 0.017 | n/a | 0.245 ± 0.010 | 0.244 ± 0.010 |
| hier | (5,6) | 0.062 | 0.030 ± 0.006 | n/a | 0.061 ± 0.006 | 0.061 ± 0.006 |
| ar1_0.5 | (1,2) | 0.208 | 0.207 ± 0.010 | 0.208 ± 0.012 | 0.155 ± 0.009 | 0.152 ± 0.009 |
| ar1_0.9 | (1,2) | 1.198 | 1.194 ± 0.024 | 1.208 ± 0.029 | 0.795 ± 0.016 | 0.792 ± 0.016 |
| ar1_0.99 | (1,2) | 2.826 | 2.733 ± 0.078 | 2.786 ± 0.079 | 1.449 ± 0.029 | 1.448 ± 0.029 |
| ar2_osc | (1,2) | 2.892 | 2.847 ± 0.036 | 2.871 ± 0.031 | 1.067 ± 0.008 | 1.066 ± 0.008 |
| ar2_osc | (5,10) | 0.365 | 0.357 ± 0.026 | 0.375 ± 0.023 | 0.260 ± 0.018 | 0.257 ± 0.018 |
| sine | (1,2) | 1.090 | 0.736 ± 0.006 | 1.115 ± 0.012 | 0.820 ± 0.010 | 0.819 ± 0.010 |
| sine | (3,6) | 1.288 | 0.523 ± 0.006 | 1.305 ± 0.013 | 0.924 ± 0.011 | 0.922 ± 0.011 |
| sine | (5,10) | 1.391 | 0.895 ± 0.009 | 1.406 ± 0.013 | 1.047 ± 0.011 | 1.045 ± 0.011 |
| xgv | (1,2) | 0.366 | 0.000 ± 0.000 | 0.337 ± 0.014 | 0.211 ± 0.009 | 0.207 ± 0.009 |
| xgv | (1,3) | 0.140 | 0.000 ± 0.000 | 0.132 ± 0.007 | 0.060 ± 0.006 | 0.057 ± 0.006 |
| xgv | (2,3) | 0.000 | 0.000 ± 0.000 | -0.001 ± 0.008 | 0.003 ± 0.001 | 0.000 ± 0.001 |
| logistic | (1,2) | n/a | 0.437 ± 0.004 | 8.805 ± 0.016 | 1.211 ± 0.008 | 1.211 ± 0.008 |
| henon | (1,2) | n/a | 0.150 ± 0.004 | 7.293 ± 0.024 | 1.119 ± 0.006 | 1.119 ± 0.006 |
| logistic_noise | (1,2) | n/a | 0.374 ± 0.005 | 2.935 ± 0.020 | 1.137 ± 0.010 | 1.136 ± 0.010 |
| henon_noise | (1,2) | n/a | 0.144 ± 0.005 | 3.213 ± 0.015 | 1.097 ± 0.004 | 1.096 ± 0.004 |

Reading of the table. (i) Each estimator recovers the ground truth only inside its domain. The plug-in estimator is exact for symbol sequences (XOR S = 0.713 vs 0.714). The Gaussian-copula estimator is accurate for Gaussian processes (AR(2) oscillator S = 1.177 vs 1.215), returns 0.001 bits of total information for XOR and 0.000 for the XOR-gated variance process, overestimates the binary COPY chain (total 1.190 vs 0.714) and underestimates the phase-coherent sinusoid (S(3,6) = 0.337 vs 0.783). KSG is within 0.032 bits of the true S for every continuous process with a finite truth listed above. (ii) Binning to 4 levels loses most of the information of smooth processes (AR(2) oscillator total 1.067 vs 2.892, S 0.056 vs 1.215) and creates synergy in first-order Markov processes (AR(1) phi = 0.99: S = 0.044 vs 0). (iii) For the noise-free logistic map the Gaussian-copula estimator reports S(1,2) = 0.236 bits although the true synergy is zero by Proposition 1, and KSG returns a negative value (-0.737) because both I12 and I1 diverge. For the Henon map, which is genuinely second order, the Gaussian-copula S is 0.003 while KSG gives 1.433 (divergent with N) and 0.943 with 5% observation noise.

(figure file: `figures/fig_suite_truth_vs_estimators.png`)

(figure file: `figures/fig_suite_synergy_maps.png`)

## 4. Estimator benchmark (T7)

Source: `step2_benchmark_long.csv` (9 Gaussian processes: AR(1) with phi = 0, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, AR(2) with coefficients (0.5, 0.3), AR(2) oscillator; lags (1,2); N = 250, 500, 1000, 2000, 4000, 8000, 16000; 100 realisations per cell; truth = Gaussian closed form), `step2_benchmark_asymptote.csv` (binned estimators at N = 4,000,000).

Bias of synergy S (bits; SD across 100 realisations in parentheses):

| process (true S) | N | Gaussian copula | KSG | binned 4 | binned 4 + MM | binned 8 + MM |
|---|---|---|---|---|---|---|
| ar1_0.0 (0.000) | 250 | +0.001 (0.001) | -0.034 (0.056) | +0.108 (0.027) | +0.005 (0.028) | +0.894 (0.060) |
| ar1_0.0 (0.000) | 1000 | +0.000 (0.000) | -0.018 (0.035) | +0.024 (0.006) | -0.002 (0.006) | +0.093 (0.024) |
| ar1_0.0 (0.000) | 4000 | +0.000 (0.000) | -0.008 (0.019) | +0.006 (0.001) | -0.001 (0.001) | +0.002 (0.006) |
| ar1_0.0 (0.000) | 16000 | +0.000 (0.000) | -0.005 (0.010) | +0.002 (0.000) | -0.000 (0.000) | -0.000 (0.001) |
| ar1_0.9 (0.000) | 250 | +0.004 (0.005) | -0.046 (0.065) | +0.080 (0.027) | +0.043 (0.026) | +0.304 (0.079) |
| ar1_0.9 (0.000) | 1000 | +0.001 (0.001) | -0.005 (0.038) | +0.036 (0.008) | +0.022 (0.008) | +0.071 (0.018) |
| ar1_0.9 (0.000) | 4000 | +0.000 (0.000) | +0.005 (0.020) | +0.022 (0.004) | +0.017 (0.004) | +0.021 (0.005) |
| ar1_0.9 (0.000) | 16000 | +0.000 (0.000) | +0.004 (0.010) | +0.018 (0.002) | +0.016 (0.002) | +0.010 (0.002) |
| ar1_0.99 (0.000) | 250 | +0.006 (0.010) | -0.088 (0.057) | +0.070 (0.026) | +0.051 (0.025) | +0.125 (0.055) |
| ar1_0.99 (0.000) | 1000 | +0.003 (0.004) | -0.045 (0.031) | +0.050 (0.014) | +0.045 (0.014) | +0.049 (0.014) |
| ar1_0.99 (0.000) | 4000 | +0.000 (0.001) | -0.006 (0.017) | +0.045 (0.006) | +0.044 (0.006) | +0.043 (0.007) |
| ar1_0.99 (0.000) | 16000 | +0.000 (0.000) | +0.006 (0.009) | +0.045 (0.003) | +0.045 (0.003) | +0.044 (0.004) |
| ar2_mild (0.068) | 250 | -0.006 (0.027) | -0.045 (0.066) | +0.091 (0.036) | +0.023 (0.037) | +0.592 (0.101) |
| ar2_mild (0.068) | 1000 | -0.003 (0.014) | +0.000 (0.036) | +0.022 (0.015) | -0.001 (0.016) | +0.110 (0.025) |
| ar2_mild (0.068) | 4000 | -0.000 (0.007) | +0.001 (0.021) | +0.004 (0.008) | -0.003 (0.008) | +0.017 (0.010) |
| ar2_mild (0.068) | 16000 | +0.001 (0.004) | +0.005 (0.011) | -0.001 (0.004) | -0.003 (0.004) | +0.003 (0.004) |
| ar2_osc (1.215) | 250 | -0.612 (0.165) | -0.795 (0.099) | -1.131 (0.021) | -1.148 (0.024) | -0.839 (0.058) |
| ar2_osc (1.215) | 1000 | -0.252 (0.107) | -0.336 (0.065) | -1.150 (0.011) | -1.156 (0.011) | -0.899 (0.028) |
| ar2_osc (1.215) | 4000 | -0.073 (0.053) | -0.088 (0.044) | -1.159 (0.005) | -1.161 (0.005) | -0.915 (0.014) |
| ar2_osc (1.215) | 16000 | -0.016 (0.025) | +0.005 (0.023) | -1.159 (0.003) | -1.160 (0.003) | -0.915 (0.006) |

Findings. (i) The binned estimator has a discretisation bias that no sample size and no Miller-Madow correction removes: at N = 4,000,000 with 4 bins the AR(2) oscillator gives S = 0.055 (truth 1.215) and total 1.067 (truth 2.892); AR(1) processes acquire spurious synergy that grows with autocorrelation (phi = 0.9: 0.017; phi = 0.99: 0.045 bits; truth 0). (ii) The Gaussian-copula estimator is consistent but biased downwards in short, strongly autocorrelated series: total information bias -1.156 bits at N = 250 and -0.173 at N = 4000 for phi = 0.99; S bias for the AR(2) oscillator -0.612 (N = 250), -0.252 (N = 1000), -0.038 (N = 8000). (iii) KSG has a similar small-N profile (AR(2) oscillator S bias -0.795 at N = 250, -0.031 at N = 8000) and a small negative bias for independent data (-0.034 at N = 250, -0.005 at N = 16000). (iv) Where S is truly zero the Gaussian-copula estimate of S stays below 0.0062 bits in every cell.

(figure file: `figures/fig_T7_estimator_benchmark.png`)

### The v1 sleep configuration in controlled form

Source: `step2_v1config_null.csv` (three mutually independent AR(1) series used as source 1, source 2 and target, sample-aligned; 6 quantile bins; 200 realisations per cell; the true value of every atom is 0).

| N | AR(1) coefficient | plug-in R | plug-in S | S/R | first-order i.i.d. formula R / S | same with Bartlett N_eff R / S | Gaussian copula R / S | KSG R / S |
|---|---|---|---|---|---|---|---|---|
| 256 | 0 | 0.0641 | 0.5172 | 8.1 | 0.0704 / 0.4227 | 0.070 / 0.423 | 0.0013 / 0.0012 | -0.0246 / -0.0343 |
| 256 | 0.5 | 0.0639 | 0.5112 | 8.0 | 0.0704 / 0.4227 | 0.117 / 0.703 | 0.0016 / 0.0016 | -0.0272 / -0.0232 |
| 256 | 0.9 | 0.1128 | 0.5702 | 5.1 | 0.0704 / 0.4227 | 0.659 / 3.952 | 0.0103 / 0.0099 | 0.0762 / 0.1068 |
| 256 | 0.99 | 0.3382 | 0.6347 | 1.9 | 0.0704 / 0.4227 | 5.655 / 33.931 | 0.0564 / 0.0450 | 0.4929 / 0.3612 |
| 256 | 0.999 | 0.4160 | 0.5984 | 1.4 | 0.0704 / 0.4227 | 15.312 / 91.870 | 0.0898 / 0.0486 | 0.6051 / 0.3399 |
| 7680 | 0 | 0.0020 | 0.0138 | 6.8 | 0.0023 / 0.0141 | 0.002 / 0.014 | 0.0000 / 0.0000 | -0.0066 / -0.0050 |
| 7680 | 0.5 | 0.0021 | 0.0140 | 6.7 | 0.0023 / 0.0141 | 0.004 / 0.023 | 0.0001 / 0.0001 | -0.0065 / -0.0066 |
| 7680 | 0.9 | 0.0036 | 0.0185 | 5.1 | 0.0023 / 0.0141 | 0.022 / 0.134 | 0.0003 / 0.0003 | 0.0011 / 0.0137 |
| 7680 | 0.99 | 0.0250 | 0.0961 | 3.8 | 0.0023 / 0.0141 | 0.232 / 1.393 | 0.0036 / 0.0038 | 0.1176 / 0.4281 |
| 7680 | 0.999 | 0.1883 | 0.4249 | 2.3 | 0.0023 / 0.0141 | 2.194 / 13.165 | 0.0297 / 0.0206 | 0.7191 / 1.4387 |

Findings. (i) With no dependence at all, the v1 estimator returns S = 0.52-0.63 bits at N = 256 for every autocorrelation level, and at N = 7680 it returns R = 0.0250, S = 0.0961 (S/R = 3.8) for independent AR(1) series with phi = 0.99. These are the magnitudes that v1 reported for sleep (copy of the lead's audit table, `ref_v1_bias_audit_summary_copy.csv`: 30-s windows, N3, n = 8 subjects, observed R = 0.0216, S = 0.0958; Wake, n = 10, R = 0.0052, S = 0.0228, close to the phi = 0.9 row: R = 0.0036, S = 0.0185). Smoother signals give larger 'atoms', which is how a stage effect arises without any dependence. (ii) Prediction. For i.i.d. samples the first-order plug-in formula (`tpid.plugin_bias_iid`) is accurate at N = 7680 (S 0.0141 predicted, 0.0138 observed) and too low at N = 256 (0.423 vs 0.517), where 216 states are filled by 256 samples. Replacing N by the Bartlett effective sample size (`tpid.effective_n`) overpredicts the plug-in bias by a factor 5.0 (phi = 0.9) to 6.7 (phi = 0.99) for the pairwise MI at N = 7680: the effective sample size implied by the observed pairwise bias is 3995 and 524, against Bartlett values of 807 and 78 (quantile-bin indicators decorrelate faster than the signal). For the Gaussian-copula estimator the Bartlett-corrected formula (`tpid.gaussian_mi_bias`) predicts the pairwise MI bias well when N_eff is at least a few tens (N = 7680: phi = 0.9 predicted 0.0009, observed 0.0009; phi = 0.99 predicted 0.0096, observed 0.0101; phi = 0.999, N_eff = 8.2: predicted 0.1252, observed 0.0637); the predictions for R and S separately are upper bounds, because R is a minimum of two noisy estimates (observed R is 0.34 of the predicted value at phi = 0.9). (iii) KSG without a Theiler window is not safe in this configuration: for independent series with phi = 0.99 and N = 7680 it returns S = 0.428 bits, more than the plug-in estimator.

(figure file: `figures/fig_v1_bias_mechanism.png`)

### Resolution dependence of binned estimates, and KSG on deterministic maps

Source: `step2_binned_resolution.csv` (one realisation of N = 4,000,000 per process, lags (1,2), plug-in), `step2_ksg_deterministic.csv` (10 realisations per N).

| bins | logistic S | logistic I1 | Henon S | AR(1) 0.9 S (truth 0) | AR(2) oscillator S (truth 1.215) |
|---|---|---|---|---|---|
| 2 | 0.115 | 0.152 | 0.082 | 0.022 | 0.007 |
| 4 | 0.093 | 1.116 | 0.394 | 0.017 | 0.055 |
| 8 | 0.172 | 1.978 | 0.634 | 0.007 | 0.299 |
| 16 | 0.182 | 2.912 | 0.973 | 0.003 | 0.665 |
| 32 | 0.139 | 3.955 | 1.324 | 0.002 | 0.945 |
| 64 | 0.145 | 4.955 | 1.573 | 0.007 | 1.094 |

The binned logistic map shows 'synergy' of 0.09-0.18 bits at every resolution from 2 to 64 bins, although its true synergy is zero (Proposition 1); the pairwise information grows by about one bit per doubling of the bin count, as expected for a deterministic map. The binned synergy of the AR(2) oscillator approaches its true value only slowly (0.055 with 4 bins, 1.094 with 64). KSG on the noise-free maps does not converge: logistic I1 = 6.25, 8.23, 10.22, 12.21 bits at N = 1000, 4000, 16000, 64000 (two bits per fourfold N) with S = -0.74; Henon S = 0.84 -> 1.89. With 5% observation noise the estimates converge: logistic S = 0.218 and 0.237 at N = 16000 and 64000; Henon S = 0.958 and 0.973.

## 5. Nonlinear check: KSG on data versus gaussianized surrogates

Source: `step2_nonlinear_check.csv`, `step2_nonlinear_check_raw.csv` (10 realisations per process, N = 5000, 39 surrogates per realisation from `tpid.gaussianized_surrogate`, KSG k = 4, lag pairs (1,2), (1,3), (2,3), (2,4), (5,10)). Entries are the fraction of the 10 realisations in which the data value exceeds all 39 surrogates (one-sided rank p = 1/40 = 0.025 per realisation). 'KSG' compares KSG values directly, as prescribed. 'KSG - GC' compares the difference between the KSG and the Gaussian-copula estimate computed on the same series.

| process | pair | total: KSG | total: KSG - GC | S: KSG | S: KSG - GC | data / surrogate mean of KSG total | data / surrogate mean of KSG S |
|---|---|---|---|---|---|---|---|
| iid | (1,2) | 0.0 | 0.0 | 0.0 | 0.0 | -0.009 / -0.000 | -0.021 / -0.008 |
| iid | (2,3) | 0.0 | 0.0 | 0.0 | 0.0 | -0.002 / -0.000 | -0.017 / -0.008 |
| iid | (5,10) | 0.0 | 0.0 | 0.0 | 0.0 | 0.002 / 0.001 | -0.002 / -0.007 |
| ar1_0.9 | (1,2) | 0.1 | 0.0 | 0.0 | 0.0 | 1.207 / 1.196 | 0.011 / 0.005 |
| ar1_0.9 | (2,3) | 0.1 | 0.0 | 0.0 | 0.0 | 0.769 / 0.764 | 0.000 / 0.002 |
| ar1_0.9 | (5,10) | 0.2 | 0.1 | 0.0 | 0.0 | 0.323 / 0.315 | 0.020 / 0.013 |
| ar2_osc | (1,2) | 0.9 | 0.0 | 0.5 | 0.0 | 2.833 / 2.789 | 1.137 / 1.105 |
| ar2_osc | (2,3) | 0.3 | 0.0 | 0.3 | 0.0 | 1.807 / 1.781 | 1.019 / 0.995 |
| ar2_osc | (5,10) | 0.0 | 0.0 | 0.0 | 0.0 | 0.407 / 0.400 | 0.061 / 0.058 |
| ar2_cubed | (1,2) | 1.0 | 0.0 | 1.0 | 0.0 | 2.827 / 2.768 | 1.157 / 1.095 |
| ar2_cubed | (2,3) | 0.8 | 0.0 | 0.3 | 0.0 | 1.802 / 1.763 | 1.023 / 0.986 |
| ar2_cubed | (5,10) | 0.0 | 0.0 | 0.1 | 0.1 | 0.386 / 0.386 | 0.059 / 0.053 |
| sine | (1,2) | 1.0 | 1.0 | 1.0 | 1.0 | 1.107 / 0.746 | 0.118 / 0.034 |
| sine | (2,3) | 1.0 | 1.0 | 1.0 | 1.0 | 0.962 / 0.563 | 0.301 / 0.110 |
| sine | (5,10) | 1.0 | 1.0 | 0.1 | 0.1 | 1.414 / 0.973 | 0.126 / 0.094 |
| logistic | (1,2) | 1.0 | 1.0 | 0.0 | 0.0 | 7.810 / 0.445 | -0.730 / 0.245 |
| logistic | (2,3) | 1.0 | 1.0 | 0.0 | 0.0 | 6.337 / 0.092 | -0.693 / 0.002 |
| logistic | (5,10) | 1.0 | 1.0 | 0.0 | 0.0 | 1.492 / 0.018 | -1.958 / 0.000 |
| logistic_noise | (1,2) | 1.0 | 1.0 | 0.0 | 0.0 | 2.908 / 0.381 | 0.162 / 0.195 |
| logistic_noise | (2,3) | 1.0 | 1.0 | 1.0 | 1.0 | 2.423 / 0.092 | 0.167 / 0.001 |
| logistic_noise | (5,10) | 1.0 | 1.0 | 0.0 | 0.0 | 0.539 / 0.010 | -0.191 / -0.003 |
| henon | (1,2) | 1.0 | 1.0 | 1.0 | 1.0 | 6.484 / 0.150 | 1.255 / 0.003 |
| henon | (2,3) | 1.0 | 1.0 | 1.0 | 1.0 | 5.558 / 0.096 | 1.190 / 0.009 |
| henon | (5,10) | 1.0 | 1.0 | 0.0 | 0.0 | 1.545 / 0.032 | -0.554 / 0.010 |
| henon_noise | (1,2) | 1.0 | 1.0 | 1.0 | 1.0 | 3.177 / 0.147 | 0.908 / 0.005 |
| henon_noise | (2,3) | 1.0 | 1.0 | 1.0 | 1.0 | 2.714 / 0.097 | 0.898 / 0.011 |
| henon_noise | (5,10) | 1.0 | 1.0 | 1.0 | 1.0 | 0.945 / 0.031 | 0.165 / 0.008 |
| xgv | (1,2) | 1.0 | 1.0 | 1.0 | 1.0 | 0.326 / -0.001 | 0.320 / -0.009 |
| xgv | (2,3) | 0.0 | 0.0 | 0.0 | 0.0 | -0.003 / 0.000 | -0.015 / -0.007 |
| xgv | (5,10) | 0.0 | 0.0 | 0.0 | 0.0 | 0.001 / 0.000 | -0.008 / -0.007 |

Findings. (i) Where the data do not exceed the surrogates: i.i.d. noise, AR(1), the AR(2) oscillator and its cubed version (a static monotone nonlinearity, invisible to any copula-based estimate) under the difference statistic: the mean exceedance fraction over these 20 process-pair cells is 0.010 for total and 0.015 for S (nominal 0.025). (ii) The direct KSG comparison is not valid for strongly predictable linear processes: the Gaussian AR(2) oscillator 'exceeds' all surrogates in 0.9 of realisations for total and 0.5 for S at lags (1,2), and the cubed version in 1.0 and 1.0. The cause is that the surrogates do not reproduce the Gaussian-copula tPID of the data exactly (the Gaussian-copula total of the data exceeds all surrogates in 0.9 of realisations; Section 10, issue 1). (iii) Where the data exceed the surrogates under both statistics: the logistic and Henon maps with and without observation noise (total information at all three pairs in 1.0 of realisations), the noisy sinusoid (total), and the XOR-gated variance process at exactly the two pairs with non-zero ground truth, (1,2) and (1,3) (S: 1.0 and 1.0; at (2,3), (2,4), (5,10): 0.0, 0.0, 0.0), which localises the dependence to the correct lag pairs. (iv) Synergy specifically: Henon exceeds at (1,2), (1,3), (2,3), (2,4) (fractions 1.0, 1.0, 1.0, 1.0) and falls below all surrogates at (5,10) (1.0); the logistic map's KSG synergy is below every surrogate at all five pairs (smallest fraction 1.0; negative values, an estimator artefact of deterministic dependence); with observation noise the logistic map exceeds in S at (2,3) (1.0) but not at (1,2) (0.0).

## 6. Multi-lag Shannon observables (T1)

Source: `step2_multilag.csv`. Predictive information I(X[t]; lags) and O-information of (X[t], lags), without any PID. Gaussian processes: closed form; binary processes: exact pmf; nonlinear continuous processes: Gaussian copula (N = 200,000), median-binarised plug-in (N = 1,000,000) and, for predictive information only, KSG (N = 10,000).

| process (method) | quantity | lags 1-2 | 1-3 | 1-4 | 1-5 | 1-6 | (1,2,5,6) |
|---|---|---|---|---|---|---|---|
| ar1_0.9 (Gaussian closed form) | predictive information | 1.198 | 1.198 | 1.198 | 1.198 | 1.198 | 1.198 |
| ar1_0.9 (Gaussian closed form) | O-information | 0.770 | 1.540 | 2.310 | 3.080 | 3.850 | 1.582 |
| ar2_osc (Gaussian closed form) | predictive information | 2.892 | 2.892 | 2.892 | 2.892 | 2.892 | 2.892 |
| ar2_osc (Gaussian closed form) | O-information | -0.432 | 1.260 | 2.980 | 4.699 | 6.419 | 1.059 |
| powerlaw_beta1 (Gaussian closed form) | predictive information | 0.576 | 0.588 | 0.592 | 0.595 | 0.596 | 0.590 |
| powerlaw_beta1 (Gaussian closed form) | O-information | 0.317 | 0.661 | 1.021 | 1.389 | 1.761 | 0.758 |
| copy (exact pmf) | predictive information | 0.714 | 0.714 | 0.714 | 0.714 | 0.714 | 0.714 |
| copy (exact pmf) | O-information | 0.547 | 1.094 | 1.641 | 2.188 | 2.735 | 1.223 |
| xor (exact pmf) | predictive information | 0.714 | 0.714 | 0.714 | 0.714 | 0.714 | 0.714 |
| xor (exact pmf) | O-information | -0.714 | -0.333 | 0.137 | 0.606 | 1.076 | 0.015 |
| hier (exact pmf) | predictive information | 0.244 | 0.244 | 0.246 | 0.249 | 0.303 | 0.303 |
| hier (exact pmf) | O-information | 0.097 | 0.195 | 0.294 | 0.395 | 0.450 | 0.092 |
| henon_noise (median-binarised plug-in (N=1000000)) | predictive information | 0.202 | 0.346 | 0.394 | 0.418 | 0.437 | 0.296 |
| henon_noise (median-binarised plug-in (N=1000000)) | O-information | 0.026 | -0.091 | -0.132 | -0.108 | -0.033 | -0.098 |
| xgv (median-binarised plug-in (N=1000000)) | predictive information | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| xgv (median-binarised plug-in (N=1000000)) | O-information | -0.000 | -0.000 | -0.000 | -0.000 | -0.000 | -0.000 |
| xgv (KSG k=4, N=10000) | predictive information | 0.323 | 0.306 | 0.294 | 0.261 | 0.215 | 0.266 |
| henon_noise (KSG k=4, N=10000) | predictive information | 3.208 | 3.218 | 3.184 | 3.085 | 2.969 | 3.066 |
| logistic_noise (KSG k=4, N=10000) | predictive information | 2.949 | 2.911 | 2.801 | 2.634 | 2.475 | 2.624 |

Findings. (i) Predictive information saturates at the Markov order: AR(1) 1.198 bits for every lag set containing lag 1; AR(2) oscillator 2.892 from two lags on; the hierarchical process stays at 0.244-0.249 bits until lag 6 enters (0.303; the same value with lags (1,2,5,6): 0.303). The increment of predictive information when a lag is added is a conditional mutual information, a Shannon observable that locates higher-order memory without a PID. (ii) O-information of two lags is the co-information R - S (XOR -0.714, AR(2) oscillator -0.432: synergy-dominated; AR(1) 0.770: redundancy-dominated). With more adjacent lags it turns positive for every process with pairwise memory (AR(2) oscillator +1.260 with 3 lags, +6.419 with 6; XOR -0.333 with 3, +0.137 with 4), because each added neighbouring lag adds redundancy among the sources. The sign of the O-information is therefore a property of the lag set and must be reported with it. (iii) Estimator limits: the KSG predictive information of the XOR-gated variance process falls from 0.323 (2 lags) to 0.215 bits (6 lags) although the true value cannot decrease when lags are added (exact value with lags (1,2): 0.366); median binarisation removes this process's dependence entirely (0.000 bits).

## 7. Contrast with autocorrelation (T4, T5, T6)

### T5: AR(1) scaling against -1/2 log2(1 - rho^2)

Source: `step3_ar1_scaling.csv` (phi = 0.5, 0.9, 0.99; 45 pairs of lags 1,2,3,4,6,8,12,16,24,32; 20 realisations of N = 20000; Gaussian-copula estimator). By Proposition 1, R = I(l2) = -1/2 log2(1 - phi^(2 l2)) and total = I(l1). For the 87 of 135 process-pair cells with a theoretical value above 0.001 bits the estimated redundancy is within a factor 1.039 of the identity line, and total information (120 cells) within a factor 1.040; the largest deviations are at phi = 0.99 (estimated/true redundancy 0.962-0.983, the small-sample bias of Section 4). Below about 1e-4 bits the estimates sit on the estimator floor (1/(2N ln 2) = 3.6e-05 bits). Maximum estimated synergy over all cells: 2.8e-04 bits.

(figure file: `figures/fig_T5_ar1_scaling.png`)

### T6: oscillatory processes, where synergy comes from

Source: `step3_osc_maps_analytic.csv`, `step3_osc_tauscan.csv`, `step3_sine_truth_map.csv`, `step3_sine_noise_scale.csv`. Processes: x[t] = sin(2 pi t/T) + N(0, 0.2^2), T = 20 (the v1 sinusoid), and a Gaussian AR(2) oscillator with period 20 and pole modulus 0.95.

**Gaussian model of the sinusoid.** Its ACF is rho(k) = a cos(w k), w = 2 pi/T, a = P/(P + s^2) with signal power P = 1/2 and noise variance s^2, so 1/(1 - a) = 1 + SNR. With c1 = cos(w l1), c2 = cos(w l2), cd = cos(w (l2 - l1)):

- I1 = -1/2 log2(1 - a^2 c1^2), I2 = -1/2 log2(1 - a^2 c2^2);
- I12 = 1/2 log2[(1 - a^2 cd^2) / ((1 - a)(1 + a - 2 a^2 c1 c2 cd))], using c1^2 + c2^2 + cd^2 = 1 + 2 c1 c2 cd (the three cosines come from a rank-2 process);
- S = I12 - max(I1, I2), R = min(I1, I2).

Consequences. (1) *Period T/2.* All atoms depend on the lags only through squared cosines and the product c1 c2 cd, which are unchanged when either lag is shifted by T/2; the lag-pair map therefore repeats with period T/2 in each lag, twice as fast as the ACF. (2) *Where synergy peaks.* Two noisy samples of a sinusoid that are not half a period apart determine its amplitude and phase, so I12 is large (of order 1/2 log2(1 + SNR)) for every pair with sin(w (l2 - l1)) != 0, while each single lag carries at most -1/2 log2(1 - a^2). Synergy is the gap between the two. It is largest where the two lags sit symmetrically about a quarter period (modulo T/2), so that neither single-lag correlation is large and the sources are far from collinear: the maximum over lags 1-40 is 1.024 bits at (7,33), where rho(l1) = -0.544, rho(l2) = -0.544, rho(l2-l1) = -0.286. (3) *Degenerate pairs.* If l2 - l1 is a multiple of T/2 the sources are collinear (rho(l2-l1) = ±a) and the second source only averages noise: S(2,12) = 0.036 bits. If one lag is at a quarter period and the other at a half period, e.g. (5,10), then rho(l1) = 0 and rho(l2-l1) = 0, the near source adds nothing and S = 0.000. (4) *The noise level sets the scale.* At a pair with uncorrelated sources, (3,8), I12 = 3.33, 2.34, 1.40, 0.62, 0.15 bits and S = 2.57, 1.63, 0.81, 0.28, 0.06 bits for noise SD 0.05, 0.1, 0.2, 0.4, 0.8 (1/2 log2(1 + SNR) = 3.83, 2.84, 1.88, 1.02, 0.42). As the noise vanishes the 3x3 covariance becomes singular and synergy diverges: for a noisy sinusoid, the size of the synergy atom measures the signal-to-noise ratio, not a property of the oscillation.

**Along the v1-like scan (l1 = tau, l2 = 2 tau)** the Gaussian closed form gives S = 0.832 bits at tau = 3 and 7, 0.000 at tau = T/4 and 0.190 at tau = T/2; simulated Gaussian estimates on the raw series agree (tau = 3: 0.831; 20 realisations, N = 10,000).

**The sinusoid is not a Gaussian process.** Its exact atoms (equal-weight mixture over the 20 phases, Monte-Carlo integration of the exact density, standard error of I12 <= 0.0023 bits) differ from the Gaussian model: at a quarter period the true pairwise information is 0.420 bits, not 0, because x[t-T/4] determines |x[t]|. KSG recovers the exact values (max abs error over tau = 1..20: S 0.023, I1 0.013 bits; 10 realisations, N = 10,000), whereas the Gaussian-copula estimator is far too low (tau = 3: S = 0.335 vs exact 0.781; I(T/2) = 0.896 vs 1.280). The exact synergy map over lags 1-20 peaks at (3,7) with 0.851 bits (`step3_sine_truth_map.csv`).

**AR(2) oscillator (exactly Gaussian).** S(1,2) = -1/2 log2(1 - a2^2) = 1.215 bits is the global maximum of the map (pair (1,2)); synergy decays with both lags and is modulated at period T/2 (scan values: tau = 5: 0.045, tau = 7: 0.103, tau = 10: 0.000). Gaussian-copula estimates agree with the closed form (tau = 1: 1.181 vs 1.215; tau = 7: 0.105 vs 0.103); KSG carries a positive offset of about 0.026 bits where the true synergy is below 0.05 bits (tau = 9..20).

(figure file: `figures/fig_T6_oscillator_lagpairs.png`)

(figure file: `figures/fig_T6_supp_sinusoid_estimators.png`)

### T4: the ACF, the partial ACF and the Gaussian tPID map side by side

Source: `step3_acf_pacf_curves.csv`, `step3_acf_pacf_maps.csv`, `step3_powerlaw_check.csv`. For AR(1) the partial ACF is zero beyond lag 1 and S = 0 for every pair; the redundancy map is the far-lag mutual information. For the AR(2) oscillator pacf(2) = a2 = -0.9025 gives S(1,2) = 1.215 bits. For 1/f noise (exponent 1, knee at 0.002 cycles/sample) the partial ACF decays slowly and the synergy map is small but non-zero everywhere (maximum 0.031 bits over lags 1-30); the closed form was checked by simulation (max abs difference of S over 15 pairs: 0.0009 bits; total: 0.0025 bits; 10 realisations, N = 50000).

(figure file: `figures/fig_T4_acf_pacf_vs_tpid.png`)

## 8. Note for the response letter (not for the paper): the 'wide oscillations' and the ±0.98 / 1.95 values of v1 Fig. 4 and Fig. 6

Source: `step3_phiid_sine_scan.csv` (MMI PhiID atoms from the 4x4 Gaussian covariance of (x[t], x[t+tau], x[t+2tau], x[t+3tau]) built from the theoretical ACF; own implementation of the MMI double-redundancy lattice, checked against `phyid` on the v1 series (`step3_phiid_phyid_check.csv`: `phyid` returns xtx = 0.977, sts = 1.954 at tau = T/4 for seed 42, N = 12,000; own lattice 0.971 and 1.942 nats).

1. *Units.* `phyid` evaluates Gaussian entropies with natural logarithms, so the v1 Gaussian PhiID values are in nats although they were labelled bits (the discrete estimator uses log2, so v1 Fig. 8 compared nats with bits). In bits the tau = T/4 values are 1.405 and 2.809; in nats 0.974 and 1.947, which are the v1 numbers 0.98 and 1.95.
2. *What 0.98 is.* At tau = T/4, rho(tau) = rho(3 tau) = 0 and rho(2 tau) = -a = -0.926. The embedding splits into two mutually uncorrelated antiphase pairs, (x[t], x[t+T/2]) and (x[t+T/4], x[t+3T/4]). Each pair carries I = -1/2 ln(1 - a^2) = 0.974 nats (1.405 bits). This number is the mutual information implied by the autocorrelation at lag 2 tau = T/2; it is set by the noise level (a -> 1 makes each pair collinear and the value diverges). The 4-point covariance is not singular there (determinant 0.020, condition number 26); it is block-diagonal with two nearly collinear blocks.
3. *What 1.95 is.* The total past-future information is the sum of the two independent channels, 2 I = 1.947 nats. Under the MMI redundancy, two independent sources that each inform a joint target are assigned redundancy min(I, I) = I and, by the lattice arithmetic, synergy; this is the known double counting of MMI for independent channels. Solving the 16-atom lattice gives xtx = yty = I, rts = str = I, xts = yts = stx = sty = -I and sts = 2 I: the ±0.98 entries cancel pairwise and the only non-cancelling content is xtx + yty = 2 I. So 'sts = 1.95' is twice the lag-T/2 autocorrelation information, produced by MMI double counting; it is not information 'that no proper subset can provide', and it is not independent of autocorrelation.
4. *The oscillations with tau.* Across tau the synergistic-storage atom takes the values 0.09, 0.24, 0.73, 0.24, 1.95, 0.24, 0.73, 0.24, 0.09, 0.06 nats for tau = 1..10 and repeats with period T/2. It jumps between regimes because the min() operations of MMI switch branches as the squared correlations rho(tau)^2, rho(2 tau)^2, rho(3 tau)^2 cross each other: at tau = T/2 all four points are collinear and the redundancy atom dominates (rtr = 0.974 of 1.292 nats; the v1 value 0.97), at tau = T/4 the two-channel configuration above occurs, and in between the atoms are differences of large, noise-controlled terms. The same ACF explains every value; no higher-order structure is involved.

## 9. Toy families separating temporal PID from standard metrics (step 4)

Source: `step4_families_summary.csv`, `step4_families_raw.csv`, `step4_matched_params.csv`, `step4_discriminability.csv`, `step4_matched_spectrum_tests.csv`, `step4_surrogate_identity_check.csv`. 20 realisations of N = 15000 samples per family member; a sampling rate of 250 Hz is assumed so that band power and the aperiodic exponent are defined (lag pairs (1,2), (2,4), (5,10), (10,20) = 4/8, 8/16, 20/40, 40/80 ms). tPID measures: Gaussian-copula total, R, S, S/(S+R), co-information per pair; multilag predictive information and O-information for lags 1-6. Standard metrics (`tpid.metrics`): tau_e, tau_int, LZc, aperiodic exponent (specparam, 1-45 Hz), relative band powers, linear predictive information / entropy rate (AR model, order by BIC).

**(i) AR(1), coefficient swept from 0.1 to 0.99.**

| phi | tau_e (ms) | LZc | aperiodic exponent | relative alpha | linear pred. info (bits) | tPID total (1,2) | R (1,2) | S (1,2) |
|---|---|---|---|---|---|---|---|---|
| 0.1 | 2.8 | 1.022 | 0.03 | 0.116 | 0.007 | 0.007 | 0.000 | 0.0001 |
| 0.5 | 6.1 | 0.940 | 0.35 | 0.156 | 0.205 | 0.205 | 0.045 | 0.0001 |
| 0.9 | 37.8 | 0.571 | 1.37 | 0.126 | 1.196 | 1.194 | 0.768 | 0.0001 |
| 0.99 | 382.5 | 0.221 | 1.97 | 0.023 | 2.815 | 2.769 | 2.282 | 0.0001 |

Every standard metric moves (range across members divided by pooled within-member SD: tau_e 18, LZc 74, exponent 47, predictive information 84), and so do total information (90) and redundancy (77); synergy stays at zero (largest member mean over the four lag pairs: 0.0003 bits; range/SD 0.5). The tPID total at (1,2) equals the linear predictive information to within 0.045 bits for every member: for an AR(1) process the total is the entropy-rate information, as Pedro's sleep comment anticipated. Caveat: S/(S+R) is undefined when both atoms are at the estimator floor (it is then a ratio of two estimation errors); it is reported only where S + R > 0.01 bits (for AR(1) phi = 0.1 the ratio at (1,2) is defined in 0 of 20 realisations).

**(ii) AR(2) processes matched to AR(1) phi = 0.9 on one standard metric.** Closed-form parameters and theoretical values are in the matched-parameter file; measured values:

| matched metric | a2 | a1 | matched metric, measured | S/(S+R) (1,2): theory | measured (mean ± SD) | S (1,2) | LZc | tau_e (ms) | exponent | linear pred. info |
|---|---|---|---|---|---|---|---|---|---|---|
| lag-1 autocorrelation | -0.8 | 1.6200 | 0.900 | 0.643 | 0.643 ± 0.007 | 0.735 | 0.568 | 11.7 | 0.93 | 1.934 |
| lag-1 autocorrelation | -0.5 | 1.3500 | 0.901 | 0.287 | 0.283 ± 0.009 | 0.205 | 0.601 | 15.4 | 1.04 | 1.410 |
| lag-1 autocorrelation | -0.2 | 1.0800 | 0.899 | 0.043 | 0.044 ± 0.003 | 0.030 | 0.593 | 25.3 | 1.22 | 1.224 |
| lag-1 autocorrelation | 0 | 0.9000 | 0.899 | 0.000 | 0.000 ± 0.000 | 0.000 | 0.568 | 37.3 | 1.35 | 1.193 |
| lag-1 autocorrelation | 0.3 | 0.6300 | 0.901 | 0.063 | 0.064 ± 0.004 | 0.069 | 0.518 | 71.4 | 1.59 | 1.271 |
| lag-1 autocorrelation | 0.6 | 0.3600 | 0.898 | 0.100 | 0.101 ± 0.003 | 0.133 | 0.449 | 147.4 | 1.79 | 1.507 |
| linear predictive information | -0.9 | 0.0000 | 1.194 | undefined (S = R = 0) | undefined | 0.000 | 0.597 | 2.5 | -0.39 | 1.194 |
| linear predictive information | -0.6 | 1.3416 | 1.201 | 0.581 | 0.583 ± 0.011 | 0.324 | 0.688 | 9.9 | 0.61 | 1.201 |
| linear predictive information | -0.3 | 1.1563 | 1.199 | 0.111 | 0.111 ± 0.005 | 0.068 | 0.617 | 19.1 | 1.08 | 1.199 |
| linear predictive information | 0 | 0.9000 | 1.192 | 0.000 | 0.000 ± 0.000 | 0.000 | 0.571 | 37.9 | 1.35 | 1.192 |
| linear predictive information | 0.3 | 0.6226 | 1.193 | 0.067 | 0.067 ± 0.004 | 0.067 | 0.545 | 61.5 | 1.53 | 1.193 |
| tau_e (ms) | -0.6 | 1.5562 | 37.935 | 0.199 | 0.196 ± 0.005 | 0.315 | 0.382 | 37.9 | 1.85 | 2.419 |
| tau_e (ms) | -0.3 | 1.2279 | 36.948 | 0.066 | 0.067 ± 0.003 | 0.068 | 0.485 | 36.9 | 1.49 | 1.662 |
| tau_e (ms) | 0 | 0.9000 | 38.314 | 0.000 | 0.000 ± 0.000 | 0.000 | 0.568 | 38.3 | 1.37 | 1.201 |
| tau_e (ms) | 0.3 | 0.5758 | 37.383 | 0.094 | 0.093 ± 0.005 | 0.067 | 0.648 | 37.4 | 1.31 | 0.878 |
| LZc | -0.6 | 1.4665 | 0.567 | 0.356 | 0.357 ± 0.008 | 0.323 | 0.567 | 15.6 | 1.14 | 1.650 |
| LZc | -0.3 | 1.1871 | 0.569 | 0.090 | 0.090 ± 0.005 | 0.067 | 0.569 | 24.2 | 1.24 | 1.359 |
| LZc | 0 | 0.9000 | 0.570 | 0.000 | 0.000 ± 0.000 | 0.000 | 0.570 | 38.0 | 1.36 | 1.196 |
| LZc | 0.3 | 0.6134 | 0.570 | 0.072 | 0.074 ± 0.004 | 0.069 | 0.570 | 54.8 | 1.48 | 1.111 |

With the lag-1 autocorrelation fixed at 0.9 the synergy fraction ranges from 0.000 to 0.643; with predictive information (entropy rate) fixed, from 0.000 to 0.581; with tau_e fixed, to 0.199; with LZc fixed (measured 0.567-0.570), to 0.356. Range/SD of S/(S+R) at (1,2) in the four sets: 120, 93, 49, 67; of the matched metric: 0.6, 0.4, 0.8, 0.3. In the member with a1 = 0, a2 = -0.9 (two interleaved AR(1) chains) the lag-1 source is uninformative, S = R = 0 and the whole predictive information is unique to the far lag (U2 = 1.198 bits); the ratio is undefined there. No single scalar summary of the ACF fixes the synergy-redundancy balance. In each set the other standard metrics also differ between members (table), because each set is matched on one metric only; a description of the whole spectrum would separate the members as well.

(figure file: `figures/fig_step4_ar1_and_matched_sets.png`)

**(iii) 1/f^beta noise and (iv) 10-Hz oscillation on a 1/f^beta background.**

| family | member | fitted exponent | relative alpha | S/(S+R) (1,2) theory / measured | S/(S+R) (5,10) theory / measured | S/(S+R) (10,20) theory / measured | total (1,2) theory / measured |
|---|---|---|---|---|---|---|---|
| iii_powerlaw | beta=0.0 | 0.01 | 0.110 | floor | floor | floor | 0.000 / 0.000 |
| iii_powerlaw | beta=0.5 | 0.51 | 0.131 | 0.191 / 0.186 | floor | floor | 0.102 / 0.100 |
| iii_powerlaw | beta=1.0 | 0.99 | 0.108 | 0.046 / 0.047 | 0.190 / 0.191 | 0.237 / 0.235 | 0.576 / 0.572 |
| iii_powerlaw | beta=1.5 | 1.50 | 0.063 | 0.002 / 0.002 | 0.039 / 0.039 | 0.053 / 0.052 | 1.561 / 1.536 |
| iii_powerlaw | beta=2.0 | 1.97 | 0.027 | 0.009 / 0.008 | 0.000 / 0.000 | 0.000 / 0.000 | 2.869 / 2.830 |
| iii_powerlaw | beta=2.5 | 2.48 | 0.010 | 0.050 / 0.042 | 0.039 / 0.034 | 0.042 / 0.039 | 4.302 / 4.136 |
| iii_powerlaw | beta=3.0 | 2.98 | 0.003 | 0.127 / 0.070 | 0.124 / 0.094 | 0.128 / 0.105 | 5.792 / 5.188 |
| iv_a_osc_power | w=0.0 | 1.50 | 0.060 | 0.002 / 0.002 | 0.039 / 0.039 | 0.053 / 0.050 | 1.561 / 1.557 |
| iv_a_osc_power | w=0.05 | 1.51 | 0.103 | 0.000 / 0.001 | 0.012 / 0.013 | 0.132 / 0.129 | 1.576 / 1.560 |
| iv_a_osc_power | w=0.1 | 1.50 | 0.152 | 0.000 / 0.000 | 0.000 / 0.001 | 0.207 / 0.209 | 1.592 / 1.569 |
| iv_a_osc_power | w=0.2 | 1.51 | 0.238 | 0.003 / 0.003 | 0.058 / 0.066 | 0.297 / 0.298 | 1.630 / 1.622 |
| iv_a_osc_power | w=0.4 | 1.55 | 0.379 | 0.028 / 0.027 | 0.711 / 0.685 | 0.316 / 0.316 | 1.735 / 1.735 |
| iv_a_osc_power | w=0.6 | 1.58 | 0.507 | 0.099 / 0.099 | 0.991 / 0.983 | floor | 1.907 / 1.896 |
| iv_b_osc_exponent | beta=0.5 | 0.56 | 0.308 | 0.166 / 0.168 | floor | floor | 0.201 / 0.202 |
| iv_b_osc_exponent | beta=1.0 | 1.02 | 0.268 | 0.029 / 0.029 | 0.027 / 0.068 | 0.397 / 0.398 | 0.693 / 0.685 |
| iv_b_osc_exponent | beta=1.5 | 1.52 | 0.229 | 0.003 / 0.003 | 0.058 / 0.061 | 0.297 / 0.300 | 1.630 / 1.620 |
| iv_b_osc_exponent | beta=2.0 | 2.00 | 0.226 | 0.108 / 0.104 | 0.138 / 0.141 | 0.224 / 0.226 | 2.795 / 2.764 |
| iv_b_osc_exponent | beta=2.5 | 2.37 | 0.240 | 0.298 / 0.283 | 0.156 / 0.152 | 0.182 / 0.182 | 3.900 / 3.828 |

('floor': S + R below 0.01 bits, ratio undefined; a dagger marks ratios defined in only some of the 20 realisations; measured ratios are biased upwards where S + R is within a few times the floor, e.g. family iv_b, beta = 1.0, pair (5,10).) In pure 1/f noise the synergy fraction is small and non-monotonic in the exponent. Adding a 10-Hz oscillation at a fixed exponent (fitted exponent 1.50-1.58) raises the synergy fraction at lag pairs commensurate with the period, from 0.039 to 0.991 at (5,10) and from 0.053 to 0.316 at (10,20) for power fraction 0.4 (at 0.6 S + R falls below the floor there). Changing the exponent at a fixed oscillatory power fraction of 0.2 (relative alpha 0.23-0.31) changes the synergy fraction just as much ((1,2): 0.166, 0.003, 0.298 for beta = 0.5, 1.5, 2.5). The Gaussian synergy fraction therefore responds to both oscillatory power and aperiodic slope and is specific to neither. Simulation follows the closed form except for very steep spectra, where the 60-s series is too short (beta = 3: S/(S+R) at (1,2) measured 0.070, theory 0.127; total 5.19 vs 5.79 bits).

(figure file: `figures/fig_step4_spectral_families.png`)

**(v) Matched-spectrum pairs: copula-normalised nonlinear process versus its gaussianized (phase-randomised) surrogate.** Paired over 20 realisations; Wilcoxon signed-rank test, Holm correction within each process over all measures with a defined value (39-43 measures).

| measure | AR(2) cubed | noisy sinusoid | logistic | logistic + noise | Henon | Henon + noise | XOR-gated variance |
|---|---|---|---|---|---|---|---|
| relative alpha power | 0.495 / 0.493 | 0.930 / 0.930 | 0.047 / 0.047 | 0.063 / 0.064 | 0.022 / 0.022 | 0.026 / 0.026 | 0.111 / 0.110 |
| aperiodic exponent | 1.498 / 1.489 | -0.002 / -0.003 | -0.592 / -0.564 | -0.369 / -0.379 | -0.895 / -0.862 | -0.783 / -0.832 | 0.016 / 0.006 |
| tau_e (ms) | 16.122 / 16.120 | 13.875 / 13.873* | 1.694 / 1.694 | 1.714 / 1.714 | 1.769 / 1.769 | 1.780 / 1.780 | 2.532 / 2.532 |
| linear predictive information | 2.860 / 2.852 | 1.281 / 1.281 | 0.498 / 0.498 | 0.405 / 0.405 | 0.280 / 0.280* | 0.260 / 0.260 | 0.000 / 0.000 |
| tPID total (1,2), Gaussian copula | 2.860 / 2.836* | 0.737 / 0.559* | 0.436 / 0.436* | 0.374 / 0.374* | 0.150 / 0.150 | 0.144 / 0.144 | 0.000 / 0.000 |
| tPID S (1,2), Gaussian copula | 1.185 / 1.163* | 0.005 / 0.020* | 0.236 / 0.235* | 0.190 / 0.190* | 0.003 / 0.003 | 0.004 / 0.004 | 0.000 / 0.000 |
| LZc | 0.433 / 0.435 | 0.241 / 0.345* | 0.647 / 0.891* | 0.656 / 0.899* | 0.575 / 0.934* | 0.595 / 0.937* | 1.024 / 1.025 |
| tPID total (1,2), KSG | 2.821 / 2.819 | 1.122 / 0.748* | 7.816 / 0.448* | 2.904 / 0.385* | 6.496 / 0.146* | 3.187 / 0.147* | 0.334 / -0.002* |
| tPID S (1,2), KSG | 1.133 / 1.130 | 0.129 / 0.034* | -0.734 / 0.244* | 0.170 / 0.197* | 1.248 / 0.004* | 0.906 / 0.011* | 0.323 / -0.007* |
| predictive information, 3 lags, KSG | 2.726 / 2.724 | 1.347 / 0.858* | 7.074 / 0.440* | 2.834 / 0.373* | 6.037 / 0.196* | 3.180 / 0.191* | 0.301 / 0.000* |

(Entries: mean over data / mean over surrogates; * Holm-corrected p < 0.05, n = 20 pairs.)

Findings. (1) Band powers and the aperiodic exponent do not differ between data and surrogate in any of the 7 processes (smallest Holm-corrected p over 6 measures x 7 processes: 0.09). (2) Gaussian tPID: by construction nothing can differ. The phase-randomised surrogate has exactly the circular autocorrelation of the copula-normalised data, so the Gaussian total and synergy computed from the circular ACF without re-normalisation are identical (max abs difference 1.8e-13 bits over 9 processes x 20 realisations). The differences marked * in the Gaussian rows are produced by the estimator pipeline, not by the processes: `tpid.tpid_gaussian` uses the non-circular ACF and re-normalises the ranks of the surrogate, which lowers the surrogate's total by 0.82% for the AR(2) oscillator, 0.99% for its cubed version and 23.2% for the sinusoid (whose phase-randomised line spectrum is not Gaussian), and by at most 0.09% for the maps. (3) LZc differs for the maps (Henon 0.575 vs 0.934) and the sinusoid, but not for the XOR-gated variance process (1.024 vs 1.025, Holm p = 1.00), whose sign sequence is i.i.d. (4) KSG tPID differs for every process with nonlinear temporal dependence, including the XOR-gated variance process (total 0.334 vs -0.002 bits, S 0.323 vs -0.007), for which no standard metric and no Gaussian measure differs, and at lags (2,4) it does not differ for that process (total 0.002 vs -0.003): the dependence is localised to the generating lag pair. It does not differ for the cubed AR(2) process (total 2.821 vs 2.819, Holm p = 1.00): a static monotone nonlinearity is invisible to copula-based estimates.

(figure file: `figures/fig_step4_matched_spectrum.png`)

### Conclusions of step 4: what temporal PID adds and what it does not

Redundant with standard metrics (Gaussian or Gaussian-copula estimator):

1. Every Gaussian atom is a function of the ACF at three lags, hence of the power spectrum. On a spectrum-matched surrogate the Gaussian tPID is the same by construction; it cannot support any claim of structure beyond the spectrum.
2. Total information at the shortest lag pair tracks linear predictive information / entropy rate (identical for AR(1)); it moves with LZc, tau_e and the aperiodic exponent in every family tested.
3. Redundancy under MMI is the pairwise auto-mutual-information at the less informative lag, a one-lag quantity (-1/2 log2(1 - rho^2) for Gaussian data).
4. The synergy fraction responds to oscillatory power and to the aperiodic exponent alike; it is not a selective marker of either.

What temporal PID can support that the standard scalar metrics cannot:

1. A lag-resolved statement of whether a second lag adds information beyond the first (conditional MI, S + U2), i.e. the order of the memory: zero for first-order Markov dynamics, non-zero for oscillatory or higher-order dynamics. Scalar metrics matched on lag-1 autocorrelation, tau_e, entropy rate or LZc do not fix it (family ii). For Gaussian data this is the partial-autocorrelation structure in bits: a re-parametrisation of the spectrum, not new information, but one that the usual scalar summaries do not expose.
2. With a model-free estimator (KSG) and a spectrum-matched null, lag-specific nonlinear dependence that leaves the spectrum, the autocorrelation function and, in the XOR-gated variance example, LZc unchanged. This is the only setting in which 'beyond autocorrelation' is a valid claim, and it requires the difference statistic (KSG minus Gaussian-copula) or an equivalent control for surrogate mismatch.
3. PID-free multi-lag summaries (predictive-information increments, co-information / O-information) that carry the same message without choosing a redundancy function.

## 10. Issues found in the shared `tpid` package (not edited; worked around in the scripts)

1. `gaussianized_surrogate` does not leave the Gaussian-copula tPID unchanged, contrary to its docstring. Phase randomisation preserves the circular ACF; `tpid_gaussian` uses the non-circular ACF and re-normalises ranks. The surrogate total at lags (1,2) is lower than the data value by 0.024 bits (AR(2) oscillator), 0.0031 bits (AR(1) 0.9) and 0.171 bits (noisy sinusoid) at N = 15,000 (`step4_surrogate_identity_check.csv`). Consequence: a direct KSG data-versus-surrogate test rejects for linear Gaussian processes with high predictability (0.9 of realisations of the AR(2) oscillator at N = 5000). Workaround used here: compare KSG minus Gaussian-copula on the same series (0.0 of realisations). End-point matching of the segment did not remove the effect in a pilot (not saved).
2. `ksg_mi` has no Theiler window. In the within-series setting the bias is small at N >= 4000 (Section 4), but for independent smooth series it is large (S = 0.428 bits at phi = 0.99, N = 7680; 1.439 at phi = 0.999). KSG should not be used for a far-window floor without subsampling or a Theiler correction. KSG predictive information also decreases with the number of lags (Section 6).
3. `effective_n` (Bartlett) combined with `plugin_bias_iid` overpredicts the plug-in bias of binned autocorrelated data by a factor 5.0-6.7 (Section 4); combined with `gaussian_mi_bias` it is accurate for pairwise and joint MI when N_eff is at least a few tens; `gaussian_mi_bias` is undefined for N_eff <= 3 (digamma of a non-positive argument) and was not evaluated here for N_eff <= 4.
4. `mmi_atoms` returns S_frac = S/(S+R) even when both atoms are at the estimator floor, where it is a ratio of two estimation errors. In step 4 the ratio is reported only where S + R > 0.01 bits; mask before averaging ratios.
5. `gaussian_triplet_mi` clips 1 - R^2 at 1e-12, capping MI at 19.93 bits (harmless for data).
6. The Gaussian-copula estimator is biased downwards for short, strongly autocorrelated series (total -0.52 bits at N = 1000, -0.10 at N = 8000 for phi = 0.99); relevant for epoch lengths in the sleep analysis.

## 11. Figure list (PNG at 300 dpi and PDF in `results/paper_v2/toy/figures/`)

- `fig_T5_ar1_scaling.png` (+ `fig_T5_ar1_scaling.pdf`): For AR(1) processes redundancy equals the far-lag and total information the near-lag mutual information -1/2 log2(1 - rho^2); simulated points lie on the identity line down to the estimator floor (T5).
- `fig_T6_oscillator_lagpairs.png` (+ `fig_T6_oscillator_lagpairs.pdf`): In oscillatory processes synergy is fixed by the autocorrelation function: it recurs with period T/2 in each lag, peaks where both sources are individually weakly informative but not collinear, and vanishes at collinear pairs (T6).
- `fig_T6_supp_sinusoid_estimators.png` (+ `fig_T6_supp_sinusoid_estimators.pdf`): For the phase-coherent noisy sinusoid the pairwise information at a quarter period is 0.42 bits, not zero; KSG tracks the exact values while Gaussian estimators miss the nonlinear part (T6, T7).
- `fig_T4_acf_pacf_vs_tpid.png` (+ `fig_T4_acf_pacf_vs_tpid.pdf`): The Gaussian redundancy map is the far-lag ACF in bits and the synergy map is the partial-autocorrelation structure in bits, shown for AR(1), an AR(2) oscillator and 1/f noise (T4).
- `fig_suite_truth_vs_estimators.png` (+ `fig_suite_truth_vs_estimators.pdf`): Each estimator recovers the known atoms only within its domain: plug-in for symbols, Gaussian copula for Gaussian processes, KSG for continuous processes; 4-bin plug-in is biased for all continuous processes (T7).
- `fig_suite_synergy_maps.png` (+ `fig_suite_synergy_maps.pdf`): Estimated synergy lag-pair maps reproduce the ground-truth maps for the hierarchical process (plug-in), the XOR-gated variance process and the sinusoid (KSG) and the AR(2) oscillator (Gaussian copula).
- `fig_T7_estimator_benchmark.png` (+ `fig_T7_estimator_benchmark.pdf`): Bias of synergy and total information versus sample size: binned estimators keep a discretisation bias at any N; Gaussian-copula and KSG converge but are biased downwards for short, strongly structured series (T7).
- `fig_v1_bias_mechanism.png` (+ `fig_v1_bias_mechanism.pdf`): With sources independent of the target, the v1 estimator (6 bins, plug-in) returns about 0.5 bits of 'synergy' at N = 256 and autocorrelation-dependent R and S at N = 7680; the Gaussian-copula floor is 12 to 428 times lower for S and 5 to 62 times lower for R.
- `fig_step4_ar1_and_matched_sets.png` (+ `fig_step4_ar1_and_matched_sets.pdf`): In AR(1) processes every standard metric moves while synergy stays zero; in AR(2) processes matched on one standard metric the synergy fraction still varies.
- `fig_step4_spectral_families.png` (+ `fig_step4_spectral_families.pdf`): The Gaussian synergy fraction responds both to oscillatory power at a fixed aperiodic exponent and to the exponent at fixed oscillatory power.
- `fig_step4_matched_spectrum.png` (+ `fig_step4_matched_spectrum.pdf`): Against spectrum-matched surrogates, spectral metrics do not differ, Gaussian tPID differs only through estimator mismatch, LZc differs for the maps but not for the XOR-gated variance process, and KSG tPID differs for every nonlinear process.

## 12. Methods paragraph

Toy models. Temporal PID decomposes I(X[t-l1], X[t-l2]; X[t]) = R + U1 + U2 + S for lags l1 < l2 (samples), with the minimum-mutual-information redundancy R = min(I1, I2), S = I12 - max(I1, I2). Processes: i.i.d. Gaussian noise; binary noisy COPY x[t] = x[t-1] XOR b[t] and noisy XOR x[t] = x[t-1] XOR x[t-2] XOR b[t], b ~ Bernoulli(0.05); a hierarchical binary process (probability 0.6 copy of lag 1, 0.3 XOR of lags 5 and 6, 0.1 fair coin); Gaussian AR(1) with coefficient 0.5, 0.9, 0.99; a Gaussian AR(2) oscillator with period 20 samples and pole modulus 0.95 (coefficients 1.8070, -0.9025); a noisy sinusoid sin(2 pi t/20) + N(0, 0.2^2); the logistic map (r = 3.9) and the x-coordinate of the Henon map (a = 1.4, b = 0.3), noise-free and with additive Gaussian observation noise of 5% of the signal SD; and an XOR-gated variance process x[t] = g[t] e[t], e ~ N(0,1), g[t] = 0.5 if sign(x[t-1]) = sign(x[t-2]) and 2 otherwise, which has zero autocorrelation at all lags and synergy at lags (1,2). Ground truth: exact stationary block distributions for the binary chains; closed-form Gaussian atoms from the theoretical autocorrelation function for the Gaussian processes; Monte-Carlo integration (1e5-2e5 samples) of the exact mixture density over the 20 phases for the sinusoid; numerical integration for the XOR-gated variance process (I12 = 0.366 bits at lags (1,2), 0.140 bits at (1,3), zero elsewhere). The noise-free maps have no finite mutual information. Estimators: (i) Gaussian copula: rank-normalise the series, compute the biased sample autocorrelation, and evaluate the closed-form Gaussian atoms; (ii) Kraskov-Stoegbauer-Grassberger estimator (algorithm 1, k = 4, maximum norm) on rank-normalised lagged triplets; (iii) plug-in estimator on the symbols (binary processes) or on 4 equal-occupancy bins (continuous processes), without and with the Miller-Madow correction. Lag-pair maps used 20 realisations of 10,000 samples (all pairs of lags 1-8 for binary processes; lags 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20 for continuous ones). Estimator bias and SD were measured at lags (1,2) over 100 realisations for N = 250 to 16,000 on nine Gaussian processes (AR(1) with coefficient 0 to 0.99, two AR(2) processes), with 4 and 8 bins for the plug-in estimator; the asymptotic binned value was taken from one realisation of 4e6 samples. The v1 sleep configuration was emulated with three mutually independent AR(1) series as sources and target (6 bins, N = 256 and 7680, 200 realisations). Nonlinearity was tested by comparing, for each of 10 realisations (N = 5000), the difference between the KSG and the Gaussian-copula estimate on the data with the same difference on 39 surrogates obtained by phase-randomising the rank-normalised series (one-sided rank test, p = 0.025 per realisation); the difference is used because phase randomisation preserves the circular, not the linear, autocorrelation, which biases a direct comparison for highly predictable linear processes. PID-free measures for 2-6 lags were the predictive information and the O-information (closed form for Gaussian processes, exact for binary chains). Positioning against standard metrics used 20 realisations of 15,000 samples (60 s at a nominal 250 Hz) per family member: AR(1) with coefficient 0.1-0.99; AR(2) processes matched to AR(1) (0.9) on lag-1 autocorrelation, linear predictive information, 1/e autocorrelation time or Lempel-Ziv complexity (the last by bisection on simulated series); Gaussian noise with spectrum (f_k^2 + f^2)^(-beta/2), f_k = 0.002 cycles/sample, beta = 0-3; the same noise plus a 10-Hz AR(2) oscillation (pole modulus 0.97) with power fraction 0-0.6 at beta = 1.5, or beta = 0.5-2.5 at power fraction 0.2; and nonlinear processes paired with their phase-randomised rank-normalised surrogates; the synergy fraction S/(S+R) was computed only where S + R > 0.01 bits (paired Wilcoxon tests over realisations, Holm-corrected within process). Standard metrics: 1/e and integrated autocorrelation times, Lempel-Ziv complexity (LZ76, median binarisation), aperiodic exponent (specparam, fixed mode, 1-45 Hz, Welch spectrum with 4-s segments), relative band powers, and linear predictive information from an AR model with order chosen by BIC (maximum 40). Code: `tpid` package and `scripts/paper/toy_v2_*.py`; seeds are fixed in each script.

## 13. File index

Scripts (`scripts/paper/`): toy_v2_common.py, toy_v2_step1_theory.py, toy_v2_step2_suite.py, toy_v2_step2_benchmark.py, toy_v2_step2_nonlinear_multilag.py, toy_v2_step2_figures.py, toy_v2_step3_data.py, toy_v2_step3_phyid_check.py, toy_v2_step3_figures.py, toy_v2_step4_families.py, toy_v2_step4_surrogate_check.py, toy_v2_step4_figures.py, toy_v2_make_summary.py.

Result tables (`results/paper_v2/toy/`): ref_v1_bias_audit_summary_copy.csv, step1_coinfo_oinfo.csv, step1_headline_synergy_vs_acf.csv, step1_prop1_markov.csv, step1_prop2_ar2_pacf.csv, step1_prop2_gaussian.csv, step1_stationarity.csv, step1_v1_ar2_compare.csv, step1_v1_audit.csv, step1_v1_hier_compare.csv, step1_v1_hier_seed_check.csv, step2_benchmark_asymptote.csv, step2_benchmark_long.csv, step2_binned_resolution.csv, step2_ksg_deterministic.csv, step2_multilag.csv, step2_nonlinear_check.csv, step2_nonlinear_check_raw.csv, step2_suite_maps.csv, step2_v1config_null.csv, step3_acf_pacf_curves.csv, step3_acf_pacf_maps.csv, step3_ar1_scaling.csv, step3_osc_acf.csv, step3_osc_maps_analytic.csv, step3_osc_tauscan.csv, step3_phiid_phyid_check.csv, step3_phiid_sine_scan.csv, step3_powerlaw_check.csv, step3_sine_noise_scale.csv, step3_sine_truth_map.csv, step4_discriminability.csv, step4_families_raw.csv, step4_families_summary.csv, step4_matched_params.csv, step4_matched_spectrum_tests.csv, step4_surrogate_identity_check.csv.
