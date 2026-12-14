> **Preview of the manuscript.** This Markdown file is generated from `paper/main.tex` for reading inside the app; the LaTeX project is the source of record. Citations appear as author-year labels here and as numbers in the compiled PDF.

## Abstract

Measures of temporal dependence in neural signals, such as autocorrelation timescales, entropy rate, Lempel–Ziv complexity and spectral slope, quantify how much the past of a signal says about its present, but not how that information is distributed across past time points. We study temporal partial information decomposition (tPID), in which two lagged samples of a signal are the sources and its present sample is the target, and the information they carry is split into redundant, unique and synergistic parts over a grid of lag pairs. We give three results that fix what the decomposition can mean. First, a first-order Markov process has no synergy and no unique information at the far lag, for any lag pair and any non-negative decomposition. Second, for Gaussian processes every atom is a closed-form function of the autocorrelation function at three lags, and synergy is a partial autocorrelation expressed in bits. Third, the difference between redundancy and synergy, and its extension to more than two lags, can be obtained without choosing a decomposition. Simulations show which estimator recovers the known atoms in which class of process, and that a binned estimator applied to short windows returns stage-like “effects” when no dependence exists. In matched families of processes the balance between synergy and redundancy varies while autocorrelation time, entropy rate or Lempel–Ziv complexity is held fixed, yet with a Gaussian estimator it remains a re-expression of the power spectrum; only a model-free estimator tested against spectrum-matched surrogates detects structure beyond it. In overnight sleep EEG (10 participants, 6 channels), total information mirrored Lempel–Ziv complexity (within-subject $\rho = -0.94$), the balance between synergy and redundancy separated sleep stages in a lag-specific way, a model-free estimator found a small excess over the rank autocorrelation function (about 0.06 bits, partly explained by amplitude nonstationarity), and tPID features did not improve sleep-stage classification over standard spectral and complexity metrics. Temporal PID is therefore best used as a lag-resolved description of temporal structure, together with an explicit inference protocol, and not as a source of new discriminative features.

## 1. Introduction

How much the past of a neural signal tells us about its present is one of the most widely used properties of electrophysiological and haemodynamic recordings. It appears as the decay time of the autocorrelation function, used to define intrinsic neural timescales (Murray et al. 2014; Gao et al. 2020; Zeraati et al. 2022); as entropy rate and its practical proxy, Lempel–Ziv complexity (Lempel & Ziv 1976; Schartner et al. 2015; Schartner et al. 2017); as the exponent of the aperiodic component of the power spectrum (Donoghue et al. 2020; Lendner et al. 2020); and as active information storage (Lizier et al. 2012; Wibral et al. 2014). These measures answer the question of *how much* temporal dependence there is. They do not say *how* the information about the present is distributed across past time points: whether two past samples carry the same information, different information, or information that is available only when both are known.

Partial information decomposition (PID) was designed for exactly this kind of question in multivariate systems (Williams & Beer 2010). Given two source variables and a target, it splits their joint mutual information into a redundant part, two unique parts and a synergistic part. PID and its extension to dynamics, integrated information decomposition (Mediano et al. 2025), have been applied to interactions between brain regions (Luppi et al. 2024). In those applications the past of a process usually enters as a single source next to other processes (Lizier et al. 2013; Wibral et al. 2017; Faes et al. 2016). Here we ask what is obtained when the decomposition is turned on a single signal, with two of its own past samples as sources and its present as target, and when the two lags are varied systematically. We call this temporal PID (tPID). The closest precedent we are aware of used two lagged histories of a binary precipitation series as sources for its current state (Goodwell & Kumar 2019); to our knowledge the lag-pair map, its closed-form relation to the autocorrelation function, and its application to neural data have not been described.

Such a construction raises an obvious concern. Any single signal with temporal structure is autocorrelated, and it is not clear in advance whether “temporal synergy” or “temporal redundancy” are anything more than autocorrelation in a different unit. The concern is sharpened by the observation that the sum of all atoms is a mutual information between past and present, which falls as entropy rate rises, so that any condition with lower signal complexity will show larger atoms across the board (Liardi et al. 2025). A second concern is statistical. Information estimates are biased upwards in finite samples (Panzeri et al. 2007; Paninski 2003), the bias depends on the smoothness of the signal, and smoothness is precisely what differs between brain states.

This paper addresses both concerns. Section 2 defines tPID and states three propositions that determine what its atoms can and cannot mean, together with an inference protocol. Section 3 uses processes with known ground truth to build intuition and to establish which estimator is valid for which kind of process. Section 4 positions tPID against autocorrelation, entropy rate and Lempel–Ziv complexity, spectral slope and band power, formally and in simulated families. Section 5 applies the full protocol to overnight sleep EEG. The outcome is deliberately two-sided: tPID gives a lag-resolved description that scalar metrics do not expose, and, with a Gaussian estimator, it contains no information beyond the power spectrum and did not improve the discrimination of sleep stages.

## 2. Temporal PID

### 2.1 Definition

Let $X$ be a stationary process and let $0 < \ell_1 < \ell_2$ be two lags in samples. We take the two past samples $S_1 = X_{t-\ell_1}$ (the near lag) and $S_2 = X_{t-\ell_2}$ (the far lag) as sources and the present sample $T = X_t$ as target (Fig. 1a). Write $I_1 = I(S_1;T)$, $I_2 = I(S_2;T)$ and $I_{12} = I(S_1,S_2;T)$. A partial information decomposition assigns four atoms, redundancy $R$, unique information of the near and far lag $U_1$ and $U_2$, and synergy $S$, such that

$$
I_1 = R + U_1,\qquad I_2 = R + U_2,\qquad I_{12} = R + U_1 + U_2 + S . \tag{1}
$$

These three equations leave one degree of freedom, which is fixed by a definition of redundancy. Unless stated otherwise we use the minimum-mutual-information (MMI) redundancy (Barrett 2015),

$$
R = \min(I_1, I_2),\qquad U_1 = I_1 - R,\qquad U_2 = I_2 - R,\qquad S = I_{12} - \max(I_1, I_2), \tag{2}
$$

so that all atoms are functions of three mutual informations. For jointly Gaussian variables with a scalar target, MMI coincides with several other proposed decompositions (Barrett 2015). Two properties of Eq. (2) should be kept in mind: redundancy is the pairwise information at the less informative lag, a one-lag quantity; and one of the two unique atoms is always exactly zero. Repeating the decomposition for all pairs of a set of lags gives a *lag-pair map* of each atom (Fig. 1c). Under stationarity the joint distribution of $(X_{t-\ell_2}, X_{t-\ell_1}, X_t)$ does not depend on $t$, and its three pairwise marginals are the bivariate laws of the process at lags $\ell_1$, $\ell_2$ and $\ell_2-\ell_1$.

![Figure 1]({{artifact:78480811-82b5-488b-b36a-c6cf2f9c6d24}})

**Figure 1.** **Temporal PID.** (a) Two past samples of a signal, at a near lag $\ell_1$ and a far lag $\ell_2$, are the sources; its present sample is the target. (b) The information the two sources carry about the target is split into redundancy $R$, unique information $U_1$ and $U_2$, and synergy $S$ (values for the lag pair marked in c). (c) Repeating the decomposition over all lag pairs gives a lag-pair map of each quantity. Example: Gaussian autoregressive process of order 2 with an oscillation period of 20 samples and pole modulus 0.95; closed-form values (Proposition 2).

### 2.2 First-order Markov processes have no temporal synergy

**Proposition 1.** Let $X$ be a first-order Markov process. For every pair of lags $0<\ell_1<\ell_2$ and every decomposition with non-negative atoms that satisfies Eq. (1), $S = 0$ and $U_2 = 0$. Consequently $I_{12} = I_1$, $R = I_2$ and $U_1 = I_1 - I_2$.

*Proof.* The Markov property gives the chain $S_2 \to S_1 \to T$, hence $I(T;S_2\mid S_1) = 0$. From Eq. (1), $I(T;S_2\mid S_1) = I_{12} - I_1 = U_2 + S$. Two non-negative numbers that sum to zero are both zero. The remaining atoms follow from $I_2 = R + U_2$ and $I_1 = R + U_1$. ∎

This is the temporal instance of the result that Markov chains carry no synergistic information (Rosas et al. 2016). It has three consequences. All atoms of a first-order Markov process are fixed by its pairwise auto-mutual-information function $\ell \mapsto I(X_t; X_{t-\ell})$. Non-zero synergy at a lag pair is evidence that the near sample does not screen off the far one, that is, of memory beyond first order between those lags. And a deterministic first-order map such as the logistic map has zero temporal synergy at the level of its continuous state, so any synergy measured after coarse discretisation belongs to the discretised sequence (Section 2.5). We confirmed the proposition numerically on exact distributions and long simulations (largest synergy $<10^{-15}$ bits for exact distributions of a noisy copy process and a random four-state chain, and $<10^{-13}$ bits for the Gaussian closed form of first-order autoregressive processes).

### 2.3 Gaussian processes: atoms are functions of the autocorrelation function

**Proposition 2.** Let $X$ be a stationary Gaussian process with autocorrelation function $\rho$, and let $r_1 = \rho(\ell_1)$, $r_2 = \rho(\ell_2)$, $r_{12} = \rho(\ell_2-\ell_1)$. Then, in bits,

$$
\begin{aligned}
I_1 &= -\tfrac12\log_2(1-r_1^2),\qquad I_2 = -\tfrac12\log_2(1-r_2^2),\\
I_{12} &= -\tfrac12\log_2(1-Q),\qquad Q = \frac{r_1^2 + r_2^2 - 2 r_1 r_2 r_{12}}{1-r_{12}^2}.
\end{aligned} \tag{3}
$$

Under the MMI decomposition, if $I_1 \ge I_2$ then $R = I_2$, $U_1 = I_1 - I_2$, $U_2 = 0$ and

$$
S = I(T;S_2\mid S_1) = -\tfrac12\log_2(1-p^2),\qquad p = \frac{r_2 - r_1 r_{12}}{\sqrt{(1-r_1^2)(1-r_{12}^2)}}, \tag{4}
$$

where $p$ is the partial correlation of the present and the far sample given the near sample. If $I_2 > I_1$ the roles of the two lags are exchanged.

*Proof.* The expressions in Eq. (3) are the standard Gaussian mutual informations; $Q$ is the squared multiple correlation of $T$ on $(S_1,S_2)$. Expanding $(1-r_1^2)(1-r_{12}^2) - (r_2 - r_1 r_{12})^2 = (1-r_{12}^2)(1-Q)$ gives $1-Q = (1-r_1^2)(1-p^2)$, hence $I_{12} - I_1 = -\tfrac12\log_2(1-p^2)$, which is $I(T;S_2\mid S_1)$. MMI sets $S = I_{12} - \max(I_1,I_2)$. ∎

Every Gaussian atom is thus a closed-form function of the autocorrelation function at the three lags $\ell_1$, $\ell_2$ and $\ell_2-\ell_1$, and therefore of the power spectrum. Gaussian synergy is a generalised partial autocorrelation in bits; for the pair $(1,2)$ with $|\rho(1)|\ge|\rho(2)|$ it is $-\tfrac12\log_2(1-\phi_{22}^2)$ with $\phi_{22}$ the partial autocorrelation at lag 2 (Brockwell & Davis 1991). For a first-order autoregressive process $\rho(\ell)=\phi^{\ell}$, so $r_2 = r_1 r_{12}$, $p = 0$ and $S = 0$, in agreement with Proposition 1. The same holds for any estimator that models the data as Gaussian after a marginal transformation (Section 2.5). It follows that a Gaussian estimate of tPID can never show structure beyond the autocorrelation function. It also follows that synergy is not a function of the autocorrelation at any single lag: Eq. (4) can be large when $r_1 = 0$. Figure 2 shows the autocorrelation function, the partial autocorrelation function and the redundancy and synergy maps side by side for three Gaussian processes.

![Figure 2]({{artifact:79029b95-92dd-407e-87f9-426d9bf4f1df}})

**Figure 2.** **For Gaussian processes the tPID map re-expresses the autocorrelation function.** Autocorrelation and partial autocorrelation functions (left), redundancy map (centre) and synergy map (right) for a first-order autoregressive process (a–c), an autoregressive oscillator of order 2 (d–f) and $1/f$ noise (g–i). Redundancy is the pairwise information at the less informative lag; synergy follows the partial autocorrelation structure and is zero for every lag pair of the first-order process. Closed-form values; lags in samples.

### 2.4 What can be said without choosing a decomposition

**Proposition 3.** For every decomposition satisfying Eq. (1): (i) $I_1 + I_2 - I_{12} = R - S$; (ii) $I(T;S_2\mid S_1) = U_2 + S$ and $I(T;S_1\mid S_2) = U_1 + S$.

*Proof.* Substitute Eq. (1): $(R+U_1)+(R+U_2)-(R+U_1+U_2+S) = R - S$; (ii) follows from the chain rule. ∎

The left-hand side of (i) is the co-information (interaction information) of the triplet (McGill 1954), which for three variables equals its O-information (Rosas et al. 2019): it is positive when redundancy dominates and negative when synergy dominates. Total information $I_{12}$ and co-information are therefore independent of the decomposition, and so is their ratio, which we use as a normalised measure of the balance between redundancy and synergy. For $k>2$ lags no decomposition is needed for the predictive information $I(X_t; X_{t-\ell_1},\dots,X_{t-\ell_k})$, for its increments when a lag is added (zero beyond the Markov order), or for the O-information of the $k+1$ variables (Rosas et al. 2019); for Gaussian processes all are log-determinants of lagged correlation matrices. In the examples below the sign of the O-information depended on the lag set: for an autoregressive oscillator it was $-0.43$ bits for two lags, $+1.26$ for three and $+6.42$ for six, because adjacent lags add redundancy among the sources.

### 2.5 Estimation and inference protocol

**Estimators.** We consider three estimators of $I_1$, $I_2$ and $I_{12}$. (i) *Gaussian copula*: each segment is rank-transformed to normal scores (Ince et al. 2017), the autocorrelation function of the scores is computed, and Eqs. (3)–(2) are evaluated. It is fast, applies to all lag pairs at once and is exact for Gaussian processes, but by Proposition 2 it sees only the rank autocorrelation function. (ii) *Nearest-neighbour (KSG)*: the estimator of Kraskov et al. (Kraskov et al. 2004) on the lagged triplets. It makes no model assumption but is biased for strongly autocorrelated samples and has no finite limit for noise-free deterministic maps. (iii) *Plug-in on symbols*: relative frequencies of the symbols of a discrete process, or of a continuous signal after binning. It is appropriate for genuinely discrete processes; for binned continuous signals it has a discretisation bias that sample size does not remove and a sampling bias that grows with the number of joint states (Panzeri et al. 2007).

**No-dependence floor.** Information estimates do not vanish when the true information is zero, and the residual depends on the smoothness of the signal. For data cut into segments, we estimate this floor by repeating the computation with the two sources replaced by sample-aligned segments recorded far away in time (here at least 10 minutes) under the same condition. No dependence is possible at such offsets, so the result is the estimator's bias for signals with the same marginal smoothness. An atom is interpreted only where it exceeds the floor by a stated factor, and a recording whose floor is far above the analytic expectation contains a component with a stable frequency, typically an artefact.

**Filter attribution.** Band-pass filtering makes neighbouring samples dependent. Passing white noise through the identical pipeline gives the information that the filter alone creates at each lag pair.

**Structure beyond the autocorrelation function.** Such structure can be claimed only with a model-free estimator and a null that preserves the autocorrelation function (Theiler et al. 1992; Schreiber & Schmitz 1996; Schreiber & Schmitz 2000). For rank-based estimators the matched surrogate is a phase-randomised copy of the normal scores; amplitude-adjusted surrogates of the raw signal preserve the raw but not the rank autocorrelation of strongly non-Gaussian signals. Because phase randomisation preserves the circular and not the linear autocorrelation function, a direct comparison of KSG values between data and surrogates rejected too often for highly predictable linear processes. We therefore test the difference between the KSG and the Gaussian-copula estimate, computed on the same series, between data and surrogates.

**Normalisation.** Because all atoms scale with total information, comparisons between conditions use measures that are normalised for it: the synergy fraction $S/(S+R)$, the ratio of co-information to total information, and the null-model normalisation of Liardi et al. 2025, which expresses an atom as its quantile among random Gaussian systems with the same total information.

## 3. Toy examples

We simulated processes whose atoms are known exactly or in closed form (Methods) and estimated their lag-pair maps with the three estimators. Figure 3 compares estimates with ground truth at one lag pair per process.

### 3.1 Discrete processes

A noisy copy process, $x_t = x_{t-1}\oplus b_t$ with flip probability 0.05, is first-order Markov. Its exact atoms at lags $(1,2)$ are $R = 0.547$ bits, $U_1 = 0.167$ bits and $U_2 = S = 0$, as Proposition 1 requires. A noisy exclusive-or process, $x_t = x_{t-1}\oplus x_{t-2}\oplus b_t$, is the opposite case: neither past sample alone is informative and the pair is, so $R = 0$ and $S = 1 - H(0.05) = 0.714$ bits; the plug-in estimate was 0.713 bits. Two details matter for anyone reproducing such examples. Without the noise term the recurrence falls onto a period-3 orbit that visits three of the four source states, which yields $R = 0.252$ and $S = 0.667$ bits, values that describe the orbit and not an exclusive-or. And the process does have pairwise information, at lag 3 (0.547 bits), because $x_t = x_{t-3}\oplus b_t\oplus b_{t-1}$. A process that copies lag 1 with probability 0.6 and applies an exclusive-or to lags 5 and 6 with probability 0.3 shows the two kinds of structure at different places of the same map: redundancy is largest at lags $(1,2)$ (0.098 bits) and synergy at $(5,6)$ (0.040 bits), with smaller synergy at neighbouring pairs such as $(5,7)$ (0.031 bits).

### 3.2 Gaussian processes

For first-order autoregressive processes the simulated redundancy lay on the line $-\tfrac12\log_2(1-\rho(\ell_2)^2)$ and total information on $-\tfrac12\log_2(1-\rho(\ell_1)^2)$, within a factor of 1.04 wherever the true value exceeded $10^{-3}$ bits, and estimated synergy never exceeded $3\times10^{-4}$ bits (Supplementary Fig. S1). An autoregressive oscillator of order 2 (period 20 samples, pole modulus 0.95) has its largest synergy at lags $(1,2)$, $S = 1.215$ bits, the value given by Eq. (4) with the lag-2 partial autocorrelation $-0.9025$. The Gaussian-copula and KSG estimators recovered it (1.18 and 1.19 bits; 20 realisations of 10,000 samples); four-bin plug-in returned 0.06 bits.

![Figure 3]({{artifact:78624114-0ce9-49c7-a408-6bb003903666}})

**Figure 3.** **Each estimator recovers the known atoms only within its domain.** Synergy (a) and redundancy (b) at the stated lag pair for ten process–pair combinations: ground truth (bars) and estimates from the Gaussian-copula estimator, the nearest-neighbour (KSG) estimator and the plug-in estimator on symbols (binary processes) or on four equal-occupancy bins (continuous processes). Mean and SD over 20 realisations of 10,000 samples. KSG is not defined for the binary processes.

### 3.3 Oscillations: where the synergy comes from

A sinusoid in noise was the example that first suggested that temporal synergy might be independent of autocorrelation, because synergy can be large at lags where the autocorrelation is zero. The closed form shows what is and is not true about this (Fig. 4). For the Gaussian model of $x_t = \sin(2\pi t/T) + \eta_t$ the autocorrelation function is $\rho(\ell) = a\cos(2\pi\ell/T)$ with $a$ set by the signal-to-noise ratio. Two noisy samples of a sinusoid that are not half a period apart determine its amplitude and phase, so $I_{12}$ is large for almost every lag pair, while each single lag carries at most $-\tfrac12\log_2(1-a^2)$. Synergy is the gap between the two. Four consequences follow. The atoms depend on the lags only through squared cosines, so the map repeats with period $T/2$ in each lag, twice as fast as the autocorrelation function. Synergy peaks where the two lags sit symmetrically about a quarter period, so that neither single-lag correlation is large and the sources are far from collinear (maximum 1.02 bits for $T=20$ and noise SD 0.2). It vanishes at degenerate pairs: when the lags differ by a multiple of $T/2$ the sources are collinear, and at a quarter-period/half-period pair the near sample adds nothing. Finally, its size is set by the noise level: at a pair with uncorrelated sources synergy was 2.57, 0.81 and 0.06 bits for noise SD 0.05, 0.2 and 0.8. For a noisy oscillation the synergy atom therefore measures the signal-to-noise ratio, and all of it is determined by the autocorrelation function. The statement that survives is the one of Section 2: synergy is not a function of the autocorrelation at any single lag, but for Gaussian processes it is a function of the autocorrelation function.

The sinusoid also illustrates a limit of Gaussian estimators. A phase-coherent sinusoid is not a Gaussian process: at a quarter period the linear correlation is zero but the past sample determines the magnitude of the present one, and the exact pairwise information is 0.42 bits. KSG recovered this value (0.42 bits) and the Gaussian-copula estimator returned zero; for synergy at lags $(3,6)$ the exact, KSG and Gaussian-copula values were 0.78, 0.79 and 0.34 bits (Fig. 3, Supplementary Fig. S3).

![Figure 4]({{artifact:8355d3b3-5475-44dc-ba36-5c08ea7fbcb8}})

**Figure 4.** **In oscillatory processes synergy follows from the autocorrelation function.** Noisy sinusoid under its Gaussian model (a–c) and Gaussian autoregressive oscillator of order 2 (d–f), both with period $T=20$ samples. (a, d) Autocorrelation function. (b, e) Pairwise informations, total information, redundancy and synergy along the lag pairs $(\tau, 2\tau)$: closed form (lines) and simulation (points). (c, f) Synergy map; the dotted line marks the pairs shown in b and e. Atoms repeat with period $T/2$ in each lag.

### 3.4 Synergy without autocorrelation requires a model-free estimator

To have a continuous process with genuine temporal synergy and no autocorrelation at any lag, we let the sign pattern of the two preceding samples gate the variance of the present one: $x_t = g_t\varepsilon_t$ with $\varepsilon_t$ standard normal and $g_t = 0.5$ if $x_{t-1}$ and $x_{t-2}$ have the same sign and $g_t = 2$ otherwise. Its exact synergy is 0.366 bits at lags $(1,2)$ and 0.140 bits at $(1,3)$, and zero elsewhere. The Gaussian-copula estimator returned 0.000 bits, KSG 0.333 bits, and four-bin plug-in 0.210 bits (Fig. 3; maps in Supplementary Fig. S2). Tested against 39 phase-randomised surrogates with the difference statistic of Section 2.5, synergy exceeded all surrogates in 10 of 10 realisations at the two generating lag pairs and in none at three other pairs; the linear autoregressive processes exceeded their surrogates in at most 1 of 10 realisations at any lag pair, as expected by chance. With the direct comparison of KSG values, by contrast, the autoregressive oscillator exceeded its surrogates in 9 of 10 realisations, which is a false positive.

### 3.5 Estimator bias, and a cautionary example

Three properties of the estimators determine how they can be used (Supplementary Fig. S4). The binned plug-in estimator keeps a discretisation bias at any sample size: for the autoregressive oscillator with true synergy 1.215 bits, four bins converged to 0.055 bits. Binning also creates synergy where there is none. For first-order autoregressive processes four bins returned 0.017 to 0.045 bits of synergy, and for the logistic map, which is first-order Markov, between 0.09 and 0.18 bits at every resolution from 2 to 64 bins. The Gaussian-copula and KSG estimators are consistent but biased downwards for short, strongly structured series: for the same oscillator the bias of synergy was $-0.61$, $-0.25$ and $-0.04$ bits at 250, 1,000 and 8,000 samples for the Gaussian copula and $-0.80$, $-0.34$ and $-0.03$ bits for KSG. KSG on noise-free deterministic maps did not converge.

The upward sampling bias deserves a concrete example, because it produced a spurious result in our own first analysis of sleep EEG. In that analysis each 30-s window was binned into six levels, and the sources were the windows 0.5 to 5 minutes earlier, aligned sample by sample with the target window. This gave larger atoms in deep sleep than in wakefulness by a factor of about four, and a synergy-to-redundancy ratio near five in every stage. Both are properties of the estimator. With three mutually independent first-order autoregressive series as sources and target, six bins and 7,680 samples, the plug-in estimator returned $R = 0.025$ and $S = 0.096$ bits for an autoregressive coefficient of 0.99, where the true values are zero, and the values grew with the smoothness of the series (Supplementary Fig. S5); the Gaussian-copula floor for the same series was 0.004 bits for both atoms. On the EEG, the no-dependence floor of Section 2.5 reproduced a median of 90 to 113% of the observed redundancy and 92 to 105% of the observed synergy across stages, and by itself gave a ratio of deep sleep to wakefulness of 3.8 for redundancy and 3.9 for synergy (observed: 4.2 and 4.3; C3, first 5 hours, 10 participants, 8 with both stages). Smoother signals have fewer effective samples, hence more bias; with 216 joint states the first-order bias of the joint information is seven times that of each pairwise information, which puts the ratio of spurious synergy to spurious redundancy near six for independent samples. Shortening the windows to 1 s made the apparent effects larger, because the bias grew to 0.6 to 0.8 bits. The lesson is general: a stage difference in an information estimate is evidence about temporal structure only where the estimate is well above a no-dependence floor measured under the same conditions.

## 4. Relation to established metrics

### 4.1 Formal relations

**Total information, entropy rate and Lempel–Ziv complexity.** Two lags are a subset of the past, so $I_{12}$ is a two-lag truncation of active information storage (Lizier et al. 2012; Wibral et al. 2014) and is bounded by the information that the whole past carries about the present, which is the entropy of the present minus the entropy rate (Cover & Thomas 2005; von Wegner 2018). For a Gaussian process this bound is $\tfrac12\log_2(\sigma_X^2/\sigma_\varepsilon^2)$ with $\sigma_\varepsilon^2$ the innovation variance. Conditions with lower entropy rate, as indexed by Lempel–Ziv complexity (Lempel & Ziv 1976; Amigó et al. 2004), therefore have larger total information and, in general, larger atoms. This is why raw atoms should not be compared between conditions without normalisation (Liardi et al. 2025).

**Autocorrelation and intrinsic timescales.** By Proposition 2, for Gaussian data each atom is a function of $\rho(\ell_1)$, $\rho(\ell_2)$ and $\rho(\ell_2-\ell_1)$. A single-exponential autocorrelation function, the model behind most estimates of intrinsic neural timescales (Murray et al. 2014; Zeraati et al. 2022), gives $S = U_2 = 0$ for all lag pairs: one timescale determines the entire map. The synergy map is the two-lag analogue of the partial autocorrelation function (Brockwell & Davis 1991) and of the partial auto-information (von Wegner 2018).

**Spectral slope and band power.** The power spectrum is the Fourier transform of the autocorrelation function, so the Gaussian tPID map, the aperiodic exponent (Donoghue et al. 2020; Lendner et al. 2020) and the band powers used in sleep staging (Berry et al. 2017; Prerau et al. 2017) are re-expressions of the same second-order statistics. Lempel–Ziv complexity is itself closely tied to spectral content (Aboy et al. 2006; Medel et al. 2023; Mediano et al. 2021).

### 4.2 Simulated families

Across first-order autoregressive processes with coefficients from 0.1 to 0.99, every standard metric moved (Lempel–Ziv complexity from 1.02 to 0.22, the aperiodic exponent from 0.03 to 1.97) while synergy stayed below $3\times10^{-4}$ bits (Fig. 5a). Conversely, second-order autoregressive processes can be matched to a first-order reference on one scalar metric and still differ in the balance between synergy and redundancy: the synergy fraction $S/(S+R)$ at lags $(1,2)$ ranged from 0 to 0.64 with lag-1 autocorrelation held fixed, from 0 to 0.58 with linear predictive information (equivalently, Gaussian entropy rate) held fixed, from 0 to 0.20 with the $1/e$ autocorrelation time held fixed, and from 0 to 0.36 with Lempel–Ziv complexity held fixed (Fig. 5b). No single scalar summary of temporal dependence fixes the lag-pair structure. The structure is not, however, a selective marker of any one spectral feature. With an oscillation added to $1/f^{\beta}$ noise, the synergy fraction at lags $(5,10)$ rose from 0.04 to 0.99 as the oscillatory share of power went from 0 to 0.6 at fixed exponent, and at fixed oscillatory power it also changed with the exponent (0.17, 0.003 and 0.30 at lags $(1,2)$ for $\beta$ = 0.5, 1.5 and 2.5; Supplementary Fig. S6).

![Figure 5]({{artifact:d415de83-f363-4871-9371-dd01436d78ef}})

**Figure 5.** **Scalar metrics do not fix the balance between synergy and redundancy.** (a) First-order autoregressive processes: autocorrelation time, Lempel–Ziv complexity, aperiodic exponent and linear predictive information all change with the autoregressive coefficient, while synergy at lags $(1,2)$ stays at zero. (b) Second-order autoregressive processes matched to a first-order reference (coefficient 0.9) on one metric at a time (grey, relative to the reference) differ in synergy fraction $S/(S+R)$ at lags $(1,2)$ (orange; closed form and simulation). 20 realisations of 15,000 samples per process.

### 4.3 Beyond the spectrum

To separate what is in the spectrum from what is not, we paired each of seven processes with a surrogate that has the same spectrum (Fig. 6). Band powers and the aperiodic exponent did not differ between data and surrogate for any process (smallest corrected $p = 0.09$). The Gaussian-copula tPID cannot differ by construction; it was identical to within $10^{-12}$ bits when evaluated on the circular autocorrelation function that phase randomisation preserves, and the small differences in Fig. 6 are the estimator mismatch discussed in Section 2.5. Lempel–Ziv complexity differed for the chaotic maps (Hénon map: 0.58 against 0.93 for the surrogate) but not for the variance-gated process (1.024 against 1.025). KSG tPID differed for every nonlinear process, including the variance-gated one (total information 0.334 against $-0.002$ bits; synergy 0.323 against $-0.007$ bits), and did not differ for a statically transformed linear process (2.821 against 2.819 bits). Structure beyond the spectrum is thus visible to tPID only through a model-free estimator, and in that setting it localises the dependence to specific lag pairs, including a case that Lempel–Ziv complexity does not detect.

![Figure 6]({{artifact:fdac9af9-b253-4737-955f-dcdef31ff154}})

**Figure 6.** **Only a model-free estimator separates a process from its spectrum-matched surrogate.** Standardised paired difference (Cohen's $d_z$) between each process and its phase-randomised surrogate, for spectral and autocorrelation metrics and Gaussian-copula tPID (above the line) and for Lempel–Ziv complexity and KSG tPID (below). Asterisks: Holm-corrected $p<0.05$ within process (paired Wilcoxon tests, 20 realisations). Differences of the Gaussian-copula rows reflect estimator mismatch between linear and circular autocorrelation, not structure.

## 5. Sleep EEG

We applied the protocol to overnight polysomnography from 10 participants of the Bitbrain Open Access Sleep dataset (López-Larraz et al. 2025), using six EEG derivations and the consensus sleep stages of three human scorers (Methods). Temporal PID was computed with the Gaussian-copula estimator inside each scored 30-s epoch, for lags of 1 to 128 samples in octave steps (3.9 to 500 ms; 28 lag pairs). Lags of 1 and 2 s were computed as a negative control. Group statistics use participants as the unit; C3 is the primary channel.

### 5.1 Screening, floor and filter

The no-dependence floor served first as an artefact detector. Before screening it reached 0.98 bits in some recordings, against a few thousandths of a bit in clean ones. The causes were a 1-Hz calibration square wave that replaced the EEG on one channel for the last 2.7 hours of one recording, a device-related spectral line near 27 Hz, and combs of aliased mains harmonics. An epoch-level screen for non-EEG signal, amplitude and persistent narrow spectral lines kept 49,031 of 55,734 epoch-channels (88.0%) and brought the floor of every participant, channel and stage below 0.03 bits (median 0.004 bits; Supplementary Fig. S7). No recording was excluded as a whole. Screening did not create the effects reported below: no test was significant with opposite signs in screened and unscreened data.

With the floor defined, total information exceeded five times the floor at all 28 primary lag pairs, redundancy at 21 and synergy at 18; both did so at 15 pairs, which we call interpretable for measures of their balance (Fig. 7). Redundancy was at the floor whenever the far lag was 250 ms, where the autocorrelation function is close to zero. At the control lags nothing but the trivially short near lag exceeded the floor: for pairs made of lags of 250 ms or more, total information was 1.00 to 1.26 times the floor. Temporal dependence that this estimator can resolve in scalp EEG is thus confined to lags below about half a second.

Lags of 4 and 8 ms were dominated by the filter. White noise passed through the same 0.5–60 Hz pipeline yielded 1.16 bits of total information and 0.58 bits of synergy at the $(4,8)$ ms pair, which is 25 to 56% of the EEG total and 64 to 101% of the EEG synergy there, depending on stage; at longer adjacent pairs the filter accounted for less than 8% of the total (Supplementary Fig. S8). We report these two lags but do not interpret them.

![Figure 7]({{artifact:2be26b52-4d63-43f6-8ab4-0055722e7374}})

**Figure 7.** **Which lag pairs carry interpretable information in sleep EEG.** Ratio of each quantity to its no-dependence floor (median over participants, then minimum over the five stages; C3) for total information (a), redundancy (b) and synergy (c). Columns to the right of the gap are the negative-control lags of 1 and 2 s. Redundancy is at the floor when the far lag is 250 ms; nothing exceeds the floor at pairs made of lags of 250 ms or more.

### 5.2 Total information mirrors signal complexity

Total information and the raw atoms differed strongly between stages (Fig. 8). Total information was higher in N3 than in wakefulness at all 28 lag pairs in 9 of 9 participants, and the omnibus test across stages was significant after correction at 28 of 28 pairs (Friedman tests, $n = 8$ participants with all five stages). The predictive information of the eight primary lags had medians of 2.37 bits in wakefulness, 2.69 in N1, 3.74 in N2, 4.75 in N3 and 3.59 in REM sleep.

As expected from Section 4, this is the inverse of signal complexity (Fig. 9). Within participants, across epochs, the Spearman correlation between predictive information and Lempel–Ziv complexity had a median of $-0.94$ (range $-0.98$ to $-0.89$; $n=10$), and $-0.75$ within stage. The raw atoms followed total information at most lag pairs (median within-participant correlation with total: 0.97 for redundancy at $(4,8)$ ms, 0.98 for unique information at $(16,62)$ ms, 0.85 for synergy at $(8,31)$ ms). Stage differences of raw atoms therefore restate that deep sleep is more predictable. One caveat applies even to this simple result: stage differences were also “significant” at control lags where nothing exceeded the floor (total information differed in 8 of 10 stage contrasts at $(1000, 2000)$ ms), because the floor itself was five times larger in N3 than in wakefulness (0.015 against 0.003 bits; medians over participants and channels). A stage difference is evidence about temporal structure only where the atom is well above the floor.

![Figure 8]({{artifact:dfc8bbb3-9a82-4360-8782-afc3a3475b20}})

**Figure 8.** **Total information and raw atoms by sleep stage.** Total information (a), redundancy (b), unique information of the near lag (c) and synergy (d) along adjacent lag pairs (C3; median and interquartile range over participants; $n = 8$ to 10 per stage). The $(4, 8)$ ms pair is dominated by the band-pass filter.

![Figure 9]({{artifact:451041bd-350c-41ce-b371-5f8abf1c6e6e}})

**Figure 9.** **Total temporal information is the mirror image of Lempel–Ziv complexity.** (a) Predictive information of eight lags against normalised Lempel–Ziv complexity; one point per participant and stage, lines join the stages of a participant. (b) Within-participant Spearman correlation of each raw atom with total information along adjacent lag pairs (median and range over participants; C3, $n = 10$).

### 5.3 The balance between synergy and redundancy separates stages lag-specifically

Measures normalised for total information still separated stages, and the answer depended on the lag pair (Fig. 10). On the 15 interpretable lag pairs the synergy fraction $S/(S+R)$ was lower in N3 than in wakefulness at every pair (rank-biserial correlation $+0.29$ to $+1.00$; $n = 9$), significantly so after correction at 8 of 15. At $(16, 62)$ ms, for example, its median was 0.26 in wakefulness and 0.10 in N3 (9 of 9 participants). On pairs where both atoms can be estimated, N3 is more redundancy-dominated than wakefulness: in deep sleep the far sample mostly repeats what the near one says.

At pairs whose far lag is 250 ms the pattern reversed, with $S/(S+R)$ of 0.81 to 0.91 in N3 against 0.28 to 0.55 in wakefulness (9 of 9 participants at each of the six pairs). This must be read with care. Redundancy is at the floor there, because the autocorrelation function crosses zero near a quarter period of the roughly 1-Hz slow oscillation, while synergy is real: the far sample is uninformative alone and informative once the near one is known, exactly the quarter-period configuration of the oscillator in Fig. 4. The value of the ratio is limited by the floor of redundancy, and the position of the band depends on the high-pass edge: with a 1-Hz edge it moved from a far lag of 250 ms to 125 ms, and the sign of the N3–wake contrast was preserved at only 16 of 28 lag pairs (28 of 28 with a 45-Hz low-pass, 25 of 28 with a 100-Hz low-pass). It is a description of the slow oscillation in information terms, and it is specific to the analysed band.

The normalisations fell into two families. Measures of the balance between redundancy and synergy agreed with each other: among contrasts significant for both measures, the direction agreed in 103 of 105 for $S/(S+R)$ and the ratio of co-information to total information, and in 89 of 93 for $S/(S+R)$ and the null-model quantile of redundancy. Measures of synergy relative to total information (the share $S/I_{12}$ and the null-model quantile of synergy) agreed with each other but not with the first family, because they also change when unique information changes. Since the ratio of co-information to total information does not depend on the decomposition (Proposition 3), the main conclusion does not rest on the choice of MMI. Of the 258 significant stage contrasts of total information on C3, 214 to 242 were significant with the same sign in each of the other five channels and none with the opposite sign; for the synergy fraction the two far-lag columns replicated in all channels, while the block of shorter lags differed between frontal and occipital derivations (Supplementary Figs. S9 and S10).

![Figure 10]({{artifact:6d0b8baa-dfd6-4b2f-bcf7-1d1f538246da}})

**Figure 10.** **Normalised measures separate N3 from wakefulness in a lag-specific way.** N3 minus wakefulness (matched-pairs rank-biserial correlation; C3, $n = 9$) for the synergy fraction (a), the ratio of co-information to total information (b), and the null-model quantiles of synergy (c) and redundancy (d). Dots mark $q < 0.05$. Positive co-information means redundancy dominates, so panels a and b have opposite signs for the same effect. At a far lag of 250 ms redundancy is at the floor (Fig. 7).

### 5.4 Structure beyond the rank autocorrelation function

On a declared subsample (C3; 899 epochs, up to 20 per participant and stage; six lag pairs; KSG on 2,000 time points per epoch; 19 surrogates per epoch) we asked whether a model-free estimator sees more than the rank autocorrelation function. With the difference statistic of Section 2.5, the EEG carried more information than phase-randomised surrogates in all 10 participants at each of the five lag pairs from $(8,31)$ to $(125,500)$ ms: the median excess of total information was 0.057 to 0.063 bits (Wilcoxon $p = 0.002$, the minimum for $n = 10$), split into 0.034 to 0.042 bits of redundancy and 0.018 to 0.021 bits of synergy (Fig. 11). Surrogates from fitted autoregressive models gave the same excess. On stationary Gaussian pseudo-data the statistic was calibrated at these five pairs (median $-0.002$ to $+0.003$ bits) and not at $(4,8)$ ms, which we exclude.

Two properties qualify this result. The excess was about the same at every lag pair, so it is small relative to the linear information at short lags (4 to 13% up to $(31,125)$ ms) and carries no lag-specific signature. And part of it is amplitude nonstationarity: a Gaussian surrogate multiplied by the 2-s amplitude envelope of the epoch showed an excess of 0.019 to 0.025 bits, 35 to 42% of that of the EEG on the same epochs, and across epochs the excess correlated with the variability of the envelope in all participants. Sleep EEG is thus not a stationary Gaussian process within 30-s epochs, but the departure that tPID detects is modest, diffuse across lags, and partly a matter of changing amplitude. These numbers rest on the subsample and should be regarded as provisional.

![Figure 11]({{artifact:afca4475-ed11-4bb0-bdb8-b203bd70c619}})

**Figure 11.** **A model-free estimator finds a small excess over the rank autocorrelation function.** (a) Excess of the non-Gaussian part of the information (KSG minus Gaussian-copula estimate) of the EEG over phase-randomised surrogates, per participant (points) and median (bars), for total information, redundancy and synergy. (b) The same statistic for the EEG, for a Gaussian surrogate multiplied by the amplitude envelope of the epoch, and for a stationary Gaussian surrogate (184 epochs). Subsample: C3, 899 epochs, 10 participants. The test is not calibrated at $(4,8)$ ms.

### 5.5 Comparison with established EEG metrics

For every epoch we computed 11 standard metrics: two autocorrelation times, Lempel–Ziv complexity, the aperiodic exponent, six relative band powers and the linear predictive information of an autoregressive model. Predicted from these metrics in held-out participants, total information had a median cross-validated $R^2$ of 0.99 over the 28 lag pairs, redundancy 0.92, synergy 0.73 and the synergy fraction 0.45 (gradient boosting; C3, 10 participants, 6,728 epochs; Fig. 12). The balance measures were least predictable at long lags ($R^2$ of 0.52 at $(31,125)$ ms and 0.03 at $(125,500)$ ms for the synergy fraction). Since the Gaussian-copula atoms are functions of the spectrum, the unexplained part reflects what these particular scalar summaries of the spectrum leave out, not information beyond it. Consistently, within wakefulness the synergy fraction on the interpretable lag pairs was related to delta-band power in every case (15 of 15 pairs significant across participants, median within-participant $\rho$ from $-0.79$ to $-0.19$; $n = 10$), and the Gaussian-copula synergy fraction agreed with the one computed from the power spectrum (median $\rho = 0.95$; Supplementary Fig. S12).

Temporal PID did not improve the discrimination of sleep stages (Table 1). In five-stage classification with participants left out, the 11 standard metrics reached a mean balanced accuracy of 0.682, the tPID features 0.639, and both together 0.660 (logistic regression). Adding tPID to the standard metrics raised accuracy in 1 of 10 participants (mean difference $-0.022$, Wilcoxon $p = 0.084$) and did not raise the mean in any of the six channels (Supplementary Fig. S13). The rank autocorrelation values from which the atoms are computed classified at least as well as the atoms (0.671).

**Table 1.** Five-stage classification with one participant left out (C3; mean over 10 participants). Standard metrics: autocorrelation times, Lempel–Ziv complexity, aperiodic exponent, relative band powers, linear predictive information.

| Feature set | Features | Logistic regression: balanced accuracy / macro-F1 | Gradient boosting: balanced accuracy / macro-F1 |
|—|—|—|—|
| Standard metrics | 11 | 0.682 / 0.588 | 0.601 / 0.577 |
| Rank autocorrelation | 29 | 0.671 / 0.586 | 0.624 / 0.580 |
| tPID atoms | 112 | 0.654 / 0.567 | 0.579 / 0.561 |
| tPID normalised measures | 112 | 0.636 / 0.578 | 0.590 / 0.571 |
| tPID, all | 224 | 0.639 / 0.573 | 0.591 / 0.575 |
| Standard + tPID | 235 | 0.660 / 0.580 | 0.593 / 0.574 |
| Standard + rank autocorrelation | 40 | 0.680 / 0.593 | 0.633 / 0.593 |

![Figure 12]({{artifact:bf4aab91-596a-41f1-b5f0-b75d741dfd96}})

**Figure 12.** **Standard metrics predict total information almost fully and the balance between synergy and redundancy only partly.** Cross-validated $R^2$ (participants left out; gradient boosting; median over 10 participants; C3) of six tPID measures predicted from 11 standard EEG metrics, on the lag grid.

### 5.6 What rank normalisation is invariant to

Because the estimator works on ranks within each epoch, it is exactly invariant to strictly monotone, time-invariant amplitude transformations of the epoch (gain, offset, polarity, static nonlinearity) and to nothing else. In simulations on 184 EEG-like autoregressive signals, such transformations changed the atoms by less than $10^{-11}$ in relative terms, whereas a mild gain change within the epoch (a ramp to 1.5 or a 25% sinusoidal modulation) changed total information by a median of 0.5 to 15% and synergy by 1 to 31%. Slow additive drift below about 0.2 Hz was removed by the 0.5-Hz high-pass filter, not by the rank transform (Supplementary Fig. S11). The method is thus insensitive to the amplitude scale of an epoch, not to amplitude changes within it.

## 6. Discussion

We set out to determine whether decomposing the information that two past samples of a signal carry about its present yields something that established measures of temporal dependence do not. The theory, the simulations and the sleep data give a consistent answer.

**What temporal PID is.** For Gaussian data, and for any Gaussian-copula estimate, tPID is the autocorrelation function re-expressed in information units and organised by lag pair: redundancy is the pairwise information at the less informative lag, and synergy is the conditional information that the other lag adds, a partial autocorrelation in bits. First-order Markov dynamics have none of the latter. What the lag-pair map adds to scalar summaries is therefore a statement about the *order and layout of memory*: whether a second past sample merely repeats the first or becomes informative only jointly with it, and at which lags. Processes matched on autocorrelation time, entropy rate or Lempel–Ziv complexity can differ in exactly this respect. In sleep, this description says that deep sleep is redundancy-dominated at short lags and that the slow oscillation leaves a quarter-period signature in which the far sample is uninformative alone and informative jointly.

**What it is not.** It is not a measure of structure beyond the spectrum unless a model-free estimator is used and tested against matched surrogates; in that setting it can localise nonlinear dependence to lag pairs, as in the variance-gated process, but in sleep EEG the excess was small, diffuse and partly due to amplitude nonstationarity. Its total is not a new measure of temporal dependence: it mirrored Lempel–Ziv complexity and was predicted by standard metrics almost perfectly. And it is not, in these data, a source of discriminative features: more than two hundred tPID features did not classify sleep stages better than eleven standard ones. An earlier claim of ours, that temporal synergy is independent of autocorrelation, does not hold in that form; synergy is independent of the autocorrelation at any single lag and, for Gaussian data, fully determined by the autocorrelation function.

**Practical recommendations.** (1) Report a no-dependence floor measured under the same conditions and interpret an atom, and above all a ratio of atoms, only where its terms exceed the floor; the floor depends on the state of the signal and can by itself produce state effects. (2) Do not bin continuous signals: binning biases all atoms, and creates synergy in Markov processes. (3) Choose lags from the physiology and the filter: in scalp EEG, information that the Gaussian-copula estimator can resolve was confined to lags below about 500 ms, and lags of one or two samples reflect the anti-aliasing or band-pass filter. (4) Compare conditions with measures normalised for total information, and prefer the ratio of co-information to total information when independence from the decomposition matters. (5) Claim structure beyond the autocorrelation function only from a model-free estimator, a matched surrogate and a calibrated statistic, and check amplitude nonstationarity as an alternative explanation. (6) State the pass-band with every result on long lags.

**Limitations.** The decomposition used is MMI; total information and co-information are independent of this choice, the individual atoms and $S/(S+R)$ are not, and the null-model normalisation ignores the stationarity constraint of the temporal setting. The Gaussian-copula estimator is biased downwards for short, strongly structured segments and underestimates phase-coherent oscillations. The sleep analysis rests on 10 participants (8 or 9 for some stages after screening) from one dataset; screening removed 28% of C3 epochs, unevenly across participants; epochs were treated as stationary for 30 s; the surrogate analysis used one channel and a subsample of epochs, and its amplitude-envelope control has a 2-s resolution, so faster amplitude modulation such as spindles is not separated from nonlinear dynamics. Classification used one channel at a time and no temporal context; it compares feature sets and is not a sleep stager. Only two lags were decomposed; for more lags we used quantities that need no decomposition.

**Outlook.** Two extensions follow directly. With more than two sources, predictive-information increments and the O-information give a decomposition-free account of memory across many lags. And the same construction applied to pairs of past and pairs of future samples leads to a temporal version of integrated information decomposition (Mediano et al. 2025), in which stationarity imposes symmetries that should reduce the lattice of atoms; we leave this to future work. A natural test of the present framework is a signal class with known higher-order temporal structure, such as bursting or cross-frequency coupled activity, where the lag-pair map of a model-free estimate should differ from that of its surrogates at specific lag pairs.

## 7. Methods

### 7.1 Simulated processes and ground truth

Processes: independent Gaussian noise; binary noisy copy $x_t = x_{t-1}\oplus b_t$ and noisy exclusive-or $x_t = x_{t-1}\oplus x_{t-2}\oplus b_t$ with $b_t\sim\mathrm{Bernoulli}(0.05)$; a hierarchical binary process (copy of lag 1 with probability 0.6, exclusive-or of lags 5 and 6 with probability 0.3, fair coin with probability 0.1); Gaussian autoregressive processes of order 1 (coefficient 0.5, 0.9, 0.99) and order 2 (period 20 samples, pole modulus 0.95; coefficients 1.8070 and $-0.9025$); a noisy sinusoid $\sin(2\pi t/20) + \mathcal{N}(0, 0.2^2)$; the logistic map ($r = 3.9$) and the first coordinate of the Hénon map ($a = 1.4$, $b = 0.3$), noise-free and with additive Gaussian observation noise of 5% of the signal SD; and the variance-gated process of Section 3. Ground truth was obtained from exact stationary block distributions for the binary chains, from Proposition 2 with the theoretical autocorrelation function for the Gaussian processes, by Monte-Carlo integration of the exact mixture density over the 20 phases for the sinusoid, and by numerical integration for the variance-gated process. The noise-free maps have no finite mutual information.

Lag-pair maps used 20 realisations of 10,000 samples. Estimator bias and SD were measured at lags $(1,2)$ over 100 realisations for 250 to 16,000 samples on nine Gaussian processes; the asymptotic binned value was taken from $4\times10^6$ samples. The window-shift design of Section 3.5 was emulated with three mutually independent first-order autoregressive series (six bins; 256 and 7,680 samples; 200 realisations). Nonlinearity tests used 10 realisations of 5,000 samples and 39 surrogates each. The families of Section 4 used 20 realisations of 15,000 samples per member (60 s at a nominal 250 Hz): first-order autoregressive processes with coefficients 0.1 to 0.99; second-order processes matched to the first-order process with coefficient 0.9 on lag-1 autocorrelation, linear predictive information, $1/e$ autocorrelation time or Lempel–Ziv complexity (the last by bisection on simulated series); Gaussian noise with spectrum $(f_k^2+f^2)^{-\beta/2}$, $f_k = 0.002$ cycles per sample, $\beta$ from 0 to 3; the same noise plus a 10-Hz second-order autoregressive oscillation (pole modulus 0.97); and nonlinear processes paired with phase-randomised surrogates of their normal scores (paired Wilcoxon tests over realisations, Holm correction within process). The synergy fraction was computed only where $S + R > 0.01$ bits.

### 7.2 Estimators

Gaussian copula: normal scores $\Phi^{-1}((r-0.5)/N)$ of the ranks $r$ within a segment of $N$ samples (Ince et al. 2017); biased sample autocorrelation of the scores; Eqs. (3) and (2). KSG: algorithm 1 of Kraskov et al. 2004 with $k = 4$ and the maximum norm, on normal scores, without a Theiler window. Plug-in: relative frequencies on the symbols of binary processes or on equal-occupancy bins of continuous ones, with and without the Miller–Madow correction. Null-model normalisation: the quantile of the observed atom among 20,000 random Gaussian systems with two sources, one target and the same total information, following the procedure of Liardi et al. 2025, which we re-implemented. Standard metrics: lag at which the autocorrelation function first falls below $1/e$; autocorrelation integrated to its first zero crossing; normalised Lempel–Ziv complexity (LZ76) of the median-binarised series (Lempel & Ziv 1976; Kaspar & Schuster 1987); aperiodic exponent (fixed mode, 1–45 Hz, Welch spectrum with 4-s segments) (Donoghue et al. 2020); relative power in the delta (0.5–4 Hz), theta (4–8), alpha (8–13), sigma (11–16), beta (16–30) and gamma (30–45) bands; and the linear predictive information of an autoregressive model with order chosen by the Bayesian information criterion.

### 7.3 Sleep data and preprocessing

Overnight polysomnography from 10 participants (sub-1 to sub-10) of the Bitbrain Open Access Sleep dataset, OpenNeuro ds005555 (López-Larraz et al. 2025); recordings of 3.4 to 8.9 h at 256 Hz. Six EEG derivations were analysed (F3, F4, C3, C4, O1, O2). Stages (wake, N1, N2, N3, REM) were the majority vote of three human scorers in 30-s epochs, as provided with the dataset (9,289 scored epochs; 409 to 1,070 per participant). Each channel was band-pass filtered at 0.5–60 Hz (fourth-order Butterworth, forward and backward) and notch filtered at 50 and 60 Hz, and cut into the scored epochs (7,680 samples). Files were read with MNE-Python (Gramfort et al. 2013).

Screening was applied per epoch and channel in this order. (1) Non-EEG signal: more than 50% of raw samples at the two most frequent values, or SD below 1 $\mu$V. (2) Amplitude: peak-to-peak amplitude of the filtered epoch above 500 $\mu$V. (3) Narrow spectral lines: a periodogram bin (2–58 Hz) was a line if it exceeded 20 times the median of the bins within $\pm1$ Hz; a line frequency was persistent for a recording and channel if it was a line in more than 5% of epochs; an epoch was rejected if the power of persistent lines in excess of the local median exceeded 1% of its power between 0.5 and 62 Hz. (4) No-dependence floor: an epoch was rejected if the mean squared sample-aligned correlation between its normal scores and those of kept epochs at least 10 minutes away exceeded 0.02 (no epoch was rejected by this rule after rules 1 to 3). Rules 1 to 3 removed 398, 2,253 and 4,052 epoch-channels. Cells of participant, channel and stage with fewer than five kept epochs were not analysed. On C3, 6,728 of 9,289 epochs were kept, and the number of participants per stage was 10 (wake), 8 (N1), 10 (N2), 9 (N3) and 9 (REM).

### 7.4 Sleep analysis

Temporal PID was computed per epoch from the autocorrelation function of the normal scores for lags of 1, 2, 4, 8, 16, 32, 64 and 128 samples; lags of 256 and 512 samples were the negative control. The no-dependence floor used two other kept epochs of the same stage, each at least 20 epochs away from the target and from each other, averaged over five random draws; a lag pair was called interpretable for an atom when the ratio of the stage mean of the atom to the stage mean of its floor, taken as the median over participants, was at least 5 in every stage. Filter attribution used 400 epochs of white Gaussian noise passed through the identical pipeline, and the analysis was repeated on C3 with pass-bands of 0.5–45, 0.5–100 and 1–60 Hz.

The value of a participant in a stage was the mean over that participant's kept epochs. Stage effects were tested per channel, measure and lag pair with a Friedman test over the five stages and two-sided Wilcoxon signed-rank tests for the ten pairs of stages, with Benjamini–Hochberg correction within channel across lag pairs and measures (and contrasts). Effect sizes are matched-pairs rank-biserial correlations. Channels were analysed separately and never pooled. Relations between measures across epochs were computed within participant and summarised across participants.

For the surrogate analysis, up to 20 kept C3 epochs per participant and stage were drawn with a fixed seed (899 epochs). For six lag pairs, $(1,2)$, $(2,8)$, $(4,16)$, $(8,32)$, $(16,64)$ and $(32,128)$ samples, KSG informations were computed on the normal scores at 2,000 randomly chosen time points, for the epoch and for 19 surrogates of each of two kinds: phase-randomised normal scores, and realisations of an autoregressive model fitted to the normal scores (order by the Bayesian information criterion, at most 30). The statistic was the difference between the KSG and the Gaussian-copula estimate, compared between the epoch and the mean of its surrogates; participant means were tested against zero (Wilcoxon signed-rank). Calibration was checked on 184 epochs by treating one surrogate as data, and the contribution of amplitude nonstationarity by multiplying that surrogate by the amplitude envelope of the epoch (root mean square of the normal scores in 2-s windows with 50% overlap).

Each tPID measure was predicted from the 11 standard metrics with ridge regression and with histogram gradient boosting, leaving one participant out; $R^2$ was computed on the held-out participant. Five-stage classification used multinomial logistic regression and histogram gradient boosting (class-balanced), leaving one participant out, with imputation and standardisation fitted on the training participants only; balanced accuracy and macro-averaged F1 per held-out participant were compared between feature sets with Wilcoxon signed-rank tests. Invariance simulations used autoregressive models fitted to 184 kept C3 epochs.

### 7.5 Code and data availability

Analyses used Python 3.11 with NumPy, SciPy, pandas, MNE-Python, scikit-learn, specparam and antropy, and the `tpid` package written for this study (closed-form Gaussian atoms, KSG and plug-in estimators, surrogates, no-dependence floor, null-model normalisation, standard metrics; unit tests against analytic ground truth). Scripts are in `scripts/paper/` and result tables in `results/paper_v2/` of the project repository. The sleep data are available from OpenNeuro (ds005555).

## Acknowledgements

We thank Pedro Mediano for comments on an earlier version of this work that shaped the present analyses. [Funding and further acknowledgements to be completed.]

## References

See `refs.bib` (verified entries; the LaTeX build prints the numbered list).

## Supplementary figures

![Figure S1]({{artifact:e9277940-f51d-4b7b-814a-26ec04c35427}})

**Figure S1.** For first-order autoregressive processes redundancy equals the far-lag and total information the near-lag mutual information $-\tfrac12\log_2(1-\rho^2)$; simulated points lie on the identity line down to the estimator floor (20 realisations of 20,000 samples).

![Figure S2]({{artifact:d591dd37-f639-4a42-a550-4c63a586d9dc}})

**Figure S2.** Estimated synergy maps against ground truth for the hierarchical binary process (plug-in), the variance-gated process and the noisy sinusoid (KSG) and the autoregressive oscillator (Gaussian copula).

![Figure S3]({{artifact:adb47221-5753-45c3-96d8-5c031f0b1b1c}})

**Figure S3.** Noisy sinusoid: exact values and estimates along the lag pairs $(\tau, 2\tau)$. The pairwise information at a quarter period is 0.42 bits; KSG follows the exact values and the Gaussian estimators miss the nonlinear part.

![Figure S4]({{artifact:7a461fae-4523-4547-909d-31710ca6a362}})

**Figure S4.** Bias of synergy and total information against sample size at lags $(1,2)$ for Gaussian processes (100 realisations per point). Binned estimators keep a discretisation bias at any sample size; the Gaussian-copula and KSG estimators converge but are biased downwards for short, strongly structured series.

![Figure S5]({{artifact:3176aec3-7c0e-48e3-b1f3-ae92add02bf1}})

**Figure S5.** Estimates when the true value is zero: three mutually independent first-order autoregressive series as sources and target, for the six-bin plug-in estimator and the Gaussian-copula estimator, with 256 (a) and 7,680 (b) samples (200 realisations).

![Figure S6]({{artifact:d0516ac6-1352-49ae-8cd6-9b65fa739fb8}})

**Figure S6.** The Gaussian synergy fraction responds both to oscillatory power at a fixed aperiodic exponent and to the exponent at fixed oscillatory power.

![Figure S7]({{artifact:4a8c2187-20ce-49c0-9f29-45f49736a0cb}})

**Figure S7.** Artefact screening of the sleep recordings: epoch-channels kept and rejected by rule, and the no-dependence floor before and after screening.

![Figure S8]({{artifact:9373eab8-f21d-46ab-8a72-4d34eb972a9a}})

**Figure S8.** Information created by the band-pass filter relative to the EEG, and sensitivity of total information to the low-pass edge (C3).

![Figure S9]({{artifact:86ef7243-5180-4517-88c9-e9b783c48891}})

**Figure S9.** Median synergy fraction $S/(S+R)$ on the lag grid for each sleep stage (C3).

![Figure S10]({{artifact:5bb25572-f1f4-494a-bd03-09b5bbaa1b45}})

**Figure S10.** N3 minus wakefulness of the synergy fraction on the lag grid for each of the six channels.

![Figure S11]({{artifact:76164881-12ba-4394-9b9d-7425e85905ec}})

**Figure S11.** Effect of amplitude transformations, within-epoch gain changes and additive drift on per-epoch Gaussian-copula tPID (184 simulated EEG-like epochs).

![Figure S12]({{artifact:e1caf9c3-80a5-4506-825b-023751c4dd8b}})

**Figure S12.** Within-stage relation between the synergy fraction and delta-band power. In the window-shift binned design of Section 3.5 the relation is reproduced by the no-dependence floor (wakefulness: $\rho = -0.36$ observed, $-0.41$ for the floor); in the present analysis it is tested per participant on interpretable lag pairs.

![Figure S13]({{artifact:fdbc21b4-d7e4-48f3-b4fd-8e4c91ad7d88}})

**Figure S13.** Balanced accuracy of five-stage classification per held-out participant for four feature sets (logistic regression, C3).
