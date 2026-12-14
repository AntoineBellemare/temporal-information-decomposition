# Temporal PhiID on a single signal: assessment of the plan

Scope: the plan to apply integrated information decomposition (PhiID, `phyid`) to one signal through a delay embedding
`x(t), x(t+τ), x(t+2τ), x(t+3τ)`, to relabel the 16 atoms in temporal terms, and to track them over time and over τ
(the "temporal integration" analysis that started the project). Code, tables and the figure are in
`scripts/paper/phiid_assess_*.py`, `scripts/paper/phiid_tii_01_tests.py` and `results/paper_v2/phiid/`.

**Verdict in one paragraph.** The computation is correct and reproducible, and the private-function route is not needed.
The interpretation is not sound in its present form. With the Gaussian estimator, all 16 atoms are functions of three
autocorrelation values; only 10 are distinct; the pairs that carry the directional labels (upward/downward causation,
decay/spreading) are identical numbers; one aggregate metric is identically zero; four atoms are negative more often than
not. In sleep EEG the atoms add no stage information to the autocorrelation values. In the original time-resolved analysis,
the "long delays lead short delays" result is a window offset, and the integration index is reproduced by Gaussian
surrogates. What survives is a compact, lag-resolved description that is already contained in paper 1.

![Temporal PhiID assessment]({{artifact:9f97e88c-74e0-4000-b006-9354312e95c5}})

*(a) Atoms of an AR(2) oscillator (period 20 samples) against the embedding delay; equal pairs share a line. (b) Fraction of
admissible autocorrelation triples at which each atom is negative. (c) Lagged correlation between the Causal-density series
at τ = 2 and τ = 180 samples on channel T3, with the windows of the original script and with windows sharing a centre.
(d) Mean temporal integration index of Causal density for the EEG and the 5–95 % range of 19 surrogates of two kinds.*

## 1. Code audit

| Check | Result |
|---|---|
| Private-function route (`scripts/phiid/*.py`) vs public `calc_PhiID(x[:-τ], x[τ:], 2τ)` | identical: maximum difference 1.4e-15 nats (AR(1), AR(2), white noise; τ = 1, 2, 5, 10; N = 400,000) |
| Both vs closed form from the theoretical autocorrelation | within 0.009 bits (sampling error at N = 400,000) |
| Units | the Gaussian path of `phyid` returns **nats**; values labelled "bits" in the v1 report (0.02, 0.04, 0.10 for AR(1) 0.9 at τ = 5) are the closed-form values in nats (0.022, 0.043, 0.106) |
| Discrete path | internal and public routes agree on binary input (difference 0); on continuous input the internal route raises `KeyError` because it does not binarise, the public route binarises at the mean |
| `redundancy="CCS"` | runs; gives negative atoms even for AR(1) (most negative −0.017 nats at τ = 1) |
| Metric definitions in `temporal_integration_index_eeg.py` | `Transfer_entropy`, `Causal_density` and `Integrated_information` match the published PhiID expressions. `str` appears twice in `Causal_density` correctly (it belongs to both transfer entropies). **I flagged this as a possible error in my interim summary; that was wrong.** `Integrated_information` is the whole-minus-sum form, which can be negative (7 % of admissible triples) |

So there is no need for the non-exposed functions: `calc_PhiID(x[:-tau], x[tau:], 2*tau)` gives the same atoms with one
delay parameter. The embedding mixes three lags: τ between the two "parts", 2τ as the time step, 3τ as the longest span.

## 2. What the 16 atoms are for a stationary signal

1. **Three numbers.** For any Gaussian (covariance-based) estimate the atoms depend only on ρ(τ), ρ(2τ), ρ(3τ)
   (Jacobian rank 3 at every one of 2,000 test points). They carry no information beyond the autocorrelation function,
   exactly as in paper 1.
2. **Ten distinct atoms.** Time reversal combined with the exchange of the two "parts" is an exact symmetry
   (70,739 random admissible triples, maximum deviation 9e-16 bits): `rts = str`, `rtx = ytr`, `rty = xtr`, `stx = yts`,
   `sty = xts`, `xtx = yty`. The plain exchange of parts is not a symmetry (`xty ≠ ytx` in 99.99 % of triples).
   Within each of the 12 branches of the minimum functions the atoms span 6 dimensions and 3 to 7 atoms are identically zero.
3. **They are sums of paper-1 atoms.** Eight marginal sums reproduce the two-lag temporal PID exactly (maximum deviation
   8e-14 bits), e.g. `rtr + rtx = R(τ, 2τ)`, `str + stx = S(τ, 2τ)`, `str + sty = S(2τ, 3τ)`. The quantity plotted in the
   original figure is one of these sums:
   `Causal_density = [U_far + S](2τ, 3τ) + [U_near + S](τ, 2τ) = I(x_t; x_t+3τ | x_t+τ) + I(x_t+τ; x_t+2τ | x_t)`
   (checked on 50,000 triples, 5e-14 bits).
4. **First-order Markov processes.** Only four atoms are non-zero: `rtr = I(3τ)`, `rtx = ytr = I(2τ) − I(3τ)`,
   `ytx = I(τ) − 2 I(2τ) + I(3τ)` (exact for 20,000 random 3-state chains, deviation 9e-15 bits). Everything labelled
   persistence of parts, synergy, upward or downward is zero, and the single "transfer" atom is plain one-step memory.
5. **Sign.** Under MMI, 81 % of admissible triples have at least one negative atom. `xts`, `sty`, `yts`, `stx` are negative
   in 57–63 % of triples, `xty` in 23 %, `ytx` in 18 %; `rtr`, `rts`, `str`, `sts` and the four `r↔x/y` atoms are never
   negative. The sum of absolute atoms is a median of 1.57 times the total information (95th percentile 4.4). For a sinusoid
   at a quarter period, `sts` equals the whole 2.81 bits and is balanced by atoms of ±1.40 bits. These fractions are over
   uniformly sampled admissible triples, not over EEG-like spectra.
6. **Discrete check.** Noisy XOR (5 % flips), τ = 1, exact distribution: `xty = sts = rts = str = 0.547`,
   `xts = sty = −0.547`, sum of absolute atoms 2.5 times the total. Noisy copy: only `rtr`, `rtx = ytr`, `ytx`, no negatives.

## 3. Verdict on the relabelled atoms

| Atom(s) | Proposed temporal meaning | Finding | Verdict |
|---|---|---|---|
| `rtr` | persistent memory across all four points | under MMI it is the smallest of the four pairwise informations, I(3τ) for a decaying autocorrelation | keep as "information at the longest lag"; the label overstates |
| `xtx`, `yty` | local persistence at 2τ (two versions) | one number (`xtx = yty`); zero for Markov processes; zero in 67 % of triples; at the floor in EEG | one quantity, not two; marks structure at 2τ not explained by τ and 3τ |
| `sts` | temporal integration, decodable only with all four points | never negative; zero for Markov processes; a function of three autocorrelations; for oscillators it absorbs what the negative atoms subtract | usable as a description; "emergence" is not supported |
| `ytx`, `xty` | even–odd / odd–even phase coupling | not mirror images: `ytx` is the adjacent-sample link (plain lag-τ memory, the only transfer in a Markov process); `xty` is the direct lag-3τ link (zero for Markov); both can be negative | labels wrong |
| `rtx`, `rty` vs `ytr`, `xtr` | memory decay vs information spreading | identical numbers (`rtx = ytr`, `rty = xtr`) | the two directions cannot be told apart |
| `rts` vs `str` | complexity emergence vs downward spread | identical numbers | same |
| `xts`, `yts` vs `sty`, `stx` | upward vs downward causation | identical numbers; negative in 57–63 % of triples; at or below the floor in EEG | not interpretable |

## 4. Verdict on the 11 aggregate metrics

| Metric | Finding |
|---|---|
| global persistence (`rtr`) | sign-definite; equals I(3τ) for decaying autocorrelation |
| phase persistence (`xtx + yty`) | twice one atom; zero for Markov; above floor at 1 of 8 delays in EEG |
| integrated persistence (`sts`) | sign-definite; above floor at 7 of 8 delays |
| total persistence | exceeds the total information in 20 % of triples |
| structural lability | negative in 20 % of triples |
| phase exchange (`xty + ytx`) | negative in 42 %; in a Markov process it is one-step memory |
| broadcast (`xtr + ytr + str`) | sign-definite; identical to its mirror `rtx + rty + rts` |
| fragmentation | negative in 53 % |
| integration formation / deployment | **identical to each other**; negative in 39 % |
| net integration balance | **identically zero** (maximum 9e-16 bits); in EEG with the sample covariance its magnitude equals the floor (2e-4 bits) |

The same holds for the groups of the original script: `Upward_causation = Downward_causation` and
`Erasure = xtr + ytr` exactly (my check, 50,000 triples).

## 5. Estimator floor

Independent past and future pairs, N = 7,680 (30 s at 256 Hz), 1,000 repetitions: total 0.0004 bits for white noise
(analytic 0.0004), 0.009 bits for AR(1) 0.99 (carried by `rtr`), 0.003 bits for the oscillator. In 2-s windows the floor is
two orders of magnitude larger (Section 7).

## 6. EEG pilot (sleep, C3, 10 participants, 6,728 kept epochs, τ = 4 to 500 ms)

- Above the no-dependence floor at group level, out of 8 delays (all stages): total 8; `rts`, `str` 8; `rtx`, `ytr`, `ytx`,
  `sts` 7; `rtr` 6; `stx`, `yts`, `xty` 3; `xtx`, `yty`, `xtr`, `rty` 1; `xts`, `sty` 0 (below the floor, i.e. negative, at 3).
- Stage classification with participants left out (logistic regression, balanced accuracy): 17 autocorrelation values 0.661,
  temporal PID atoms 0.657, PhiID atoms 0.657, PhiID metrics 0.657, autocorrelation + PhiID metrics 0.668
  (difference +0.007, Wilcoxon p = 0.85). With gradient boosting PhiID features were lower than autocorrelation
  (atoms 0.625, metrics 0.599 against 0.642).
- Limits: one channel; Gaussian-copula estimate only; subjects as the unit (n = 10).

## 7. The original time-resolved analysis ("temporal integration")

Data and settings of `temporal_integration_index_eeg.py` (30 s of `data/test_eeg_dsi.csv`, 300 Hz, 9 delays from 2 to
180 samples, 2-s windows, 0.1-s step). My re-implementation reproduces the published figure for T3 exactly
(TII 0.731, cross-delay correlation 0.681, best offset −8, Granger F 2.87 and 68.54).

1. **"Long delays lead short delays" is window geometry.** Window *i* of delay τ is `signal[i·step : i·step + 600 + 3τ]`,
   so its centre moves later with τ. The predicted apparent lead of τ = 180 over τ = 2 is 3·178/(2·30) = 8.9 windows.
   Observed on the two channels with a clear cross-delay correlation: −8 (T3) and −9 (O1). With windows sharing a centre:
   +1 and 0, and the Granger label flips from "long leads" to "short leads". Stationary Gaussian surrogates analysed with
   the original windows give a median offset of −9 (T3) and −10 (O1) and "long leads" in 63 % and 74 % of cases.
   The lead follows the prediction when the step changes (T3: −15, −8, −4 for steps of 15, 30, 60 samples; predicted
   −17.8, −8.9, −4.5). On Fz and Cz the cross-delay correlation is weak (|r| ≤ 0.36) and the offset is unstable.
   The Granger F statistics have no valid null here in either alignment: consecutive windows overlap by 95 % or more.
2. **The integration index is reproduced by Gaussian surrogates.** Mean TII of Causal density lies inside the 5–95 % range
   of 19 stationary phase-randomised surrogates on 3 of 4 channels and at its lower edge on Fz; the same with surrogates
   that keep slow spectral changes for 3 of 4 (Cz just below). Over 6 metric groups × 4 channels, TII was outside the range
   in 4 of 24 cases (stationary) and 6 of 24 (slow changes kept), against 2.4 expected by chance. With 19 surrogates the
   share of time flagged "integrated" was 0–5 %, close to the 2.3 % expected by chance. I expected the stationary surrogate
   to differ from the data; it did not. The spreading and converging of the lines is therefore largely what windowed
   estimates of a stationary Gaussian process do.
3. **Convergence means "everything is small".** The spread across delays correlates with the mean level across delays
   (Spearman 0.84–0.98 for Copy, Storage, Upward and Downward causation on all channels; 0.75 and 0.79 for Causal density
   on O1 and T3; near zero on Fz and Cz). In the 10 % of windows with the smallest spread, the level is at about the
   5th percentile. For delays of 75 samples or more, 74–92 % of windows lie inside the no-dependence floor of a 2-s window
   (floor mean 0.01–0.16 bits against 0.0004 bits for white noise at 30 s); on T3 this is already 61 % at τ = 8.
4. **The curves follow the window's autocorrelation.** Atoms recomputed from each window's autocorrelation at τ, 2τ, 3τ
   correlate with the script's values at a median r = 0.96 for Causal density (0.72–0.85 at τ = 180, where the 4 × 4 sample
   covariance of a short window is far from stationary).

Limits: one 30-s recording, four channels, 19 surrogates of each kind, one windowed-surrogate construction
(2-s segments, overlap-add).

## 8. What this means for the two papers

**Paper 1 (temporal PID).** The intuition is a time-resolved lag profile. Paper 1 now states what such a profile requires
(windows sharing a centre across lags, a floor for the window length, a surrogate that keeps slow spectral changes) and
that with a Gaussian estimator it is a view of the time-varying autocorrelation function. The goofi quantity itself
(Causal density over τ) is a sum of two paper-1 conditional informations (Section 2, item 3).

**Paper 2 (temporal PhiID).** As planned, it would restate paper 1 with more atoms, of which six are duplicates and four are
mostly negative. Options, in my order of preference:

1. Use PhiID where it has distinct parts: two channels or sources, with the delay as a parameter, and ask how the
   lag-resolved atoms of paper 1 extend to pairs of signals.
2. If the single-signal version is kept, report the 10 distinct atoms with their closed forms, drop the directional labels
   and the net integration balance, report bits, and use a sign-definite subset (`rtr`, `rts`, `sts`, total).
3. Test, with a non-Gaussian estimator, whether the reversal-symmetry differences (for example `xts − sty`) are non-zero:
   for a covariance-based estimate they vanish by construction, so a non-zero value would indicate temporal irreversibility.
   This is a hypothesis; I have not tested it.
4. For any time-resolved claim: centred windows, a floor per window length, and at least 19 surrogates that keep slow
   spectral changes; expect delays above about 250 ms to be at the floor in 2-s windows.

Not assessed: non-Gaussian (KSG or discrete) PhiID on EEG; embedding dimensions other than the 2 + 2 split; channels
other than C3 (sleep) and Fz, Cz, O1, T3 (DSI recording). The sub-agent that ran Sections 1–6 was interrupted before
writing its report; this report is written from its saved tables and scripts, and Section 7 and the identity checks in
Sections 2–4 marked "my check" were run by the lead.
