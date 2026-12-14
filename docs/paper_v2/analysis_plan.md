# Analysis plan approved on 10 November 2026

**Address Pedro's comments, redo toy and sleep analyses, write temporal-PID paper**

Feasibility (medium): A check on sub-1 C3 shows the v1 sleep atoms are matched by a no-dependence null, so the sleep leg must be redesigned and its outcome is open. LaTeX engines do not run inside this sandbox, so the paper is delivered as a LaTeX project for you to compile with tectonic.

Deliverables:

- Point-by-point response to Pedro's 12 comments (comment, action taken, result, location in paper)
- Toy analysis v2: results tables and figures
- Sleep analysis v2: results tables and figures, all 10 subjects
- tpid Python module and analysis scripts added to the repo (new folders only)
- Paper as LaTeX project in repo paper/ (main.tex, refs.bib, figures) plus Markdown preview
- v1 bias audit table across subjects

## Foundations

### Core

1. **Extend v1 bias audit to all subjects.** Repeat the far-window null check (sources from same-stage windows at least 10 min away) on C3 for all 10 subjects, for the 30-s and 1-s window designs. Report observed versus null atoms per stage with subject-level statistics, so the statement to Pedro rests on the full sample rather than sub-1.
2. **Build tpid estimator module with tests.** Write a tpid module in the repo (new folder) with sample-level lag pairs and three estimators: Gaussian-copula closed form (primary), KSG nearest-neighbour (nonlinear check, Pedro T7), and bias-corrected binned (legacy comparator). Include MMI atoms, PID-free Shannon observables (co-information R minus S, multi-lag O-information; Pedro T1), and unit tests against analytic AR ground truth.
3. **Implement null models and normalisation.** Add far-window bias floor, IAAFT phase-randomised surrogates, and fitted AR(p) surrogates to replace the 30-s block shuffle (Pedro S1). Add NuMIT normalisation from the authors' public code if it installs, otherwise a declared reimplementation of the Gaussian null (Pedro S2), plus S/(S+R) and atom fractions of total information (Pedro S3).

## Analyses

### Toy

1. **Theory results and closed forms.** Derive and numerically confirm: first-order Markov processes have zero synergy and zero far-lag unique information for every lag pair under any PID (Pedro T2); Gaussian atoms are closed-form functions of the autocorrelation function. Check v1 toy numbers against these results and list any that conflict.
2. **Rerun toy suite with new estimators.** Rerun COPY, XOR, hierarchical, AR(1), AR(2), oscillator, logistic and Henon processes with all three estimators over a lag-pair grid. Benchmark estimator bias and variance against sample size and autocorrelation, using analytic values where they exist.
3. **Redo autocorrelation contrast figures.** Replot AR scaling against minus one half log2(1 minus rho squared) with the exact line (Pedro T5). Replace the unclear Fig 6 with a PID lag-pair analysis of the noisy sinusoid and AR(2) oscillator that explains where the synergy peaks and oscillations come from, and restate the claim precisely: zero pairwise correlation at one lag, yet fully determined by the autocorrelation function (Pedro T4, T6).
4. **Toy families separating tPID from standard metrics.** Simulate families where autocorrelation timescale, entropy rate, LZ complexity, spectral slope and band power are held fixed or varied independently of the synergy-redundancy balance. Include matched-spectrum linear versus nonlinear pairs to show what tPID adds and what it does not.

### Sleep

1. **Recompute sleep tPID at physiological lags.** For all 10 subjects, 6 channels, full night: Gaussian-copula tPID within each scored 30-s epoch on a log-spaced grid of sample-level lags from about 4 ms to 2 s. Report absolute atoms, S/(S+R), co-information and NuMIT-normalised atoms, each against the far-window bias floor.
2. **Stage statistics at subject level.** Test stage effects with subjects as the unit (n = 10; mixed models or paired tests with FDR), replacing v1 tests pooled over windows. Show total information against LZ complexity and entropy rate to test Pedro's point that all atoms rise together (S2), then test whether normalised measures still separate stages (S3).
3. **Nonlinear test with surrogates.** On a declared subsample (C3, fixed epochs per stage and subject, reduced lag-pair set), compare KSG atoms against IAAFT and AR(p) surrogates to test for structure beyond the linear autocorrelation function. Report the subsample size with every result.
4. **Amplitude drift and delta dissociation checks.** Simulate slow amplitude drift to state exactly what per-epoch rank transformation is invariant to (Pedro S4). Re-examine the v1 S/R versus delta result (Pedro S5): test whether it is reproduced by the bias mechanism and by the spectrum-predicted Gaussian ratio, and whether any within-stage relation survives in v2.
5. **Compare tPID with established EEG metrics.** Per epoch compute autocorrelation timescale, LZ complexity, spectral exponent (specparam) and band powers. Quantify shared and unique variance with tPID measures, and run leave-one-subject-out stage classification with and without tPID features.

### Literature

1. **Verify and collect references.** Retrieve and verify the papers Pedro cited or alluded to (Rosas et al. 2016 Entropy, Faes et al. on O-information timescales, the Chaos Kuramoto paper, Kraskov estimator, NuMIT) and the literature for each comparison metric (intrinsic timescales, LZ and entropy rate, aperiodic slope, active information storage). Produce a verified refs.bib and a short positioning note per metric; no citation enters the paper unverified.

## Paper

### Writing

1. **Compose paper figures.** Assemble main figures following the arc: concept schematic, toy intuition, relation to standard metrics, sleep validation. Each figure carries one claim that the v2 results support; claims the results do not support are dropped.
2. **Write LaTeX manuscript.** Write the paper in repo paper/ (main.tex, refs.bib, figures): framing, theory, toy examples, positioning against existing metrics, sleep validation, discussion with limitations and a short outlook on temporal PhiID and the stationarity-reduced lattice (Pedro T3) as the second paper. Include a Markdown preview, since LaTeX cannot be compiled in this sandbox.
3. **Write point-by-point response to Pedro.** Produce a table mapping each of Pedro's 12 comments to the action taken, the result, and the paper section, including a correction of the earlier statement that the 1-s rerun gave stronger results if the full audit confirms the bias finding.
4. **Check manuscript against results.** Verify every number in the manuscript against the saved result tables, check LaTeX statically (citations, labels, figure files), and resolve open reviewer findings before delivery.
