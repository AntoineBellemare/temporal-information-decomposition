# Sleep-EEG validation of temporal PID, v2: summary of the sleep track

Dataset: OpenNeuro ds005555, sub-1 to sub-10, whole night, 256 Hz, channels F3, F4, C3, C4, O1, O2, human stage scoring in 30-s epochs.
All numbers below were read back from the files named next to them (folder `results/paper_v2/sleep/` in the repository; all tables are also in [sleep_v2_all_tables.zip]({{artifact:aabc94c1-b2bc-4c76-a879-47d6e503385e}})). Scripts: `scripts/paper/sleep_v2_*.py` ([sleep_v2_scripts.zip]({{artifact:b4a3534b-2769-4b89-bbad-13aca2447242}})).
Unit of inference: subjects. Tests: Friedman (omnibus), Wilcoxon signed-rank (pairwise), Benjamini-Hochberg FDR.

## 0. Scope and deviations from the brief

1. Gaussian-copula analysis: all 10 subjects, all 6 channels, whole night, as required. No reduction.
2. KSG surrogate analysis (Step 3) is a declared subsample: channel C3 only, 899 epochs (up to 20 kept epochs per subject x stage, 46 subject x stage cells), 6 lag pairs, 2,000 time points per epoch, 19 surrogates per null. Its controls (calibration, envelope) use 184 of these epochs (the first 4 per cell).
3. Standard EEG metrics (Step 5) were computed on all 6 channels; correlation, prediction and the full classification comparison were run on C3; the other five channels were run with logistic regression and three feature sets only.
4. S5 (v1 design) used the whole night, not the first 5 h of the earlier audit, and channel C3.
5. Filter-band sensitivity (Step 1c) was run on C3 only.
6. The filter is implemented as second-order sections (`sosfiltfilt`) instead of the pilot's transfer-function form; the two agree to 1.3e-7 of the signal SD (checked on sub-4 C3).
7. No parquet engine is installed: per-epoch results are compressed `.npz` files.

## 1. Artefact screening (Step 1a)

### What the "clock-locked" artefact is
The pilot's elevated no-dependence floor has three sources. None of them needs to be locked to the sampling clock: any narrow spectral line whose frequency is stable over the night makes distant epochs correlate sample by sample (two sinusoids of the same frequency with a line-power fraction a correlate with r = a cos(phase difference)).

1. **Calibration square wave on sub-4 C3.** From epoch 740 to the end (6.17 h to 8.91 h, 330 epochs scored Wake 52, N1 14, N2 258, N3 6) the raw channel holds a 1 Hz, +-50 uV square wave with two distinct sample values and no EEG. The scorer evidently used the other channels. (`screening_table.csv`, `per_epoch/sub-4_tpid.npz`)
2. **A device line at 27.1-27.8 Hz** in sub-1 (all six channels, present in 74-83 % of epochs), sub-2 (all six channels, 39-49 %) and sub-5 C3 (83 %; there it carries most of the variance and comes with mains power far above the EEG). (`artefact_persistent_lines.csv`)
3. **A comb of aliased mains harmonics** at about 6, 12, 18, 24, 32, 38, 44 and 56 Hz in sub-3 C3, sub-4 C4 and sub-6 C4 (the channels with heavy 50 Hz contamination; 250 Hz aliases to 6 Hz and 200 Hz to 56 Hz at 256 Hz sampling). (`artefact_persistent_lines.csv`)
4. sub-7 has 8 epochs with a flat or two-level signal on all channels.

### Rule (per epoch x channel; first matching reason is recorded)
1. `non_eeg`: more than 50 % of the raw samples at the two most frequent values, or SD below 1 uV.
2. `amplitude`: peak-to-peak amplitude of the filtered epoch above 500 uV.
3. `line`: persistent narrow-line power above 1 % of the epoch's power. A periodogram bin (1/30 Hz resolution, 2-58 Hz) is a line when it exceeds 20 times the median of the bins within +-1 Hz; a line is persistent when it occurs in more than 5 % of the night's epochs at the same frequency (+-0.067 Hz). Brain rhythms are broader and wander, so they are not flagged.
4. `far_floor`: epoch-level no-dependence floor (mean squared sample-aligned correlation with all kept epochs at least 10 min away) above 0.02; clean recordings never exceed 0.010.
5. Recording-level check: the stage-level no-dependence floor of total information must be below 0.03 bits.

### Result
- 49,031 of 55,734 epoch-channels kept (88.0 %); rejected: non-EEG 398, amplitude 2,253, line 4,052, far-floor 0. Rule 4 removed nothing after rules 1-3. (`screening_table.csv`: [screening_table.csv]({{artifact:891fa3ae-2c82-4d44-8045-7af306c0da9a}}))
- No recording was excluded as a whole. C3 (primary channel): 6,728 of 9,289 epochs kept.

| Subject | scored | kept | non-EEG | amplitude | line | kept Wake / N1 / N2 / N3 / REM |
|---|---|---|---|---|---|---|
| sub-1 | 914 | 558 | 0 | 61 | 295 | 58 / 9 / 294 / 170 / 27 |
| sub-2 | 913 | 619 | 0 | 84 | 210 | 37 / 23 / 296 / 187 / 76 |
| sub-3 | 997 | 361 | 0 | 511 | 125 | 45 / 4 / 191 / 81 / 40 |
| sub-4 | 1070 | 728 | 330 | 12 | 0 | 92 / 51 / 395 / 125 / 65 |
| sub-5 | 1005 | 115 | 3 | 196 | 691 | 33 / 2 / 80 / 0 / 0 |
| sub-6 | 998 | 998 | 0 | 0 | 0 | 115 / 41 / 638 / 19 / 185 |
| sub-7 | 935 | 900 | 8 | 27 | 0 | 149 / 52 / 482 / 115 / 102 |
| sub-8 | 409 | 408 | 0 | 1 | 0 | 181 / 11 / 105 / 91 / 20 |
| sub-9 | 1055 | 1054 | 0 | 1 | 0 | 137 / 98 / 568 / 42 / 209 |
| sub-10 | 993 | 987 | 0 | 6 | 0 | 47 / 59 / 756 / 62 / 63 |

- Subject x stage cells with fewer than 5 kept epochs are not analysed. Subjects per stage on C3: Wake 10, N1 8, N2 10, N3 9, REM 9 (sub-3 has no N1; sub-5 contributes Wake and N2 only on C3 and has 2 scored N3 epochs in total). Other channels: 9-10 subjects per stage, N3 always 9.
- No-dependence floor of total information after screening: median 0.0044 bits, maximum 0.0242 bits over 278 subject x channel x stage cells; none above 0.03. Without screening: maximum 0.976 bits, 8 cells above 0.03 (sub-4 C3 Wake/N1/N2, sub-5 C3 N1/N2/REM, sub-4 C4 REM, sub-1 C4 N2). (`tpid_stage_summary.csv`, `tpid_stage_summary_unscreened.csv`)
- The floor depends on stage: median 0.0031 (Wake), 0.0029 (N1), 0.0052 (N2), 0.0152 (N3), 0.0040 (REM) bits. Slow waves reduce the effective number of independent samples.
- 11 of 289 cells have no floor because their epochs are contiguous (no two same-stage epochs 10 min apart): sub-8 REM on all channels, sub-1 REM on F3/F4/C4/O2, sub-5 C3 Wake.

![Figure 1. Epochs kept per subject and channel, and the no-dependence floor before and after screening]({{artifact:4a8c2187-20ce-49c0-9f29-45f49736a0cb}})

## 2. Signal against the no-dependence floor, and the filter (Step 1c)

Signal-to-floor ratio = stage mean of the observed atom / stage mean of the floor atom, per subject; the table uses the median over subjects and then the minimum over the five stages (C3). A lag pair is called interpretable for an atom when this ratio is at least 5. (`interpretable_lag_pairs_C3.csv`)

- **Total information**: interpretable at all 28 primary pairs (ratio 6.7 to 349).
- **Redundancy R**: interpretable at 21 of 28. Not interpretable at the 7 pairs whose far lag is 250 ms, where R = I(X[t-250 ms]; X[t]) is at 2.6-2.7 times the floor: the autocorrelation function crosses zero near 250 ms.
- **Synergy S**: interpretable at 18 of 28. Not interpretable when the near lag is 4-16 ms and the far lag is 125 ms or more, and at (31, 250) ms: given a very recent sample, the distant one adds nothing measurable.
- **Both R and S** (needed for S/(S+R), co-information): 15 pairs: (4, 8), (4, 16), (4, 31), (4, 62), (8, 16), (8, 31), (8, 62), (16, 31), (16, 62), (31, 62), (31, 125), (31, 500), (62, 125), (62, 500), (125, 500) ms.
- **Negative-control lags (1 s, 2 s)**: R and S are below 5 times the floor at all 17 control pairs; total exceeds the floor only through the short near lag. For the three pairs made of lags of 250 ms or more, (250, 1000), (250, 2000) and (1000, 2000) ms, total is at 1.00 to 1.26 times the floor. (`control_lags_summary.csv`)

![Figure 2. Signal-to-floor ratio for total information, redundancy and synergy on the full lag grid (C3)]({{artifact:2be26b52-4d63-43f6-8ab4-0055722e7374}})

### Filter attribution
- White Gaussian noise through the identical pipeline (400 epochs) has rank autocorrelation 0.74 at 4 ms, 0.21 at 8 ms, -0.16 at 16 ms and -0.016 at 31 ms. It yields 1.16 bits of total information and 0.58 bits of synergy at the (4, 8) ms pair from no temporal structure at all. (`filter_whitenoise_tpid.csv`, `filter_whitenoise_acf.csv`)
- Relative to the EEG (C3, median over subjects) this is 25-56 % of total information and 64-101 % of synergy at (4, 8) ms, depending on stage. For the other adjacent pairs, (8, 16) ms to (250, 500) ms, it is 0.1-7.7 % of total. (`filter_whitenoise_share.csv`)
- Moving the low-pass edge changes the shortest-lag atoms on real EEG: at (4, 8) ms total information is x1.22 (Wake) and x1.03 (N3) with a 45 Hz edge, and x0.63 (Wake) and x0.94 (N3) with a 100 Hz edge; synergy is x0.26 (Wake) with the 100 Hz edge. From (16, 31) ms onward the low-pass edge changes total by at most 15 % (Wake/N1) and by at most 2 % in N2, N3 and REM. (`filter_band_sensitivity_ratios.csv`)
- **Conclusion: lags of 4 and 8 ms are filter-dominated.** Synergy at (4, 8) ms is not interpretable as physiology. From 16 ms on, the low-pass edge has a small effect in N2, N3 and REM and a moderate one in Wake and N1, where broadband high-frequency power is a larger share of the signal.
- The high-pass edge matters at the long lags: with 1-60 Hz instead of 0.5-60 Hz, total information at (31, 62) ms is x0.39 (Wake) to x0.73 (REM), and at (125, 500) ms x0.07 (N3). This is real slow activity between 0.5 and 1 Hz, not a filter artefact, but it means the long-lag values are specific to the chosen band (see section 3.6).

![Figure 3. Filter-created information relative to EEG, and sensitivity of total information to the low-pass edge]({{artifact:9373eab8-f21d-46ab-8a72-4d34eb972a9a}})

## 3. Stage statistics with subjects as the unit (Step 2)

Value per subject and stage = mean over the subject's kept epochs. C3 is primary; n = 8 subjects have all five stages on C3 (omnibus), pairwise tests use the n = 8 to 10 subjects that have both stages (N3 contrasts n = 9, N1 contrasts n = 8). With n = 10 the smallest attainable two-sided Wilcoxon p is 0.002, with n = 9 it is 0.004, with n = 8 it is 0.008. FDR within channel across 28 lag pairs x 14 measures (x 10 contrasts). (`stage_stats_omnibus.csv`, `stage_stats_pairwise.csv`)

### 3.1 Headline
- Omnibus (Friedman, C3): 355 of 392 measure x lag-pair tests have q < 0.05. Total information 28/28, redundancy R 25/28, unique U1 28/28, synergy S 28/28, S/(S+R) 21/28, co-information/total 27/28, NuMIT quantile of R 26/28, of S 25/28. Median Kendall W: total 0.94, S/(S+R) 0.58.
- Pairwise (C3): 2404 of 3920 tests have q < 0.05. Total information: 258/280. Wake versus N3 (n = 9): total is higher in N3 at 28/28 lag pairs, in 9/9 subjects at each (rank-biserial r = 1.00 at every pair).
- Counting only lag pairs where the atom is above 5 times the floor (`stage_stats_significant_counts_C3.csv`): R 167/210, S 114/180, S/(S+R) 63/150, co-information/total 98/150, NuMIT R 156/210, NuMIT S 97/180.
- Multi-lag measures over the 8 primary lags (C3; `multilag_stage_stats.csv`, uncorrected): predictive information has medians 2.37 (Wake), 2.69 (N1), 3.74 (N2), 4.75 (N3), 3.59 (REM) bits (Friedman chi2 = 29.8, n = 8, p = 5.4e-06; N3 > Wake in 9/9 subjects). The O-information divided by predictive information has medians 0.19, 0.19, 0.79, 1.58, 0.39 (Friedman chi2 = 27.5, p = 1.6e-05; N3 > Wake in 9/9 subjects): the eight past samples are redundancy-dominated in every stage, most strongly in N3.
- **Warning from the negative control.** Stage "effects" are also significant at control pairs where nothing exceeds the floor: at (1000, 2000) ms total information differs in 8/10 contrasts and S in 7/10, with a signal-to-floor ratio of 1.26. The floor itself differs between stages (5 times larger in N3 than in Wake), so an atom at floor level inherits a stage effect from the estimator. A significant stage difference is evidence about temporal structure only where the atom is well above the floor. (`control_lags_summary.csv`)

![Figure 4. Total information, redundancy, unique information of the near lag and synergy by stage along adjacent lag pairs (C3; median and interquartile range over subjects)]({{artifact:dfc8bbb3-9a82-4360-8782-afc3a3475b20}})

### 3.2 Pedro S2: all atoms rise with total information
- Total information is the inverse of complexity. Within subject, across kept C3 epochs (n = 10 subjects, 115 to 1,054 epochs each), the Spearman correlation between the 8-lag predictive information and Lempel-Ziv complexity has median -0.94 (range -0.98 to -0.89); within stage (Fisher-averaged over stages) the median is -0.75 (range -0.88 to -0.58). With the AR entropy rate: median -0.83 (range -0.90 to -0.76); within stage -0.74. (`s2_total_vs_complexity_summary.csv`)
- Pairwise total information against LZc: median rho from -0.98 to -0.62 over the 28 lag pairs; strongest at short lags ((8, 31) ms: -0.98), weakest at (125, 500) ms (-0.62).
- Raw atoms follow total information within subject: median rho with total for R is 0.97 at (4, 8) ms and 0.77 at (31, 125) ms; for U1 0.98 at (16, 62) ms; for S 0.85 at (8, 31) ms and 0.91 at (125, 500) ms. Exceptions: S at (16, 62) and (31, 125) ms (0.27, 0.34) and R at pairs whose far lag is 250 ms (0.19 at (62, 250) ms), where R is at the floor. (`s2_atoms_vs_total_summary.csv`)
- The scaling across stages is not proportional. Log-log slope of the stage means of an atom against the stage means of total (n = 9 subjects with at least 3 stages; 1 = proportional): at (4, 8) ms R 1.63, U1 0.22, S 0.72; at (16, 62) ms R 1.15, U1 0.96, S 0.79. This is why the balance between atoms carries information that total does not.

![Figure 5. Predictive information against Lempel-Ziv complexity (subject x stage means), and the within-subject correlation of each atom with total information]({{artifact:451041bd-350c-41ce-b371-5f8abf1c6e6e}})

### 3.3 Pedro S3: do normalised measures still separate stages?
Yes, and the answer depends on the lag pair.

- On the 15 lag pairs where both R and S are above 5 times the floor, S/(S+R) is lower in N3 than in Wake at every pair (rank-biserial r of Wake minus N3 from +0.29 to +1.00; n = 9), FDR-significant at 8 of 15. Example (16, 62) ms: median S/(S+R) 0.26 in Wake against 0.10 in N3, 9/9 subjects, q = 0.012. **N3 is more redundancy-dominated than Wake.**
- At pairs whose far lag is 250 ms, S/(S+R) is 0.81 to 0.91 in N3 against 0.29 to 0.55 in Wake (9/9 subjects at all 6 such pairs with a near lag up to 125 ms). This is the pilot's "N3 is more synergy-dominated around 250 ms". It must be read with care: there R is at the floor (the far sample alone is uninformative because the autocorrelation function crosses zero at a quarter period of the roughly 1 Hz slow oscillation), while S is real (the far sample is informative once the near one is known). The ratio is therefore bounded by the floor of R, and the position of this band of lags depends on the high-pass edge (section 3.6).
- Agreement between normalisations over all 280 contrast x lag-pair tests on C3 (`s3_normalisation_pairwise_agreement.csv`): among tests significant for both measures, the direction agrees in 103/105 for S/(S+R) and co-information/total, 89/93 for S/(S+R) and the NuMIT quantile of R, 144/144 for co-information/total and NuMIT R, 71/84 for S/(S+R) and the NuMIT quantile of S, and 64/116 for the two NuMIT quantiles. The share S/total agrees with NuMIT S (114/122) and not with co-information/total (49/109).
- Interpretation: there are two families. Measures of the balance between R and S (S/(S+R), co-information/total, NuMIT R, R/total) agree with each other. Measures of S relative to total (S/total, NuMIT S) form a second family, because they also move when the unique information changes. The paper should use one balance measure (S/(S+R) or co-information/total, which is PID-independent) and say so.

![Figure 6. Median synergy fraction S/(S+R) on the lag grid for each stage (C3)]({{artifact:86ef7243-5180-4517-88c9-e9b783c48891}})

![Figure 7. N3 minus Wake for four normalised measures (C3, n = 9; dots mark q < 0.05)]({{artifact:6d0b8baa-dfd6-4b2f-bcf7-1d1f538246da}})

### 3.4 Topography
Each channel was analysed separately with its own FDR family (n = 8 to 10 per test). (`stage_stats_topography.csv`)

- Total information: of the 258 FDR-significant C3 tests, 214 to 242 are significant with the same sign in each other channel, none with the opposite sign; effect sizes correlate r = 0.96 to 0.99 with C3.
- S/(S+R): of 127 significant C3 tests, 88 to 104 replicate per channel and 0 to 2 are significant with the opposite sign; effect sizes correlate r = 0.69 to 0.92.
- The N3 minus Wake map of S/(S+R) has the same two far-lag columns in all six channels: higher in N3 at a far lag of 250 ms (36 of 36 channel x pair tests significant) and lower in N3 at a far lag of 500 ms (36 of 36). The block of shorter lags differs along the anterior-posterior axis: at a far lag of 125 ms the frontal channels show higher S/(S+R) in N3 (5 of 10 F3/F4 tests significant in that direction) and the occipital channels lower (10 of 10 O1/O2 tests). The pattern is therefore not a single scalp-wide effect.

![Figure 8. N3 minus Wake of S/(S+R) on the lag grid for each channel]({{artifact:5bb25572-f1f4-494a-bd03-09b5bbaa1b45}})

### 3.5 Sensitivity to screening
Repeating all C3 tests on unscreened data (every scored epoch with non-zero variance; n = 9 to 10 per test): total information 204/280 significant against 258/280 screened; S/(S+R) 107 against 127. No test is significant with opposite signs in the two analyses for any of the 14 measures. Effect sizes correlate r = 0.77 to 0.97 (U2: 0.44). Screening removes inflated floors and raises power; it does not create the stage effects. (`stage_stats_screening_sensitivity.csv`)

### 3.6 Sensitivity to the pass-band (C3, kept epochs, uncorrected paired tests)
The sign of the N3 minus Wake contrast of S/(S+R) is the same as with 0.5-60 Hz at 28/28 lag pairs with 0.5-45 Hz, 25/28 with 0.5-100 Hz, and 16/28 with 1-60 Hz. With the 1 Hz high-pass the band of lags where N3 exceeds Wake moves from a far lag of 250 ms to a far lag of 125 ms, as expected if it marks the quarter period of the dominant slow rhythm. The contrast of total information keeps its sign at 28/28 pairs under all three alternative bands. (`filter_band_stage_contrast.csv`)

## 4. Is there structure beyond the rank autocorrelation function? (Step 3)

Everything in this section is conditional on the declared subsample: C3, 899 epochs from 10 subjects (46 subject x stage cells; Wake n = 10, N1 n = 8, N2 n = 10, N3 n = 9, REM n = 9 subjects), 6 lag pairs, KSG (k = 4) on 2,000 randomly chosen time points per epoch, 19 gaussianized surrogates and 19 AR(p) surrogates per epoch. Compute: 29 min on 6 cores for the main run, 7 min for the controls.

1. **Agreement of KSG with the Gaussian-copula estimate on the data** (`ksg_vs_gaussian_agreement.csv`): total information, Spearman rho across the 899 epochs = 0.99 at (8, 31) ms falling to 0.80 at (125, 500) ms; R 0.99 at (4, 8) ms and 0.29 at (62, 250) ms; S 0.51 to 0.88; S/(S+R) 0.95 at (4, 8) ms and at most 0.69 beyond. KSG without a Theiler window is biased upward on autocorrelated samples: on Gaussian surrogates it returns 0.26 bits of total at (125, 500) ms where the Gaussian-copula value is 0.10. KSG atoms at long lags are not usable in absolute terms, and KSG S/(S+R) is not usable beyond (4, 8) ms.
2. **The plain surrogate test is not calibrated.** The gaussianized surrogates do not reproduce the Gaussian-copula total exactly: their total is lower than the data's by a median of 0.8 to 2.5 % depending on the lag pair (899 epochs). AR(p) surrogates (BIC order, at most 30) miss the long-lag autocorrelation: their Gaussian-copula total is lower by a median of 6 % at (62, 250) ms and 33 % at (125, 500) ms. On stationary Gaussian pseudo-data (one surrogate treated as data and tested against 19 surrogates of itself; 184 epochs) the plain rank test rejects at p <= 0.05 in 32 % of epochs at (4, 8) ms and 5 to 13 % at the other pairs, instead of 5 %. (`ksg_corrected_controls_summary.csv`)
3. **Corrected statistic.** For each series the non-Gaussian part D = KSG - Gaussian-copula value is computed, and the excess is D(data) - mean D(surrogates). On the stationary pseudo-data its median over subjects is -0.002 to +0.003 bits at the five pairs from (8, 31) ms on (Wilcoxon p = 0.28 to 0.77, n = 10), so it is calibrated there. At (4, 8) ms it is -0.012 bits (p = 0.027): that pair is excluded from interpretation.
4. **Result (gaussianized null, corrected; `ksg_corrected_group_tests.csv`).** The data carry more information than a stationary Gaussian process with the same rank autocorrelation, in every subject:

| Lag pair (ms) | Gaussian-copula total (bits) | plain excess (bits) | corrected excess, total | corrected, R | corrected, S | subjects > 0 (total) | corrected / Gaussian total | envelope control, total | stationary control, total |
|---|---|---|---|---|---|---|---|---|---|
| 4, 8 | 3.079 | 0.146 | 0.049 | 0.049 | -0.004 | 10/10 | 2% | 0.007 | -0.012 |
| 8, 31 | 1.531 | 0.086 | 0.062 | 0.042 | 0.018 | 10/10 | 4% | 0.024 | -0.002 |
| 16, 62 | 0.862 | 0.075 | 0.060 | 0.040 | 0.019 | 10/10 | 7% | 0.025 | 0.003 |
| 31, 125 | 0.442 | 0.065 | 0.057 | 0.039 | 0.019 | 10/10 | 13% | 0.020 | 0.003 |
| 62, 250 | 0.219 | 0.064 | 0.060 | 0.040 | 0.020 | 10/10 | 27% | 0.023 | 0.000 |
| 125, 500 | 0.093 | 0.065 | 0.063 | 0.034 | 0.021 | 10/10 | 65% | 0.019 | 0.003 |

   Wilcoxon p = 0.002 (the minimum for n = 10) and q = 0.002 for total, R and S at each of the five pairs from (8, 31) ms on. Per stage, 25 of 25 stage x pair tests of total are significant (n = 8 to 10). The AR(p) null gives the same corrected excess of total (0.062 and 0.060 bits at (8, 31) and (16, 62) ms; 0.059 at (125, 500) ms).
5. **The excess is roughly the same at every lag pair** (0.05 to 0.06 bits), so it is small relative to total at short lags (4 to 13 % up to (31, 125) ms) and large relative to total at long lags (27 % at (62, 250) ms, 65 % at (125, 500) ms), where linear information is small.
6. **Amplitude nonstationarity accounts for part of it.** A Gaussian surrogate multiplied by the epoch's own 2-s amplitude envelope, tested against its own surrogates, shows a corrected excess of 0.019 to 0.025 bits (10/10 subjects positive at each pair), against 0.049 to 0.069 bits for the real data on the same 184 epochs: 35 to 42 % of it. For synergy the envelope control reaches 0.010 to 0.015 bits against 0.015 to 0.020 for the data. Across the 899 epochs the corrected excess of total correlates with the envelope's coefficient of variation within subject: median rho 0.39 to 0.72, 10/10 subjects positive at each pair from (8, 31) ms on. (`ksg_excess_vs_nonstationarity.csv`)
7. **Statement for the paper.** A model-free estimator detects temporal dependence that the Gaussian-copula atoms miss, in all 10 subjects. It is not specific to a lag pair. Slow amplitude modulation of an otherwise linear Gaussian process reproduces 35 to 42 % of it, and 60 to 81 % of its synergy part. The data do not support a lag-specific nonlinear signature. These numbers are provisional in the sense of the subsample above.

![Figure 9. Non-Gaussian excess of KSG information over surrogates per subject, and the same statistic for two control processes]({{artifact:afca4475-ed11-4bb0-bdb8-b203bd70c619}})

## 5. Amplitude drift (Pedro S4) and the delta "double dissociation" (Pedro S5) (Step 4)

### 5.1 What per-epoch copula normalisation is invariant to
Simulation: 184 AR(p) models fitted to real kept C3 epochs (10 subjects, 32 to 40 per stage), 90-s realisations, middle 30 s analysed, paired comparison with the unmodified realisation, 6 lag pairs. (`invariance_sim_summary.csv`, `invariance_sim_family_ranges.csv`, `invariance_sim_gain_by_pair.csv`)

1. Scale, offset, polarity: largest relative change of any atom 8e-12 (floating-point level).
2. Strictly monotone transforms (cube, tanh, exp, signed square root): exactly 0.
3. Slow multiplicative envelope inside the epoch: not invariant. For mild modulation (gain ramp to 1.5, or 25 % sinusoidal modulation) the median absolute change of total is 0.5 % at (4, 8) ms rising to 15 % at (125, 500) ms, and of S 1 % to 31 %. For strong modulation (gain ramp to 10, step x4, 90 % sinusoidal modulation) the median absolute change of total reaches 12 % at (4, 8) ms and 34 % at (125, 500) ms; S changes by up to 61 % in the median, and S/(S+R) by up to 0.06 in the median.
4. Slow additive drift: the rank transform gives no protection. Added after filtering, a sinusoidal drift of 1 SD raises total information by a median of 5 % (at (4, 8) ms) to 946 % (at the longest pair), at any drift frequency from 0.02 to 2 Hz. Added before the pipeline, the 0.5 Hz high-pass removes it: for a 5-SD drift the largest change of total over all epochs and pairs is 0.02 % at 0.05 Hz, 0.02 % at 0.1 Hz and 0.7 % at 0.2 Hz; a linear trend of up to 20 SD per epoch changes nothing. At 0.35 Hz the median change is 30 % at the worst pair, and from 0.5 Hz on the drift passes.

**Exact statement for the paper.** "Within each 30-s epoch the samples are replaced by their normal scores. The estimate is therefore exactly invariant to any strictly monotone, time-invariant transformation of the amplitude of that epoch (gain, offset, polarity, compressive or expansive nonlinearity), and hence to amplitude differences between epochs, recordings and electrodes. It is not invariant to changes within an epoch. Additive drifts slower than about 0.2 Hz are removed by the 0.5 Hz high-pass filter, not by the rank transform. Slow multiplicative changes of amplitude inside an epoch are not removed: moderate changes (up to 50 %) alter total information by a median of 1.4 % or less at lags up to 62 ms and by a median of 15 % at the longest lags, and alter synergy by a median of up to 31 %." The v1 phrase "unaffected by slow amplitude drifts" should be replaced by this.

![Figure 10. Change of total information and synergy under amplitude manipulations, and under additive drift before or after the high-pass]({{artifact:76164881-12ba-4394-9b9d-7425e85905ec}})

### 5.2 The v1 double dissociation is reproduced by the no-dependence null
v1 design re-run on C3, whole night: 30-s windows, 6 bins, plug-in MMI, sources shifted by (1, 2), (2, 6), (4, 10) windows; per target window the mean over lag pairs. (`s5_v1_correlations.csv`)

| | Wake, observed | Wake, no-dependence null | N3, observed | N3, no-dependence null |
|---|---|---|---|---|
| Spearman rho of S/(S+R) with delta fraction, pooled over windows | -0.36 (n = 975 windows) | -0.41 (n = 1255) | -0.02 (n = 773) | -0.11 (n = 900) |
| per subject: median rho (subjects with rho < 0) | -0.28 (10/10) | -0.38 (10/10) | -0.03 (5/8) | -0.13 (6/8) |

- v1 reported -0.39 in Wake and +0.04 in N3. The re-run gives -0.36 and -0.02. With sources taken from same-stage windows at least 10 min away, where no dependence is possible, the same computation gives -0.41 and -0.11.
- Mechanism: in both the observed and the null computation the plug-in "R" and "S" each rise with the delta fraction of the target window (pooled rho 0.41 to 0.47 for R, 0.28 to 0.69 for S), because slow activity lowers the effective sample size and raises the plug-in bias. Their ratio falls with delta in Wake and is flat in N3.
- **The v1 double dissociation is a property of the estimator bias.**

### 5.3 Within-stage relation in v2
Per subject and stage (at least 20 kept C3 epochs), Spearman rho between S/(S+R) and delta fraction, tested across subjects; FDR over 28 lag pairs x 5 stages. (`s5_v2_within_stage_summary.csv`)

- Wake (n = 10): 26/28 lag pairs significant; median rho from -0.79 to 0.59, negative at 25/28.
- N3 (n = 8): 8/28 significant; median rho from -0.49 to 0.55, negative at the shortest pairs and positive at 22/28.
- N2 (n = 10): 22/28; N1 (n = 6): 19/28; REM (n = 9): 15/28.
- The relation is spectral: S/(S+R) computed from the raw autocorrelation function of the epoch (its power spectrum, no rank transform) correlates with the copula value at a median rho of 0.95 (lowest cell 0.82), and shows the same within-stage relation to delta (median rho from -0.79 to 0.61 in Wake).
- On the 15 lag pairs where both atoms are above 5 times the floor: Wake 15/15 significant, all 15 medians negative (-0.79 to -0.19); N3 7/15 significant, medians -0.49 to 0.45.
- So a within-stage relation survives in v2 where the atoms are above the floor, and it is what the spectrum predicts: in Wake, epochs with more delta are more redundancy-dominated.

![Figure 11. Within-stage correlation of S/(S+R) with delta fraction: v1 design against its no-dependence null, and v2 design on the lag grid]({{artifact:e1caf9c3-80a5-4506-825b-023751c4dd8b}})

## 6. Temporal PID against established EEG metrics (Step 5)

C3, 10 subjects, 6,728 kept epochs. Standard metrics (11): tau_e, tau_int, LZc, aperiodic exponent, relative delta/theta/alpha/sigma/beta/gamma power, AR predictive information. All are scale-free, like tPID.

### 6.1 Correlation structure (within subject, summarised over n = 10)
- The 8-lag predictive information correlates with the aperiodic exponent at median rho 0.96, relative gamma -0.97, LZc -0.94, relative beta -0.91, AR predictive information 0.83, relative delta 0.77, tau_e 0.70.
- S/(S+R) at (16, 62) ms: strongest with relative delta (-0.52) and tau_e (-0.52); within stage -0.37 and -0.40. (`metrics_corr_summary.csv`)

### 6.2 How much of each tPID measure do the standard metrics predict?
Leave-one-subject-out R2 on each held-out subject, relative to that subject's own mean; median over the 10 subjects, then summarised over the 28 primary lag pairs. (`metrics_predict_tpid_r2_summary.csv`)

| tPID measure | gradient boosting R2: median over 28 lag pairs (min to max) | ridge R2: median (min to max) |
|---|---|---|
| total | 0.99 (0.73 to 0.99) | 0.93 (0.70 to 0.97) |
| unique U1 | 0.99 (0.02 to 0.99) | 0.94 (0.01 to 0.97) |
| redundancy R | 0.92 (0.21 to 0.99) | 0.81 (-0.10 to 0.96) |
| synergy S | 0.73 (0.09 to 0.95) | 0.41 (-0.33 to 0.84) |
| co-information / total | 0.66 (0.24 to 0.94) | 0.57 (0.01 to 0.88) |
| NuMIT quantile of R | 0.74 (0.11 to 0.99) | 0.66 (0.01 to 0.98) |
| NuMIT quantile of S | 0.50 (0.09 to 0.99) | 0.23 (-0.01 to 0.98) |
| S/(S+R) | 0.45 (0.03 to 0.93) | 0.28 (0.06 to 0.82) |

- The 8-lag predictive information: R2 = 0.98 (gradient boosting), 0.96 (ridge); the 8-lag O-information: 0.99 and 0.90.
- Total information and the raw atoms at short lags are almost fully predicted. The balance measures at long lags are not: S/(S+R) has R2 = 0.52 at (31, 125) ms and 0.03 at (125, 500) ms.

![Figure 12. Cross-validated R2 of tPID measures predicted from the standard metrics, on the lag grid]({{artifact:bf4aab91-596a-41f1-b5f0-b75d741dfd96}})

### 6.3 Stage classification (five stages, leave-one-subject-out, C3)
Mean over the 10 held-out subjects. sub-5 has only Wake and N2 on C3; its scores are computed on those two classes. (`stage_classification_summary.csv`, `stage_classification_paired_tests.csv`)

| Features (n) | logistic regression: balanced accuracy / macro-F1 | gradient boosting: balanced accuracy / macro-F1 |
|---|---|---|
| standard metrics (11) | 0.682 / 0.588 | 0.601 / 0.577 |
| rank ACF (29) | 0.671 / 0.586 | 0.624 / 0.580 |
| tPID atoms (112) | 0.654 / 0.567 | 0.579 / 0.561 |
| tPID normalised (112) | 0.636 / 0.578 | 0.590 / 0.571 |
| tPID all (224) | 0.639 / 0.573 | 0.591 / 0.575 |
| standard + tPID (235) | 0.660 / 0.580 | 0.593 / 0.574 |
| standard + rank ACF (40) | 0.680 / 0.593 | 0.633 / 0.593 |

- Standard + tPID against standard alone, logistic regression: mean difference -0.022, 1/10 subjects higher, Wilcoxon p = 0.084. Gradient boosting: mean difference -0.008, 4/10 subjects higher, Wilcoxon p = 0.846.
- tPID alone against standard alone, logistic regression: mean difference -0.043, 2/10 subjects higher, Wilcoxon p = 0.105.
- tPID against the rank autocorrelation values it is computed from, logistic regression: mean difference -0.032, 3/10 subjects higher, Wilcoxon p = 0.084.
- Standard + rank ACF against standard alone, gradient boosting: mean difference +0.032, 8/10 subjects higher, Wilcoxon p = 0.020 (uncorrected; logistic regression: mean difference -0.002, 6/10 subjects higher, Wilcoxon p = 1.000).
- Other channels (logistic regression, balanced accuracy, standard / tPID / both): F3 0.677 / 0.667 / 0.670; F4 0.684 / 0.659 / 0.674; C4 0.678 / 0.625 / 0.628; O1 0.659 / 0.626 / 0.641; O2 0.650 / 0.629 / 0.649. Adding tPID never raises the mean.

![Figure 13. Balanced accuracy of five-stage classification per held-out subject for four feature sets (logistic regression, C3)]({{artifact:fdbc21b4-d7e4-48f3-b4fd-8e4c91ad7d88}})

### 6.4 What temporal PID adds and what it does not
**Does not add:**
1. Stage discrimination. 224 tPID features do not classify sleep stages better than 11 standard metrics, alone or in combination, in any of the six channels.
2. Information beyond the autocorrelation function. With the Gaussian-copula estimator every atom is a function of three values of the rank autocorrelation function. The rank ACF at the same lags classifies at least as well.
3. A measure of total temporal dependence that differs from existing ones. Total information is predicted by standard metrics with R2 of 0.99 and is the mirror image of LZc.

**Does add:**
1. A lag-resolved description of how predictive information is distributed between two past samples: whether the far sample repeats the near one (redundancy), or becomes informative only jointly with it (synergy). The balance measures are only partly captured by the standard metrics at lags of 62 ms and more (R2 0.03 to 0.80 for S/(S+R), co-information/total and NuMIT S at near lags of 62 ms and more).
2. A reading of the slow oscillation in information terms: in N3 the far sample at a quarter period is uninformative alone and informative jointly, and the lag at which this happens tracks the dominant slow frequency.
3. Amplitude-scale invariance by construction, with the limits stated in section 5.1.

## 7. Responses to Pedro's sleep comments

| Comment | Action | Result | Where |
|---|---|---|---|
| S1: what was the 30-s block shuffle testing? | Dropped. Replaced by four nulls with stated hypotheses: (a) far-window floor: "the estimator returns this when no dependence is possible"; (b) gaussianized and AR(p) surrogates: "a stationary linear-Gaussian process with the same rank autocorrelation"; (c) filtered white noise: "no temporal structure before filtering"; (d) NuMIT: "a random Gaussian system with the same total information". | (a) defines which lag pairs are interpretable; (b) rejected in 10/10 subjects, partly through amplitude nonstationarity; (c) lags of 4-8 ms are filter-dominated; (d) used as one of the normalisations. | Sections 2, 4; Figs 2, 3, 9 |
| S2: all atoms rise together because their sum tracks entropy rate / LZ | Tested directly. | Confirmed: within-subject rho of predictive information with LZc = -0.94; raw atoms correlate with total at most lag pairs. | Section 3.2; Figs 4, 5 |
| S3: use measures robust to total information, e.g. S/R | Stage statistics for S/(S+R), co-information/total, atom shares, NuMIT quantiles, with agreement between them. | Normalised measures still separate stages, lag-specifically. On interpretable pairs N3 is more redundancy-dominated than Wake. Balance measures agree with each other; NuMIT S and S/total form a second family. | Section 3.3; Figs 6, 7, 8 |
| S4: make "unaffected by slow amplitude drifts" precise | Simulations on 184 EEG-like signals. | Exact invariance to monotone time-invariant amplitude transforms only. Additive drift is removed by the 0.5 Hz high-pass, not by ranks. Within-epoch gain changes alter the atoms. | Section 5.1; Fig 10 |
| S5: where does the double dissociation come from? | v1 design re-run with a no-dependence null. | Reproduced by the null: Wake -0.36 observed vs -0.41 null; N3 -0.02 vs -0.11. It is estimator bias. In v2 a within-stage relation exists and follows from the spectrum. | Sections 5.2, 5.3; Fig 11 |

## 8. Figures

1. [sleep_fig01_screening.png]({{artifact:4a8c2187-20ce-49c0-9f29-45f49736a0cb}}) / [sleep_fig01_screening.pdf]({{artifact:da54ff6e-825d-4d68-9b7b-a1cc4ad4eb59}}): Artefact screening keeps 88 % of epoch-channels and brings every no-dependence floor below 0.03 bits.
2. [sleep_fig02_signal_to_floor.png]({{artifact:2be26b52-4d63-43f6-8ab4-0055722e7374}}) / [sleep_fig02_signal_to_floor.pdf]({{artifact:8bfb5944-3de6-4b70-8c2c-ead087288e7d}}): Total information exceeds the floor at all primary lag pairs; redundancy and synergy only on subsets, and nothing at the 1-2 s control lags.
3. [sleep_fig03_filter.png]({{artifact:9373eab8-f21d-46ab-8a72-4d34eb972a9a}}) / [sleep_fig03_filter.pdf]({{artifact:8f8c06ab-f6cd-436c-9e2e-1a29466e6db7}}): The band-pass filter creates a quarter to a half of total information at the 4-8 ms pair and under 8 % at longer adjacent pairs; the low-pass edge matters in Wake, not in N3.
4. [sleep_fig04_atoms_by_stage.png]({{artifact:dfc8bbb3-9a82-4360-8782-afc3a3475b20}}) / [sleep_fig04_atoms_by_stage.pdf]({{artifact:cf28b0a4-414a-4d50-a19c-7749ec0ec384}}): Total information is largest in N3 and smallest in Wake and N1 at every adjacent lag pair up to (31, 62) ms, and the raw atoms follow the same ordering at most pairs.
5. [sleep_fig05_total_vs_lzc.png]({{artifact:451041bd-350c-41ce-b371-5f8abf1c6e6e}}) / [sleep_fig05_total_vs_lzc.pdf]({{artifact:43a9be87-2317-4a03-ba35-f64f2961a22a}}): Total information falls as Lempel-Ziv complexity rises (within-subject rho -0.94), and raw atoms rise with total at most lag pairs.
6. [sleep_fig06_sfrac_maps.png]({{artifact:86ef7243-5180-4517-88c9-e9b783c48891}}) / [sleep_fig06_sfrac_maps.pdf]({{artifact:647bef85-b703-4991-ba3e-bae7412d3b16}}): The synergy fraction S/(S+R) depends on the lag pair and on stage; N3 has a band of high values at a far lag of 250 ms.
7. [sleep_fig07_n3_vs_wake_normalised.png]({{artifact:6d0b8baa-dfd6-4b2f-bcf7-1d1f538246da}}) / [sleep_fig07_n3_vs_wake_normalised.pdf]({{artifact:8db2d998-bb27-4d68-b03f-f135bf0a5d94}}): Normalised measures separate N3 from Wake in a lag-specific way; S/(S+R), co-information/total and NuMIT R agree, NuMIT S differs at some pairs.
8. [sleep_fig08_topography.png]({{artifact:5bb25572-f1f4-494a-bd03-09b5bbaa1b45}}) / [sleep_fig08_topography.pdf]({{artifact:d0fe0b50-472e-4d1c-954f-e57667019380}}): The far-lag columns of the N3-Wake contrast of S/(S+R) replicate in all six channels; the short-lag block differs between frontal and occipital channels.
9. [sleep_fig09_ksg_excess.png]({{artifact:afca4475-ed11-4bb0-bdb8-b203bd70c619}}) / [sleep_fig09_ksg_excess.pdf]({{artifact:44f1a4da-90cb-418a-91cd-a2411411d24d}}): A model-free estimator finds 0.05-0.06 bits beyond the rank autocorrelation function in every subject, and amplitude nonstationarity reproduces about 40 % of it.
10. [sleep_fig10_invariance.png]({{artifact:76164881-12ba-4394-9b9d-7425e85905ec}}) / [sleep_fig10_invariance.pdf]({{artifact:d7f39d26-4e59-4e59-8ee4-b88779292b90}}): Invariance is exact for monotone amplitude transforms only; slow additive drift is removed by the high-pass filter, not by the rank transform.
11. [sleep_fig11_delta_dissociation.png]({{artifact:e1caf9c3-80a5-4506-825b-023751c4dd8b}}) / [sleep_fig11_delta_dissociation.pdf]({{artifact:b2ac6954-2b6a-410f-ab7a-64dfacef529a}}): The v1 relation between S/(S+R) and delta power is reproduced by the no-dependence null; the v2 relation is lag-specific and tested across subjects.
12. [sleep_fig12_predictability.png]({{artifact:bf4aab91-596a-41f1-b5f0-b75d741dfd96}}) / [sleep_fig12_predictability.pdf]({{artifact:d9dbb51a-317f-4fcd-8ffc-4b588b69bba1}}): Standard metrics predict total information almost fully and the balance between synergy and redundancy only partly at long lags.
13. [sleep_fig13_classification.png]({{artifact:fdbc21b4-d7e4-48f3-b4fd-8e4c91ad7d88}}) / [sleep_fig13_classification.pdf]({{artifact:d1b97ea1-2b6c-4810-a1de-ff7d52dbad98}}): tPID features do not improve five-stage classification over standard metrics.

## 9. Exclusions

1. Epoch-channels rejected by the screen: 6,703 of 55,734 ([screening_table.csv]({{artifact:891fa3ae-2c82-4d44-8045-7af306c0da9a}}) gives counts per subject x channel x stage and reason).
2. Subject x channel x stage cells with fewer than 5 kept epochs. On C3: sub-3 N1 (4 epochs), sub-5 N1 (2), N3 (0), REM (0).
3. Lag pair (4, 8) ms is excluded from the interpretation of the surrogate test (not calibrated) and flagged as filter-dominated everywhere.
4. Lag pairs with an atom below 5 times the floor are reported but flagged as not interpretable for that atom (`interpretable_lag_pairs_C3.csv`).
5. No subject and no recording was excluded as a whole.

## 10. Limitations

1. With the Gaussian-copula estimator the atoms are functions of the rank autocorrelation function. The sleep results are therefore statements about the spectrum expressed in information terms. Section 6 shows they add no stage-discriminative information.
2. Estimator bias differs between stages (the floor is 5 times larger in N3 than in Wake), so stage differences of atoms near the floor are not interpretable; they are significant even at the 1-2 s control lags.
3. Lags of 4 and 8 ms are shaped by the 60 Hz low-pass. The long-lag pattern of the normalised measures depends on the 0.5 Hz high-pass: with 1 Hz the sign of the N3-Wake contrast of S/(S+R) changes at 12 of 28 lag pairs.
4. Redundancy is at the floor wherever the far lag is 250 ms. S/(S+R) there says "the far sample alone is uninformative"; its exact value is limited by the floor.
5. The PID is the minimum-mutual-information one. Co-information and total information are PID-independent; R, S and S/(S+R) are not. The NuMIT null ignores the stationarity constraint of the temporal setting.
6. n = 10 subjects (9 for N3, 8 to 9 for N1 and REM on C3). Screening removed 28 % of C3 epochs, unevenly: sub-5 C3 keeps 11 %, sub-3 C3 36 %. One dataset, one scorer.
7. The surrogate test rests on 899 epochs of one channel. KSG without a Theiler window is biased on autocorrelated data; only differences between data and matched surrogates are interpreted. The envelope control uses a 2-s resolution; faster amplitude modulation (spindles, K-complexes, alpha bursts) is not separated from nonlinear dynamics.
8. Epochs are treated as stationary for 30 s. The surrogate result shows that this is not strictly true.
9. The filter-band sensitivity, the v1 re-run and the metric comparison were done on C3 (classification also on the other channels, with one classifier).
10. Classification uses one channel at a time and epoch-wise features without temporal context; it is a comparison between feature sets, not a sleep stager.

## 11. Issues found in the `tpid` package (not edited; worked around in the scripts)

1. `tpid.gaussianized_surrogate`: the docstring says the Gaussian-copula tPID is "unchanged by construction". Measured on 899 epochs, the surrogates' Gaussian-copula total is lower than the data's by a median of 0.8 to 2.5 % depending on the lag pair. Two causes: `tpid_gaussian` re-applies the rank transform to the surrogate, whose marginal is no longer exactly Gaussian, and phase randomisation preserves the circular periodogram, not the non-circular autocorrelation estimate. Consequence: a plain data-versus-surrogate rank test is anti-conservative (false-positive rate 32 % at lags (1, 2), 5 to 13 % at the other five pairs, 184 pseudo-data epochs). Workaround: compare KSG minus Gaussian-copula values (`sleep_v2_06d_ksg_corrected.py`). The toy track should check whether it relies on the docstring's claim.
2. `tpid.ksg_mi` has no Theiler window (documented). With 2,000 random time points of a 30-s EEG epoch the bias is large at long lags (KSG total 0.26 bits on Gaussian surrogates where the Gaussian value is 0.10 at lags (32, 128)).
3. `tpid.far_window_floor` returns NaN for every epoch of a label whose epochs are all within `min_sep` of each other (11 of 289 cells here). Expected behaviour, but the caller has to handle it.
4. `tpid.ar_surrogate` with BIC order up to 30 does not reproduce the autocorrelation of 256 Hz EEG beyond about 100 ms (Gaussian-copula total 33 % lower at lags (32, 128)).
5. `tpid.metrics.gaussian_predictive_info` recomputes the autocorrelation for every candidate order. `sleep_v2_05a_metrics.py` uses one Levinson-Durbin recursion that returns the same order and value (checked on 3 epochs) and is about 30 times faster.

## 12. Methods (ready for the paper)

**Data.** Overnight polysomnography from 10 healthy adults (OpenNeuro ds005555, sub-1 to sub-10; 3.4 to 8.9 h per recording, 256 Hz). Six EEG derivations were analysed (F3, F4, C3, C4, O1, O2). Sleep stages were taken from the human scoring in 30-s epochs (Wake, N1, N2, N3, REM); 9,289 scored epochs in total (409 to 1,070 per subject).

**Preprocessing.** Each channel was band-pass filtered at 0.5-60 Hz (4th-order Butterworth, applied forward and backward as second-order sections) and notch filtered at 50 and 60 Hz (second-order IIR notch, Q = 30, forward and backward). The signal was cut into the scored 30-s epochs (7,680 samples).

**Artefact screening.** Screening was applied per epoch and channel in this order. (1) Non-EEG signal: more than 50 % of the raw samples at the two most frequent values, or SD below 1 uV. (2) Amplitude: peak-to-peak amplitude of the filtered epoch above 500 uV. (3) Narrow spectral lines: in the periodogram of the filtered epoch (1/30 Hz resolution, 2-58 Hz) a bin was a line if it exceeded 20 times the median of the bins within +-1 Hz; a line frequency was persistent for a recording and channel if it was a line in more than 5 % of all epochs (dilated by +-0.067 Hz); the epoch was rejected if the power of persistent lines in excess of the local median exceeded 1 % of its power between 0.5 and 62 Hz. (4) No-dependence floor: the epoch was rejected if the mean squared sample-aligned correlation between its normal scores and those of all kept epochs at least 10 min away exceeded 0.02. After screening, the stage-level no-dependence floor (below) of every subject, channel and stage was below 0.03 bits. Of 55,734 epoch-channels, 49,031 (88.0 %) were kept; rules 1 to 3 removed 398, 2,253 and 4,052, rule 4 none. Subject x channel x stage cells with fewer than 5 kept epochs were not analysed. All analyses were repeated without screening as a sensitivity analysis.

**Temporal PID.** Within each epoch the samples were replaced by their normal scores (rank r, score = Phi^-1((r - 0.5)/N), N = 7,680; Gaussian-copula normalisation). The biased sample autocorrelation function rho(k) of the scores was computed for lags k = 0 to 512 samples. For two lags l1 < l2, the mutual informations between the present X_t and the sources X_(t-l1) and X_(t-l2) follow in closed form from rho(l1), rho(l2) and rho(l2 - l1): I1 = -1/2 log2(1 - rho(l1)^2), I2 = -1/2 log2(1 - rho(l2)^2), I12 = -1/2 log2(1 - R^2) with R^2 = (rho(l1)^2 + rho(l2)^2 - 2 rho(l1) rho(l2) rho(l2 - l1)) / (1 - rho(l2 - l1)^2). Atoms were defined with the minimum-mutual-information redundancy: R = min(I1, I2), U1 = I1 - R, U2 = I2 - R, S = I12 - max(I1, I2). Derived measures were the synergy fraction S/(S+R), the co-information I1 + I2 - I12 = R - S (independent of the PID) and its ratio to I12, the shares of each atom in I12, and the NuMIT quantiles of R and S (the quantile of the observed atom among 20,000 random Gaussian two-source systems with the same total information; Liardi et al. 2025). The primary lag grid was 1, 2, 4, 8, 16, 32, 64 and 128 samples (3.9 to 500 ms; 28 lag pairs). Lags of 256 and 512 samples (1 and 2 s) were computed as a negative control and are reported separately. For each epoch the predictive information I(X_t; X_(t-1), ..., X_(t-128)) over the eight primary lags and the O-information of the nine variables were computed from the 9 x 9 lagged correlation matrix. Units are bits.

**No-dependence floor.** For each kept epoch the same computation was run with the two sources replaced by the sample-aligned normal scores of two other kept epochs of the same stage, each at least 20 epochs (10 min) away from the target and from each other; the result was averaged over 5 random draws. No dependence is possible at these offsets, so the result is the estimator's bias under the same marginal smoothness. A lag pair was called interpretable for an atom when the ratio of the stage-mean atom to the stage-mean floor, taken as the median over subjects, was at least 5 in every stage.

**Filter attribution.** White Gaussian noise (400 epochs) was passed through the identical pipeline; the resulting atoms are the information created by the filter. The EEG analysis was repeated on C3 with pass-bands of 0.5-45, 0.5-100 and 1-60 Hz.

**Statistics.** The value of a subject in a stage was the mean over that subject's kept epochs. Stage effects were tested per channel, measure and lag pair with a Friedman test over the five stages (subjects with all five stages) and with two-sided Wilcoxon signed-rank tests for all ten pairs of stages (subjects with both stages; minimum n = 6). P values were corrected with the Benjamini-Hochberg procedure within channel across lag pairs x measures (omnibus) and lag pairs x measures x contrasts (pairwise). Effect sizes are Kendall's W and the matched-pairs rank-biserial correlation. C3 was the primary channel; the other channels were analysed separately and never pooled. Relations between measures across epochs were computed within subject (Spearman) and summarised across subjects.

**Test for structure beyond the autocorrelation function.** On channel C3, up to 20 kept epochs per subject and stage were drawn at random with a fixed seed (899 epochs; 46 subject x stage cells). For six lag pairs ((1,2), (2,8), (4,16), (8,32), (16,64), (32,128) samples) the three mutual informations were estimated with the Kraskov-Stoegbauer-Grassberger estimator (algorithm 1, k = 4, maximum norm) on the normal scores at 2,000 randomly chosen time points, for the epoch and for 19 surrogates of each of two kinds: phase-randomised normal scores, and realisations of an AR(p) model fitted to the normal scores (Yule-Walker; order by BIC, at most 30). The same time points were used for an epoch and its surrogates. Because phase randomisation changed the Gaussian-copula information of the surrogates slightly (median -0.8 to -2.5 %), the test statistic was the difference between the KSG and the Gaussian-copula estimate, D, compared between the epoch and the mean of its surrogates. Subject means of this excess were tested against zero across subjects (Wilcoxon signed-rank, FDR over stages x lag pairs x measures). Calibration was checked on 184 epochs by treating one surrogate as data, and the contribution of amplitude nonstationarity by multiplying that surrogate by the epoch's amplitude envelope (RMS of the normal scores in 2-s windows with 50 % overlap, linearly interpolated, mean 1).

**Invariance simulations.** AR(p) models (BIC order, at most 30) were fitted to 184 kept C3 epochs (up to 4 per subject and stage). For each model a 90-s realisation was passed through the pipeline and the middle 30 s analysed, with and without (i) a change of scale, offset or polarity, (ii) a strictly monotone transform, (iii) a multiplicative envelope within the epoch (linear gain ramp to 1.5, 2, 4 or 10; gain step of 2 or 4; sinusoidal gain of depth 0.25, 0.5 or 0.9 at 1/30 or 0.1 Hz), (iv) an additive sinusoidal drift (0.02 to 2 Hz, amplitude 1 or 5 SD) or linear trend (1, 5 or 20 SD per epoch), added before the pipeline or after filtering.

**Comparison with established metrics.** For every kept epoch we computed the lag at which the autocorrelation function of the filtered signal first falls below 1/e, the integrated autocorrelation up to its first zero crossing, the normalised Lempel-Ziv complexity (LZ76) of the median-binarised epoch, the aperiodic exponent (specparam, fixed mode, 1-45 Hz, Welch spectrum with 4-s segments, at most 6 peaks), the relative power in delta (0.5-4 Hz), theta (4-8), alpha (8-13), sigma (11-16), beta (16-30) and gamma (30-45) bands as fractions of 0.5-45 Hz power, and the linear-Gaussian predictive information of an AR(p) fit (Yule-Walker, BIC order, at most 40), which equals a constant minus the Gaussian entropy rate. Each tPID measure was predicted from these 11 metrics with ridge regression (penalty chosen by generalised cross-validation on the training subjects) and with histogram gradient boosting (200 iterations), leaving one subject out; R^2 was computed on the held-out subject. Five-stage classification used multinomial logistic regression (C = 1, class-balanced) and histogram gradient boosting (200 iterations, class-balanced), leaving one subject out, with median imputation and standardisation fitted on the training subjects only. Feature sets were the 11 standard metrics; tPID atoms (log10 of R, U1, U2, S plus 1e-5; 28 lag pairs); tPID normalised measures (S/(S+R), co-information/total, NuMIT quantiles); both tPID sets; the rank autocorrelation at the 29 lags that enter the atoms; and combinations. Balanced accuracy and macro-averaged F1 per held-out subject were compared between feature sets with Wilcoxon signed-rank tests (n = 10).

**Software.** Python 3.11; NumPy, SciPy, pandas, MNE (EDF reading), scikit-learn 1.9, specparam 2.0, antropy; the `tpid` package of this project. Scripts: `scripts/paper/sleep_v2_*.py`.

## 13. Files

- Per-epoch results (repository, not saved as artifacts): `results/paper_v2/sleep/per_epoch/sub-<i>_tpid.npz` (arrays epochs x 6 channels x 45 lag pairs: I1, I2, total, R, U1, U2, S, NuMIT quantiles; per epoch x channel: screening reason, 8-lag predictive information, TC, DTC, O-information, floor atoms for the screened and the unscreened set) and `sub-<i>_metrics.npz` (21 standard metrics per epoch x channel). Screening features and rank autocorrelation functions (lags 0 to 512): `results/paper_v2/sleep/cache/sub-<i>_passA.npz`, `sub-<i>_passA2.npz`.
- All summary tables: [sleep_v2_all_tables.zip]({{artifact:aabc94c1-b2bc-4c76-a879-47d6e503385e}}) (58 files; the most used ones are also saved individually).
- Scripts: [sleep_v2_scripts.zip]({{artifact:b4a3534b-2769-4b89-bbad-13aca2447242}}). Run order: `sleep_v2_01_screen_features.py`, `01b_line_fraction`, `02_compute`, `02b_filter_attribution`, `03_summarise`, `04_stage_stats`, `05a_metrics`, `04b_s2_s3`, `06_ksg_surrogates`, `06b_ksg_stats`, `06c_ksg_controls`, `06d_ksg_corrected`, `07_invariance_sim`, `08_delta_dissociation`, `09_metric_comparison`, `11_extra_tables`, `10_figures`, `10b_figures`.
