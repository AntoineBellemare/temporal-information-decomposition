# Temporal PID paper (v2): project notes

Working notes of the analysis sessions of November 2026 that produced `paper/` and `results/paper_v2/`. They record
decisions, facts established along the way and open items that are not written anywhere else in the repository.
How to rerun the analyses: `docs/paper_v2/REPRODUCE.md`.

## 1. Scope and decisions

- One paper on temporal PID only; temporal PhiID is deferred to a second paper. Arc: conceptual framing, toy examples,
  relation to autocorrelation, entropy rate and Lempel-Ziv complexity, spectral slope and band power, sleep EEG.
- Before the full rerun, a cheap decisive check was run first (`v1_bias_audit.py`, `pilot_gonogo.py`). Rule kept for the
  rest of the project: gate large recomputations on a quick go/no-go test.
- Lag grid: 1, 2, 4, ..., 128 samples at 256 Hz (3.9 to 500 ms) inside each scored 30-s epoch; 256 and 512 samples
  (1 and 2 s) only as a negative control.
- Estimator: Gaussian copula as the primary estimator, KSG (k = 4) for the test of structure beyond the autocorrelation
  function, binning rejected. Redundancy function: MMI. Participants are the unit of inference. A no-dependence floor
  is reported with every result.
- Balance measures: S/(S+R) and co-information/total (the second does not depend on the decomposition).
- Comparison with spectral measures is required as one evaluation and is not framed as the central test.
- Thesis of the paper: temporal PID is a lag-resolved description with an inference protocol; with a Gaussian estimator
  it re-expresses the autocorrelation function; it adds no stage-discriminative information in sleep EEG.
- Novelty is claimed "to our knowledge"; Goodwell and Kumar 2019 (J. Hydrometeorol. 20:1649) is the closest precedent.
- Conventions: lag maps with x = far lag, y = near lag. Colours: R `#3B6FB6`, U `#7A7A7A`, S `#D1603D`, total `#222222`;
  Wake `#E0A030`, N1 `#9CC3E6`, N2 `#5B8FC9`, N3 `#1F3A6E`, REM `#8E4EA8`.
- New code lives in `tpid/` and `scripts/paper/`, outputs in `results/paper_v2/`; scripts and results of the earlier
  version were left untouched.

## 2. What happened to the first sleep analysis

- The first pipeline estimated a plug-in MMI PID over 6^3 = 216 states from whole windows shifted by the lag. Its stage
  effects are finite-sample bias scaled by the smoothness of the signal inside a window.
- On all 10 participants (C3, first 5 h) a far-window no-dependence null reproduces a median 90 to 113 % of the observed
  redundancy and 92 to 105 % of the observed synergy with 30-s windows; the null alone gives an N3/Wake ratio of 3.8 to
  4.1. With 1-s windows the bias is about 25 times larger, which is why the 1-s rerun looked stronger.
- The earlier "double dissociation" with delta power is reproduced by the null.
- The toy report is not affected (10,000 to 20,000 samples, 2 to 4 bins).
- Short-window runs found on disk: `cb93ac73` (1-s windows, lags to 20 s, 1 h, sub-1 and sub-2), `33702d14` (parameters
  only), `a256ed34` (30-s windows, lags 0.5 to 5 min, 10 participants). No full short-window run was found.

## 3. Facts about estimators that are easy to trip over

- `tpid.gaussianized_surrogate` preserves the circular, not the linear, autocorrelation function. A direct KSG
  comparison of data and surrogates rejects too often for predictable linear processes (9 of 10 realisations). Use the
  statistic KSG minus Gaussian-copula value on the same series (0 of 10); see `sleep_v2_06d_ksg_corrected.py`.
- IAAFT surrogates are not valid for copula-based estimators. KSG is used without a Theiler window, and returns about
  0.43 bits of "synergy" for independent AR(1) series with coefficient 0.99 at N = 7,680, so it must not be used for a
  far-window floor.
- Binning keeps a bias at any sample size and creates synergy in Markov processes.
- Gaussian-copula and KSG estimates are biased low for short, strongly autocorrelated series (AR(2) oscillator:
  synergy bias about -0.25 bits at N = 1,000 and -0.04 at N = 8,000).
- S/(S+R) must be masked where S + R is at the floor (0.01 bits used in the toy track).
- `phyid` returns nats for Gaussian estimates. The values labelled bits in the first PhiID toy report are nats.
- The first XOR toy values (S 0.67, R 0.25) are the noise-free period-3 orbit; with 5 % flips S = 0.714 and R = 0.
- Do not use the label `null` for a category in a CSV file (pandas reads it as missing); `null_far` is used.

## 4. Facts about the sleep data (OpenNeuro ds005555, sub-1 to sub-10)

- 256 Hz, channels PSG_F3, F4, C3, C4, O1, O2; stages in `*_acq-psg_events.tsv`, column `stage_hum`
  (0 Wake, 1 N1, 2 N2, 3 N3, 4 REM), 30-s epochs; 9,289 scored epochs.
- Artefacts: sub-4 C3 carries a 1-Hz calibration square wave instead of EEG from epoch 740 to the end; a 27.1 to
  27.8 Hz device line in sub-1 and sub-2 (all channels) and sub-5 C3; aliased mains harmonics (6, 12, 18, 24, 32, 38, 44,
  56 Hz) in sub-3 C3, sub-4 C4, sub-6 C4.
- The epoch-level screen keeps 49,031 of 55,734 epoch-channels; C3 keeps 6,728 of 9,289; participants per stage on C3:
  Wake 10, N1 8, N2 10, N3 9, REM 9.
- Lags of 4 and 8 ms are dominated by the 60-Hz low-pass. Redundancy is at the floor whenever the far lag is 250 ms.
  The floor is five times larger in N3 than in wakefulness, so stage tests of near-floor atoms are spuriously
  significant, also at the control lags. The long-lag pattern of S/(S+R) moves with the high-pass edge.

## 5. Temporal PhiID and the original "temporal integration" analysis

Summary in `results/paper_v2/phiid/temporal_phiid_assessment.md`. Two points that correct earlier notes:

- `str` appearing twice in `Causal_density` is correct (it belongs to both transfer entropies).
- `Causal_density = [U_far + S](2τ, 3τ) + [U_near + S](τ, 2τ)` of the two-lag temporal PID.

## 6. Open items before submission

1. Author list and affiliations.
2. Read the full text of Goodwell and Kumar 2019 before finalising the novelty sentence (only the abstract was read).
3. Confirm the snapshot version of ds005555 (1.1.1 is cited).
4. Reference check: 16 of 118 references were checked in full text, 67 at abstract level, 35 at record level
   (`results/paper_v2/literature/refs_verification.csv`). Miller 1955 and the AASM manual v2.2 have no DOI.
5. The identification of the null-model normalisation with NuMIT (Liardi et al. 2025) as the technique suggested in the
   comments on the first reports is an inference; `tpid.GaussianNuMIT` is a Python re-implementation of its Gaussian
   null, not the authors' MATLAB code.
6. The surrogate and power analyses are on C3 only; the envelope controls at 0.5 and 0.25 s are upper bounds.
7. Decide whether to show the 1 to 60 Hz band next to 0.5 to 60 Hz for the long-lag results.
8. Numbers in the first-draft sections that were taken from the track summaries and not rechecked independently:
   oscillator closed forms, filter shares, topography counts, invariance, agreement between normalisations,
   matched-spectrum values.
9. `paper/temporal_pid_paper_preview.md` describes the first draft and was not regenerated.
10. Leftover files `results/paper_v2/toy/_tmp/` and `results/paper_v2/toy/summary_nan_check.csv` can be deleted.
