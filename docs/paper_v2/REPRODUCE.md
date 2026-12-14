# Reproducing the temporal PID paper (v2)

This file describes how the manuscript in `paper/` and the temporal PhiID assessment in
`results/paper_v2/phiid/` were produced, in the order needed to rerun them. All paths are relative to the
repository root. Everything listed here was run in November 2026 on Windows with the environment below.

## 1. What is where

| Path | Content |
|---|---|
| `tpid/` | Package: Gaussian-copula, KSG and discrete temporal PID, surrogates, null-model normalisation, closed forms, tests |
| `scripts/paper/` | Every analysis and figure script of the paper and of the PhiID assessment |
| `results/paper_v2/` | Tables and figures written by those scripts (`audit/`, `pilot/`, `toy/`, `sleep/`, `sleep/refinement/`, `literature/`, `phiid/`) |
| `paper/` | `main.tex`, `refs.bib`, `figures/`, compiled `temporal_pid_paper.pdf`, `number_check.csv` |
| `docs/paper_v2/` | This file, project notes, the approved analysis plan |
| `archive/v1_2026-04/` | Five files of the first version as they were in April 2026 (see its README) |
| `requirements-paper-v2.txt` | Package versions used |

The scripts under `scripts/pid/`, `scripts/phiid/`, `scripts/utils/`, `scripts/validation/` and the reports under
`report/` and `docs/` belong to the earlier version of the project and are not needed for the paper. Two of them are
referred to by the PhiID assessment (Section 6).

## 2. Environment

- Python 3.11.17 (Windows 10 build 26300). Package versions: `requirements-paper-v2.txt`.
- `pip install -r requirements-paper-v2.txt`. The package `tpid` is imported from the repository root; the scripts add
  the root to `sys.path` themselves, so no installation step is needed.
- `phyid` (used only by `phiid_assess_*.py`, `phiid_tii_01_tests.py` and `toy_v2_step3_phyid_check.py`) is imported from
  a clone of <https://github.com/Imperial-MIND-lab/integrated-info-decomp> placed at `integrated-info-decomp/` in the
  repository root (ignored by git). The commit of the clone used was not recorded.
- `dit` is not used. It did not import under Python 3.11 in this environment.
- Tests: `python -m pytest tpid/tests` (10 tests).

## 3. Data

- Sleep: Bitbrain Open Access Sleep dataset, OpenNeuro `ds005555`, participants `sub-1` to `sub-10`, placed at
  `data/ds005555/sub-<i>/eeg/sub-<i>_task-Sleep_acq-psg_eeg.edf` with the matching `*_acq-psg_events.tsv`.
  The manuscript cites version 1.1.1; the snapshot of the local copy was not confirmed.
- `data/test_eeg_dsi.csv` (in the repository) is used by `phiid_tii_01_tests.py`.
- Raw data are not in the repository.

## 4. Order of the analyses

Run every script from the repository root as `python scripts/paper/<name>.py`. Each script writes into
`results/paper_v2/<track>/`; its docstring lists inputs and outputs.

### 4.1 Audit of the first sleep analysis, and pilot

1. `v1_bias_audit.py` → `results/paper_v2/audit/`
2. `pilot_gonogo.py` → `results/paper_v2/pilot/`

### 4.2 Toy track (no data needed)

1. `toy_v2_step1_theory.py`
2. `toy_v2_step2_suite.py`, `toy_v2_step2_benchmark.py`, `toy_v2_step2_nonlinear_multilag.py`, then `toy_v2_step2_figures.py`
3. `toy_v2_step3_data.py`, then `toy_v2_step3_figures.py`; optional check `toy_v2_step3_phyid_check.py`
4. `toy_v2_step4_families.py`, `toy_v2_step4_surrogate_check.py`, then `toy_v2_step4_figures.py`
5. `toy_v2_figures_v2_axes.py` (lag maps with x = far lag, y = near lag; these are the versions used in the paper)
6. `toy_v2_make_summary.py` → `results/paper_v2/toy/toy_v2_summary.md`

### 4.3 Sleep track (needs `data/ds005555`)

1. `sleep_v2_01_screen_features.py` → `sleep/cache/sub-<i>_passA.npz` (screening features, copula autocorrelation 0..512 per epoch)
2. `sleep_v2_01b_line_fraction.py` → `sleep/cache/sub-<i>_passA2.npz`
3. `sleep_v2_02_compute.py` → `sleep/per_epoch/sub-<i>_tpid.npz`; `sleep_v2_02b_filter_attribution.py`
4. `sleep_v2_03_summarise.py`, `sleep_v2_04_stage_stats.py`, `sleep_v2_04b_s2_s3.py`
5. `sleep_v2_05a_metrics.py` → `sleep/per_epoch/sub-<i>_metrics.npz`
6. `sleep_v2_06_ksg_surrogates.py`, `sleep_v2_06b_ksg_stats.py`, `sleep_v2_06c_ksg_controls.py`, `sleep_v2_06d_ksg_corrected.py`
   (the statistic reported in the paper is the corrected one of `06d`)
7. `sleep_v2_07_invariance_sim.py`, `sleep_v2_08_delta_dissociation.py`, `sleep_v2_09_metric_comparison.py`
8. `sleep_v2_10_figures.py`, `sleep_v2_10b_figures.py`, `sleep_v2_11_extra_tables.py`

### 4.4 Refinement round (Sections 5.4, 5.5 and 5.7 of the manuscript)

1. `sleep_v2_12_ksg_extended.py`, `sleep_v2_13_ksg_envelope.py`, then `sleep_v2_14_ksg_stage_stats.py`
2. `sleep_v2_15_lag_structure.py`
3. `sleep_v2_16_power_control.py`
4. `sleep_v2_17_refinement_figures.py` → `paper/figures/fig13…`, `fig14…`, `fig15…`

All tables of this round are in `results/paper_v2/sleep/refinement/`.

### 4.5 Literature

`lit_build_refs.py` rebuilds `results/paper_v2/literature/refs.bib` from the saved Crossref, OpenAlex and arXiv
records in `results/paper_v2/literature/records/`. `paper/refs.bib` is that file. Fetching new records needs network
access and an OpenAlex API key in the environment variable `OPENALEX_API_KEY`.

### 4.6 Manuscript

1. `fig01_concept.py` and `paper_collect_figures.py` fill `paper/figures/` (the second copies the figures of the toy and
   sleep tracks under the names used in `main.tex`; the mapping is the dictionary at the top of that script).
2. `paper_number_check_refinement.py` recomputes the numbers of the refinement sections from the tables and compares
   them with `main.tex`.
3. `cd paper && tectonic main.tex` (tectonic 0.15.0) writes `main.pdf`; `temporal_pid_paper.pdf` is a copy.

### 4.7 Temporal PhiID assessment

1. `phiid_assess_01_audit.py` to `phiid_assess_04_discrete.py` (no data needed beyond the `phyid` clone)
2. `phiid_assess_05a_eeg_compute.py`, `phiid_assess_05b_eeg_stats.py` (need the sleep cache of 4.3 and the raw data)
3. `phiid_tii_01_tests.py` (needs `data/test_eeg_dsi.csv`)
4. `phiid_assess_06_figure.py` → `results/paper_v2/phiid/figures/phiid_assessment_fig1.png` and `lead_identity_checks.csv`

The report is `results/paper_v2/phiid/temporal_phiid_assessment.md`.

## 5. Files that are not in git

- `results/paper_v2/sleep/cache/` and `results/paper_v2/sleep/per_epoch/` (40 files, 165 MB). They are listed with size
  and SHA-256 in `results/paper_v2/LARGE_FILES_NOT_IN_GIT.csv`, together with the script that writes each. Steps 4.3.4
  onwards, 4.4 and 4.7.2 read them; without them, start from 4.3.1 with the raw data.
- Raw data (Section 3).
- Results of the earlier version of the project (`results/pid/`, `results/phiid/`).

## 6. Relation to earlier scripts

- `phiid_tii_01_tests.py` re-implements the windowing and metric definitions of
  `scripts/phiid/temporal_integration_index_eeg.py` and reproduces its output for channel T3; it does not import it.
- `phiid_assess_04_discrete.py` refers to the processes of `scripts/phiid/toy_examples.py`.
- `v1_bias_audit.py` re-implements the estimator of the first sleep analysis (six-bin plug-in on whole windows shifted by
  the lag). The version of `scripts/pid/eeg_sleep_compute.py` that it mirrors is the one used for the report of April
  2026; the file of that name on the `main` branch was rewritten in June 2026.

## 7. What a rerun will and will not reproduce exactly

- Random numbers: by a search of the scripts, every script that draws random numbers passes an explicit seed
  (`default_rng(seed)`) or `random_state`. A full rerun was not done to confirm bit-identical output.
- Figures: the figure files in `paper/figures/` and in the `figures/` folders were drawn inside an interactive session
  that applied an additional plotting style. The scripts draw the same data with the same layout; fonts and spacing
  can differ slightly.
- `paper/number_check.csv`: rows 1 to 151 (first draft) were checked interactively and no script exists for them; the
  later rows are reproduced by `paper_number_check_refinement.py`.
- `paper/temporal_pid_paper_preview.md` is a Markdown rendering of the first draft, made with a helper that was not kept.
  It was not updated in the refinement round; the PDF supersedes it.
- Parallelism: `toy_v2_common.pmap` shards work over subprocesses; `sleep_v2_16_power_control.py` runs serially because
  process and thread pools could not be created on the machine used.
- Run times were not recorded systematically. The KSG surrogate steps (4.3.6, 4.4.1) are the slow ones; the power
  control (4.4.3) took 15 minutes.
