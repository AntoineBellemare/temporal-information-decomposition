# Temporal PID paper: LaTeX project

Compile (on a machine with tectonic or TeX Live; no LaTeX engine runs inside the analysis sandbox, so this source has NOT been compiled):

    tectonic main.tex
    # or: pdflatex main && bibtex main && pdflatex main && pdflatex main

Files
- main.tex        manuscript (12 main figures, 1 table, 13 supplementary figures)
- refs.bib        118 verified references (UTF-8 author names); 41 are cited
- figures/        figNN_*.pdf (used by LaTeX) and .png copies
- number_check.csv  151 manuscript numbers recomputed from the result tables (all match)
- temporal_pid_paper_preview.md  Markdown rendering of main.tex for quick reading
- response_to_pedro.md  point-by-point response to Pedro Mediano's comments of 1 June 2026

Static checks passed on main.tex: balanced braces, matched environments, every \cite key present in refs.bib,
every \ref defined, every figure file present. First compilation may still show layout warnings.

To complete before submission
- Author list, order, affiliations, acknowledgements, funding.
- Read the full text of Goodwell & Kumar 2019 (J Hydrometeorol 20:1649) before finalising the novelty sentence in the Introduction.
- Confirm the OpenNeuro snapshot version of ds005555 that was downloaded (refs.bib cites v1.1.1).
- Rosas et al. 2016: the Markov-chain corollary was read in the arXiv version; check its number in the journal PDF if it is to be quoted.
- The surrogate analysis (Section 5.4) is a declared subsample (C3, 899 epochs); extend it if it is to carry weight.
- Decide whether to show the 1-60 Hz band next to 0.5-60 Hz for the long-lag results (Section 5.3).

Sources of the figures: results/paper_v2/toy/figures and results/paper_v2/sleep/figures (scripts in scripts/paper/); Figure 1 is drawn by scripts/paper/fig01_concept.py.


## Update: refinement round (autocorrelation, lag structure, power) and PDF build

- `temporal_pid_paper.pdf` is compiled from `main.tex` with tectonic 0.15.0 (`tectonic main.tex` in this folder; 40 pages).
- New main-text figures (file name -> content; LaTeX numbers them by order of appearance):
  `fig14_lag_structure` (Section "What the structure over lags shows"), `fig13_beyond_acf_by_stage`
  (Section "Structure beyond the rank autocorrelation function"), `fig15_power_control` (Section "Control for signal power").
- New scripts: `scripts/paper/sleep_v2_12_ksg_extended.py`, `sleep_v2_13_ksg_envelope.py`, `sleep_v2_14_ksg_stage_stats.py`,
  `sleep_v2_15_lag_structure.py`, `sleep_v2_16_power_control.py`; tables in `results/paper_v2/sleep/refinement/`.
- `number_check.csv` has 255 rows (151 from the first draft + 104 for the refinement sections), all matching. The 104
  are recomputed by `scripts/paper/paper_number_check_refinement.py`; no script exists for the first 151.
- `temporal_pid_paper_preview.md` was not regenerated in this round; the PDF supersedes it.
- The envelope controls at 0.5 s and 0.25 s are upper bounds (the window follows slow waveforms); the power-matched
  comparison is feasible only for neighbouring stages.

## Update: correction and reproducibility (December 2026)

- Section 5.4: the share of predictive information at lags beyond 31 ms in N3 is 0.6 % (0.56 %), not 0.5 % as in the
  PDF of 22 November. `main.tex`, `number_check.csv` and `temporal_pid_paper.pdf` are corrected.
- Figures 13 to 15 are written by `scripts/paper/sleep_v2_17_refinement_figures.py`; the other figures are copied from
  the toy and sleep tracks by `scripts/paper/paper_collect_figures.py`.
- How to rerun everything: `docs/paper_v2/REPRODUCE.md`. Decisions and open items: `docs/paper_v2/PROJECT_NOTES.md`.
