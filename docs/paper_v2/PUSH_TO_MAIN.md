# Getting the paper-v2 work onto `main`

Written on 14 December 2026. The files are all in this folder; they have not been committed or pushed. This note
describes the state of the repository and the commands that put them on GitHub `main` without overwriting anything.
Delete this file and `files_to_commit.txt` after the push if you do not want them in the repository.

## State found on 14 December 2026

- GitHub `main` is at commit `8f06d086` (23 June 2026, merge of pull request #1 from `claude/jovial-boyd-76daca`).
  It contains none of `tpid/`, `scripts/paper/`, `results/paper_v2/`, `paper/`, `docs/paper_v2/`.
- This working folder corresponds to commit `918e3c4f` (6 April 2026) and is behind `main`:
  - 18 files that are on `main` do not exist here;
  - `.gitignore`, `requirements.txt` and `docs/EEG_SLEEP_TEMPORAL_PID.md` are older versions that match earlier commits;
  - five files match no commit and so hold changes that exist only here:
    `docs/TEMPORAL_INTEGRATION_FRAMEWORK.md`, `scripts/pid/eeg_sleep_compute.py`, `scripts/pid/eeg_sleep_extra_figs.py`,
    `scripts/pid/eeg_sleep_plot.py`, `scripts/pid/toy_examples.py`. On `main` these were rewritten in June. Copies of the
    local versions are in `archive/v1_2026-04/` and are part of the commit below.
- This comparison was made on file contents. The branch that is checked out here, staged changes and unpushed commits
  could not be inspected; check them in step 1.
- `.gitignore` on `main` ignores `results/` and `paper/`. `docs/paper_v2/gitignore_for_main.txt` is the version of
  `main` with that block changed, so that `results/paper_v2/` and `paper/` can be tracked while the per-epoch caches and
  `paper/response_to_*.md` stay out. Step 3 copies it over `.gitignore` (the `.gitignore` in this folder is still the
  April version). Without it, step 4 refuses the paths under `results/` and `paper/`.

## What the commit contains

`files_to_commit.txt` lists the exact paths (one per line): `tpid/`, `scripts/paper/`, `results/paper_v2/` (tables and
figures), `paper/` (manuscript, figures, PDF), `docs/paper_v2/`, `requirements-paper-v2.txt`, `.gitignore`,
`archive/v1_2026-04/`, and earlier files that existed only on disk (`scripts/reports/`, `scripts/phiid/TII_eeg_sleep_*.py`,
`scripts/phiid/eeg_broadband_strategies.py`, `scripts/pid/eeg_sleep_compute-old.py`, `scripts/pid/eeg_sleep_plot-old.py`,
`report/pid_sleep_report.tex`, `report/pid_sleep_report.pdf`, `report/Temporal_PID_toy_report.pdf`).

Left out on purpose:

- `paper/response_to_pedro.md` (kept off the public repository);
- `results/paper_v2/sleep/cache/` and `results/paper_v2/sleep/per_epoch/` (165 MB; checksums in
  `results/paper_v2/LARGE_FILES_NOT_IN_GIT.csv`), `results/paper_v2/toy/_tmp/`, `results/paper_v2/toy/summary_nan_check.csv`;
- `notebooks/02_temporal_phiid_starter.py` (contains an absolute path with the Windows user name);
- raw data, `results/pid/`, `results/phiid/`, other untracked files.

## Commands (PowerShell, from the repository root)

```powershell
# 1. Check where you are. Expect "## main...origin/main [behind N]". Nothing you still need should be staged.
git status -sb

# 2. Safety pointer to the current local commit, then make the local branch equal to GitHub main.
#    "git reset" without --hard changes no file on disk.
git branch backup-before-v2-push
git fetch origin
git reset origin/main

# 3. Bring the files that were merely behind main up to date.
#    The first line restores two files that match older commits; the second restores the 18 files missing on disk.
git restore -- requirements.txt docs/EEG_SLEEP_TEMPORAL_PID.md
git ls-files --deleted | ForEach-Object { git restore -- $_ }
#    Then put the updated ignore rules in place.
Copy-Item docs\paper_v2\gitignore_for_main.txt .gitignore -Force

# 4. Stage exactly the listed paths and review. Expect about 400 lines starting with "A", one "M" for .gitignore,
#    and five unstaged " M" lines for the April files named above (leave those).
git add --pathspec-from-file=docs/paper_v2/files_to_commit.txt
git status --short | Select-String -NotMatch '^\?\?'

# 5. Commit and push.
git commit -m "Temporal PID paper v2: tpid package, analyses, results, manuscript, reproducibility docs"
git push origin main
```

After the push, the five April files still show as modified. Their content is preserved in `archive/v1_2026-04/`; run
`git restore -- <file>` on each when you want the versions of `main` in the working folder.

If step 1 shows another branch, staged changes or commits that are not on GitHub, stop and sort that out first; the
branch `backup-before-v2-push` created in step 2 keeps the local commit reachable in any case.
