# Literature track summary (temporal-PID paper)

Temporal PID decomposes a two-lag truncation of active information storage, so its total is bounded by the entropy of the present minus the entropy rate, and its Gaussian atoms are functions of the autocorrelation function. The literature therefore places it alongside, not apart from, intrinsic timescales, spectral slope, band power and Lempel-Ziv complexity. The closest precedent is Goodwell & Kumar (2019, J. Hydrometeorology), who relate the current state of one binary precipitation series to two of its own lagged histories; no application of lag-pair PID to a neural signal was found.

## Deliverables

- `refs.bib`: 118 BibTeX entries, each resolved in Crossref and OpenAlex (114 items), the arXiv API (3 items) or OpenAlex plus doi.org (1 dataset).
- `refs_verification.csv`: one row per entry with the source used, the level of content check (16 full text, 67 abstract, 35 record only), the claim supported and caveats. Retraction flags: 0.
- `positioning_notes.md`: positioning against the five metric families, the works Pedro named, prior art and the novelty statement; every statement carries a BibTeX key.
- `unverified_items.md` and `refs_unverified.bib`: what could not be verified, with suggested entries kept out of the main bibliography.
- `lit_build_refs.py` and `literature_records.zip`: builder script (repo `scripts/paper/lit_build_refs.py`) and the saved database records it reads (repo `results/paper_v2/literature/records/`).
- `noisy_sine_gaussian_check.csv` and `noisy_sine_gaussian_check_summary.csv`: closed-form Gaussian atoms for a noisy sine, used for one sentence in the band-power note.

## Works Pedro named

1. Rosas et al. 2016 (Entropy 18(2):38): Markov chains carry no synergy. arXiv v1 Section V-B, Corollary 12, Eq. (72), read in full; Corollary 6 in the published article (from a search snippet of the publisher page).
2. Faes et al. 2022 (IEEE Trans. Signal Process. 70:5766-5777): O-information rate with spectral expansion; identification inferred because the hyperlink is lost.
3. Mediano et al. 2022 (Chaos 32:013115): integrated information of Kuramoto oscillators as a function of the integration timescale (Fig. 5).
4. Kraskov et al. 2004 (Phys. Rev. E 69:066138). The paper linked as "like we did here" is not recoverable; verified KSG-family examples are Wollstadt et al. 2017 and Faes et al. 2015.
5. NuMIT confirmed: Liardi et al. 2025, PLoS Comput. Biol. 21(11): e1013629, published 5 November 2025.
6. PhiID status: published, Mediano et al. 2025, PNAS 122(39): e2423297122.

## Points for the lead

1. Novelty must be worded around the lag-pair map, the closed-form link to the autocorrelation function, the inference protocol and the sleep-EEG application, not around "first PID of a signal's own lags". The Goodwell and Kumar papers need a full-text read first (publisher access failed).
2. Dataset citation: López-Larraz et al., OpenNeuro ds005555. Version 1.1.1 is entered; the snapshot actually downloaded is unconfirmed. Scoring followed AASM manual version 2.2 according to the README; that manual has no DOI.
3. Closed-form check (period 32 samples, noise variance 0.5, lags 1 to 40): maximum S = 0.1112 bits at 6 lag pairs of odd multiples of T/8; maximum S with either lag at a quarter period = 0.0149 bits. The v1 statement that synergy peaks at quarter-period delays does not hold for the Gaussian estimator.
4. Miller (1955) and the AASM manual v2.2 are not in `refs.bib`.
