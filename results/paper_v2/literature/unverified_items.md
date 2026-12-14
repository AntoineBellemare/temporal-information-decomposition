# Items that could not be verified

## References kept out of refs.bib

1. Miller (1955), "Note on the bias of information estimates", in Quastler (ed.), Information Theory in Psychology. Book chapter without DOI; no record in Crossref (bibliographic query) or OpenAlex (title search). A suggested entry is in `refs_unverified.bib`. DOI-verified substitutes for plug-in bias: treves1995upward, panzeri1996analytical, panzeri2007correcting, paninski2003estimation.
2. AASM scoring manual, version 2.2 (Berry et al., 2015), the version named in the ds005555 README. No DOI. OpenAlex holds only a DOI-less record of the 2007 first edition. A suggested entry is in `refs_unverified.bib`; the DOI-bearing berry2017aasm (version 2.4 summary) is in `refs.bib`.
3. The paper behind Pedro's "Kraskov estimation (like we did here)" hyperlink. The link is absent from the plain-text e-mail export. Candidate: rosas2020reconciling (KSG through JIDT, stated for the flocking simulation only). Verified KSG-family examples on neural or physiological data: wollstadt2017breakdown, faes2015estimating.

## Statements resting on indirect evidence

1. Published location of the Markov-chain result in rosas2016understanding. Read in full in arXiv v1 (Section V-B, Corollary 12, Eq. 72). The published numbering (Corollary 6, subsection "Markov Chains") comes from a web-search snippet of the publisher page; the publisher site returned "Access Denied" to scripted requests after the domain was allow-listed, and Europe PMC was not reachable. The published section number 5.2 is inferred.
2. Identity of Pedro's "Luca Faes et al ... (spectral) timescales in O-information" (taken as faes2022new) and of his "Shannon observable" remark (taken as gutknecht2025shannon). Both hyperlinks or names are missing from the e-mail text.
3. goodwell2019changing. The abstract confirms lagged mutual information between the current state of a single binary precipitation series and two of its lagged histories. The partition of that information into unique, redundant and synergistic parts appears only in a web-search snippet of the article PDF; the full text of this paper and of goodwell2017temporal / goodwell2017tipnets could not be retrieved (publisher 403).
4. Dataset version. The local copy was downloaded on 2026-04-03 from the OpenNeuro S3 bucket without a version tag; v1.1.1 (DOI registered 2025-05-22) was the most recent "1.1.x" DOI at that date, but a v1.2.0 DOI was registered on 2025-05-21 and v1.1.2 / v1.1.3 on 2026-08-31. Confirm the snapshot before submission.
5. cover2005elements is cited for the spectral formula of the Gaussian entropy rate without the section having been checked.
6. References verified at the level of the bibliographic record only (35 of 118; column `content_check` in `refs_verification.csv`) support only what their titles state.

## Sources that were not reachable

PubMed E-utilities (eutils.ncbi.nlm.nih.gov), Europe PMC (www.ebi.ac.uk) and the DataCite API (api.datacite.org) are outside the network allow-list and were not requested; Crossref, OpenAlex, the arXiv API and doi.org covered every record. The MDPI site was allow-listed on request but refuses scripted clients.
