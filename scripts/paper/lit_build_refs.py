"""Build the verified bibliography and positioning notes for the temporal-PID paper (literature track).

Inputs (results/paper_v2/literature/records/): Crossref and OpenAlex records retrieved on 2026-11-10,
arXiv and dataset records, the claims table and the notes template.
Outputs (results/paper_v2/literature/): refs.bib, refs_unverified.bib, refs_verification.csv,
positioning_notes.md, unverified_items.md.
No network access is needed; every bibliographic field is read from the saved records.
"""
import csv, html, json, os, re, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(REPO, "results", "paper_v2", "literature")
REC = os.path.join(OUT, "records")

def load(name):
    with open(os.path.join(REC, name), encoding="utf-8") as f:
        return json.load(f)

MASTER = load("master_keys.json")
CR = load("crossref_records.json")
OA = load("openalex_records.json")
ARX = load("arxiv_records.json")
DS = load("dataset_records.json")
CLAIMS = load("claims.json")

# ---- manual corrections, each documented in refs_verification.csv (caveats column)
AUTHOR_FIX = {
    # Crossref and OpenAlex list only the first author; list taken from the article PDF (first page)
    "gramfort2013meg": [("Alexandre", "Gramfort"), ("Martin", "Luessi"), ("Eric", "Larson"), ("Denis A.", "Engemann"),
                        ("Daniel", "Strohmeier"), ("Christian", "Brodbeck"), ("Roman", "Goj"), ("Mainak", "Jas"),
                        ("Teon", "Brooks"), ("Lauri", "Parkkonen"), ("Matti", "H\u00e4m\u00e4l\u00e4inen")],
    # Crossref splits the names wrongly ("Ryan" / "G. James")
    "james2018dit": [("Ryan G.", "James"), ("Christopher J.", "Ellison"), ("James P.", "Crutchfield")],
    # Crossref gives family "Doyne Farmer", given "J."; OpenAlex raw name is "J. Doyne Farmer"
    "theiler1992testing": [("James", "Theiler"), ("Stephen", "Eubank"), ("Andr\u00e9", "Longtin"), ("Bryan", "Galdrikian"), ("J. Doyne", "Farmer")],
}
JOURNAL_FIX = {"eneuro": "eNeuro"}
PAGES_FIX = {}  # article numbers missing in Crossref are read from the OpenAlex record (biblio.first_page)
NOTE = {
    "mediano2025toward": "Preprint: arXiv:2109.13186 (2021), titled 'Towards an extended taxonomy of information dynamics via Integrated Information Decomposition'",
    "rosas2016understanding": "Preprint: arXiv:1509.04555",
    "mediano2023spectrally": "eLife reviewed preprint; no version of record found on 2026-11-10",
    "cover2005elements": "2nd edition",
    "faes2022new": "Preprint: arXiv:2202.04179",
    "mediano2022integrated": "Preprint: arXiv:2106.10211",
}

def clean(s):
    s = html.unescape(re.sub(r"<[^>]+>", "", s or ""))
    s = s.replace("\u2010", "-").replace("\u2011", "-")   # typographic hyphens stored by some publishers
    return " ".join(s.split())

def tex(s):
    """Escape LaTeX specials; keep UTF-8 letters (use biber or inputenc utf8)."""
    s = clean(s)
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("#", "\\#"), ("_", "\\_")):
        s = s.replace(a, b)
    s = s.replace("<", "{\\textless}").replace(">", "{\\textgreater}")
    return s.replace("\u2013", "--").replace("\u2014", "---")

def year_of(m):
    for k in ("published-print", "published-online", "issued"):
        v = m.get(k)
        if v and v.get("date-parts") and v["date-parts"][0] and v["date-parts"][0][0]:
            return int(v["date-parts"][0][0])
    return None

def fix_case(name, force=False):
    return name.title() if name.isupper() and (force or len(name) > 3) else name

def authors_of(key, m):
    if AUTHOR_FIX.get(key):
        return AUTHOR_FIX[key]
    out = []
    for a in m.get("author") or []:
        fam0 = clean(a.get("family") or a.get("name") or "")
        upper = fam0.isupper() and len(fam0) > 3          # record stored in capitals (e.g. Danker-Hopfe 2009)
        fam = fix_case(fam0)
        giv = fix_case(clean(a.get("given") or ""), force=upper)
        out.append((giv, fam))
    return out

def pages_of(key, m):
    if key in PAGES_FIX:
        return PAGES_FIX[key]
    p = m.get("page") or m.get("article-number")
    if not p:
        b = (OA.get(key) or {}).get("biblio") or {}
        fp, lp = b.get("first_page"), b.get("last_page")
        p = fp if (fp and (not lp or lp == fp)) else (f"{fp}-{lp}" if fp else None)
    return p.replace("-", "--") if p and re.fullmatch(r"\d+-\d+", p) else p

def entry(kind, key, fields):
    lines = [f"@{kind}{{{key},"]
    for k, v in fields:
        if v not in (None, ""):
            lines.append(f"  {k:<13} = {{{v}}},")
    lines.append("}")
    return "\n".join(lines)

def bib_from_crossref(key):
    m = CR[key]
    typ = m.get("type")
    au = " and ".join((f"{tex(f)}, {tex(g)}" if g else tex(f)) for g, f in authors_of(key, m))
    title = "{" + tex((m.get("title") or [""])[0]) + "}"
    ct = [clean(c) for c in (m.get("container-title") or [])]
    journal = JOURNAL_FIX.get(ct[0], ct[0]) if ct else None
    f = [("author", au), ("title", title)]
    if typ == "journal-article":
        kind = "article"
        b = (OA.get(key) or {}).get("biblio") or {}
        num = m.get("issue") or (b.get("issue") if not m.get("volume") else None)
        f += [("journal", tex(journal)), ("year", year_of(m)), ("volume", m.get("volume") or b.get("volume")),
              ("number", num.replace("-", "--") if num else None), ("pages", pages_of(key, m))]
    elif typ in ("book", "monograph"):
        kind = "book"
        f += [("publisher", tex(m.get("publisher"))), ("year", year_of(m)), ("series", tex(journal) if journal else None), ("isbn", (m.get("ISBN") or [None])[0])]
    elif typ == "book-chapter":
        kind = "incollection"
        f += [("booktitle", tex(ct[-1]) if ct else None), ("series", tex(ct[0]) if len(ct) > 1 else None), ("publisher", tex(m.get("publisher"))),
              ("year", year_of(m)), ("pages", pages_of(key, m))]
    elif typ == "proceedings-article":
        kind = "inproceedings"
        f += [("booktitle", tex(journal)), ("year", year_of(m)), ("pages", pages_of(key, m)), ("publisher", tex(m.get("publisher")))]
    elif typ == "posted-content":
        kind = "misc"
        f += [("howpublished", "eLife (reviewed preprint)" if "elife" in m["DOI"].lower() else tex(m.get("publisher"))), ("year", year_of(m))]
    else:
        raise ValueError((key, typ))
    f += [("doi", m["DOI"]), ("note", NOTE.get(key))]
    return entry(kind, key, f)

def split_name(full):
    parts = full.split()
    return " ".join(parts[:-1]), parts[-1]

def bib_arxiv(key, aid, extra_note=None, kind="misc"):
    e = ARX[aid]
    au = " and ".join(f"{tex(f)}, {tex(g)}" for g, f in map(split_name, e["authors"]))
    f = [("author", au), ("title", "{" + tex(e["title"]) + "}"), ("year", e["published"][:4]),
         ("eprint", aid), ("archiveprefix", "arXiv"), ("howpublished", f"arXiv:{aid}"), ("note", extra_note)]
    return entry(kind, key, f)

EXTRA = {}
EXTRA["williams2010nonnegative"] = bib_arxiv("williams2010nonnegative", "1004.2515")
EXTRA["gutknecht2025shannon"] = bib_arxiv("gutknecht2025shannon", "2504.15779", "Preprint")
e = ARX["2102.00218"]
EXTRA["pakman2021estimating"] = entry("inproceedings", "pakman2021estimating", [
    ("author", " and ".join(f"{tex(f)}, {tex(g)}" for g, f in map(split_name, e["authors"]))),
    ("title", "{" + tex(e["title"]) + "}"), ("booktitle", "Advances in Neural Information Processing Systems (NeurIPS 2021)"),
    ("year", "2021"), ("eprint", "2102.00218"), ("archiveprefix", "arXiv"), ("note", "arXiv:2102.00218")])
d = DS["1.1.1"]
EXTRA["lopezlarraz2025bitbrain"] = entry("misc", "lopezlarraz2025bitbrain", [
    ("author", " and ".join(f"{tex(f)}, {tex(g)}" for g, f in map(split_name, d["authors"]))),
    ("title", "{" + tex(d["title"]) + "}"), ("year", d["publication_date"][:4]), ("howpublished", "OpenNeuro, dataset ds005555, version 1.1.1"),
    ("doi", d["doi"].replace("https://doi.org/", "")), ("note", "Dataset")])
EXTRA_META = {
    "williams2010nonnegative": dict(title=ARX["1004.2515"]["title"], authors=ARX["1004.2515"]["authors"], year=2010, venue="arXiv (cs.IT)", doi="arXiv:1004.2515", url="https://arxiv.org/abs/1004.2515", source="arXiv API"),
    "gutknecht2025shannon": dict(title=ARX["2504.15779"]["title"], authors=ARX["2504.15779"]["authors"], year=2025, venue="arXiv", doi="arXiv:2504.15779", url="https://arxiv.org/abs/2504.15779", source="arXiv API; OpenAlex and Crossref title search (no journal version)"),
    "pakman2021estimating": dict(title=ARX["2102.00218"]["title"], authors=ARX["2102.00218"]["authors"], year=2021, venue="NeurIPS 2021 (arXiv journal_ref)", doi="arXiv:2102.00218", url="https://arxiv.org/abs/2102.00218", source="arXiv API"),
    "lopezlarraz2025bitbrain": dict(title=d["title"], authors=d["authors"], year=int(d["publication_date"][:4]), venue="OpenNeuro (dataset ds005555 v1.1.1)", doi=d["doi"].replace("https://doi.org/", ""), url=d["doi"], source="OpenAlex record; doi.org handle (registered " + d["handle_timestamp"][0][:10] + "); local BIDS sidecars"),
}

ORDER = list(CLAIMS.keys())
LEVEL = {"FT": "full text read", "AB": "abstract read", "REC": "bibliographic record only"}

def meta(key):
    if key in EXTRA_META:
        return EXTRA_META[key]
    m = CR[key]; o = OA[key]
    au = [f"{g} {f}".strip() for g, f in authors_of(key, m)]
    ct = [clean(c) for c in (m.get("container-title") or [])]
    venue = JOURNAL_FIX.get(ct[0], ct[0]) if ct else (clean(m.get("publisher")) + (" (reviewed preprint)" if m.get("type") == "posted-content" else " (book)"))
    if m.get("type") == "book-chapter" and len(ct) > 1:
        venue = ct[-1]
    b = o.get("biblio") or {}
    vol = m.get("volume") or b.get("volume"); iss = m.get("issue") or (b.get("issue") if not m.get("volume") else None); pg = pages_of(key, m)
    loc = (vol or "") + (f"({iss})" if iss else "") + (f":{pg}" if pg else "")
    src = "Crossref record + OpenAlex record (title, first author and author count agree)"
    if key == "gramfort2013meg":
        src = "Crossref + OpenAlex records; author list from article PDF"
    if key == "theiler1992testing":
        src = "Crossref + OpenAlex records; last author's name order from OpenAlex"
    return dict(title=clean((m.get("title") or [""])[0]), authors=au, year=year_of(m), venue=venue, loc=loc, doi=m["DOI"],
                url="https://doi.org/" + m["DOI"].replace("(", "%28").replace(")", "%29"), source=src,
                oa_year=o.get("publication_year"), retracted=bool(o.get("is_retracted")))

def short_cite(key):
    md = meta(key)
    fams = []
    for a in md["authors"]:
        if key in EXTRA_META:
            fams.append(a.split()[-1])
        else:
            pass
    if key not in EXTRA_META:
        fams = [f for g, f in authors_of(key, CR[key])]
    if len(fams) == 1: who = fams[0]
    elif len(fams) == 2: who = f"{fams[0]} & {fams[1]}"
    else: who = f"{fams[0]} et al."
    return f"[{who} {md['year']} \u00b7 {key}]({md['url']})"

def main():
    os.makedirs(OUT, exist_ok=True)
    # ---------- refs.bib
    parts = ["% refs.bib for the temporal-PID paper. Built by scripts/paper/lit_build_refs.py from records retrieved 2026-11-10.",
             "% Every entry was resolved in Crossref and OpenAlex (journal items), the arXiv API (preprints) or OpenAlex + doi.org (dataset).",
             "% Use biber/biblatex or \\usepackage[utf8]{inputenc}: author names keep UTF-8 characters.", ""]
    for key in ORDER:
        parts.append(EXTRA[key] if key in EXTRA else bib_from_crossref(key)); parts.append("")
    with open(os.path.join(OUT, "refs.bib"), "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    # ---------- refs_unverified.bib
    unv = r"""% NOT verified in a scholarly database. Do not merge into refs.bib before checking against a physical or official copy.
@incollection{miller1955note,
  author    = {Miller, George A.},
  title     = {{Note on the bias of information estimates}},
  booktitle = {Information Theory in Psychology: Problems and Methods},
  editor    = {Quastler, Henry},
  publisher = {Free Press},
  address   = {Glencoe, IL},
  year      = {1955},
  pages     = {95--100},
  note      = {UNVERIFIED: no DOI; no Crossref or OpenAlex record found; fields from secondary citations}
}

@manual{berry2015aasm,
  author       = {Berry, Richard B. and Brooks, Rita and Gamaldo, Charlene E. and Harding, Susan M. and Lloyd, Robin M. and Marcus, Carole L. and Vaughn, Bradley V.},
  title        = {{The AASM Manual for the Scoring of Sleep and Associated Events: Rules, Terminology and Technical Specifications, Version 2.2}},
  organization = {American Academy of Sleep Medicine},
  address      = {Darien, IL},
  year         = {2015},
  note         = {UNVERIFIED: no DOI; title and version as given in the ds005555 README; author list from secondary citations}
}
"""
    with open(os.path.join(OUT, "refs_unverified.bib"), "w", encoding="utf-8") as f:
        f.write(unv)
    # ---------- refs_verification.csv
    with open(os.path.join(OUT, "refs_verification.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "title", "first_author", "n_authors", "year", "venue", "volume_issue_pages", "doi", "source_used_to_verify",
                    "content_check", "claim_supported", "caveats", "retraction_flag"])
        for key in ORDER:
            md = meta(key); lvl, claim, cav = CLAIMS[key]
            extra = ""
            if md.get("oa_year") and md["oa_year"] != md["year"]:
                extra = f" OpenAlex gives year {md['oa_year']} (online date); Crossref issue year {md['year']} used."
            w.writerow([key, md["title"], md["authors"][0] if md["authors"] else "", len(md["authors"]), md["year"], md["venue"], md.get("loc", ""),
                        md["doi"], md["source"], LEVEL[lvl], claim, (cav + extra).strip(), "none" if not md.get("retracted") else "RETRACTED"])
    # ---------- positioning_notes.md
    with open(os.path.join(REC, "positioning_notes_template.md"), encoding="utf-8") as f:
        t = f.read()
    t = re.sub(r"\{\{c:([a-z0-9]+)\}\}", lambda mm: short_cite(mm.group(1)), t)
    with open(os.path.join(OUT, "positioning_notes.md"), "w", encoding="utf-8") as f:
        f.write(t)
    # ---------- unverified_items.md
    u = """# Items that could not be verified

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
"""
    with open(os.path.join(OUT, "unverified_items.md"), "w", encoding="utf-8") as f:
        f.write(u)
    print("entries:", len(ORDER))

if __name__ == "__main__":
    main()
