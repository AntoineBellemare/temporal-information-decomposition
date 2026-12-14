"""Step 2: stage statistics of the v2 sleep tPID with subjects as the unit of inference.

Input: tpid_stage_summary.csv (screened, primary) and tpid_stage_summary_unscreened.csv (sensitivity); the value of a
subject in a stage is the mean over that subject's kept epochs of the stage (cells with < 5 epochs are absent).
For every channel, measure and lag pair:
  omnibus   Friedman test across the five stages on subjects that have all five stages; Kendall's W as effect size
  pairwise  Wilcoxon signed-rank test (two-sided, exact when there are no ties) for all 10 stage pairs on the subjects
            that have both stages (minimum n = 6); effect size = matched-pairs rank-biserial correlation
            (+1: A > B in every subject), plus median paired difference and number of subjects with A > B
Multiple comparisons: Benjamini-Hochberg FDR within each channel x screening variant x lag grid, across
lag pairs x measures (omnibus) and lag pairs x measures x contrasts (pairwise).
Channels are analysed separately (C3 primary); they are never pooled as independent observations.
Outputs (results/paper_v2/sleep/): stage_stats_omnibus.csv, stage_stats_pairwise.csv
"""
import os, sys, itertools, warnings, numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleep_v2_common as C

MEASURES = ["total", "R", "U1", "U2", "S", "S_frac", "S_frac_rom", "coinfo", "coinfo_norm", "R_share", "U_share",
            "S_share", "numit_R", "numit_S"]
CONTRASTS = list(itertools.combinations(C.STAGE_ORDER, 2))
MIN_N = 6


def col(measure):
    return measure if measure == "S_frac_rom" else f"{measure}_mean"


def rank_biserial(d):
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def wilcoxon_p(d):
    d = np.asarray(d, float)
    if np.all(d == 0):
        return 1.0, 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = stats.wilcoxon(d, alternative="two-sided")
    return float(res.pvalue), float(res.statistic)


def bh(p):
    p = np.asarray(p, float); q = np.full(len(p), np.nan); ok = np.isfinite(p)
    if ok.sum():
        q[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return q


def run(summary, variant):
    omni, pair = [], []
    for (ch, grid), g in summary.groupby(["channel", "grid"]):
        for (l1, l2), gp in g.groupby(["l1", "l2"]):
            for m in MEASURES:
                wide = gp.pivot(index="subject", columns="stage", values=col(m)).reindex(columns=C.STAGE_ORDER)
                comp = wide.dropna()
                r = dict(channel=ch, variant=variant, grid=grid, measure=m, l1=l1, l2=l2, n=len(comp), chi2=np.nan, p=np.nan, kendall_W=np.nan)
                if len(comp) >= MIN_N:
                    chi2, p = stats.friedmanchisquare(*[comp[s].values for s in C.STAGE_ORDER])
                    r.update(chi2=chi2, p=p, kendall_W=chi2 / (len(comp) * (len(C.STAGE_ORDER) - 1)))
                for s in C.STAGE_ORDER:
                    r[f"median_{s}"] = wide[s].median()
                omni.append(r)
                for a, b in CONTRASTS:
                    w = wide[[a, b]].dropna(); d = (w[a] - w[b]).values
                    r = dict(channel=ch, variant=variant, grid=grid, measure=m, l1=l1, l2=l2, contrast=f"{a}-{b}", n=len(d),
                             median_A=w[a].median(), median_B=w[b].median(), median_diff=np.median(d) if len(d) else np.nan,
                             n_pos=int((d > 0).sum()), W=np.nan, p=np.nan, rank_biserial=np.nan)
                    if len(d) >= MIN_N:
                        p, W = wilcoxon_p(d); r.update(p=p, W=W, rank_biserial=rank_biserial(d))
                    pair.append(r)
    omni, pair = pd.DataFrame(omni), pd.DataFrame(pair)
    for df in (omni, pair):
        df["q"] = np.nan
        for _, idx in df.groupby(["channel", "grid"]).groups.items():
            df.loc[idx, "q"] = bh(df.loc[idx, "p"].values)
        df["l1_ms"] = 1e3 * df.l1 / C.FS; df["l2_ms"] = 1e3 * df.l2 / C.FS
    return omni, pair


if __name__ == "__main__":
    O, P = [], []
    for variant, fn in (("screened", "tpid_stage_summary.csv"), ("unscreened", "tpid_stage_summary_unscreened.csv")):
        o, p = run(pd.read_csv(os.path.join(C.OUT, fn)), variant); O.append(o); P.append(p)
    pd.concat(O).to_csv(os.path.join(C.OUT, "stage_stats_omnibus.csv"), index=False)
    pd.concat(P).to_csv(os.path.join(C.OUT, "stage_stats_pairwise.csv"), index=False)
