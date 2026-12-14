"""Step 3 statistics: excess of KSG tPID on the data over linear-Gaussian surrogates, with subjects as the unit.

Input: ksg_surrogates_per_epoch.csv (declared subsample, see sleep_v2_06_ksg_surrogates.py).
Per epoch, lag pair, null (gs = gaussianized surrogate, ar = AR(p)) and measure (total, R, S, S/(S+R)):
  excess = KSG(data) - mean KSG(19 surrogates);  z = excess / SD(surrogates);  rank p-values (1 + #)/(1 + 19).
Per subject x stage: mean excess, mean z, fraction of epochs with one-sided rank p <= 0.05 (expected 0.05 under H0).
Across subjects: Wilcoxon signed-rank test of the subject means against 0 for every stage x lag pair x measure, and for
the mean over a subject's stages; Benjamini-Hochberg FDR across stage x lag pair x measure within each null.
Agreement between KSG and Gaussian-copula estimates on the data is reported per lag pair.
Outputs (results/paper_v2/sleep/): ksg_excess_subject_stage.csv, ksg_excess_group_tests.csv, ksg_vs_gaussian_agreement.csv
"""
import os, sys, warnings, numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleep_v2_common as C

MEAS = ["total", "R", "S", "S_frac"]
NULLS = ["gs", "ar"]


def per_epoch(df):
    df = df.copy()
    for nul in NULLS:
        for k in MEAS:
            df[f"{nul}_{k}_excess"] = df[f"ksg_{k}"] - df[f"{nul}_{k}_mean"]
            df[f"{nul}_{k}_z"] = df[f"{nul}_{k}_excess"] / df[f"{nul}_{k}_sd"]
            n = df[f"{nul}_{k}_n_surr"]; ge = df[f"{nul}_{k}_n_ge"].where(df[f"{nul}_{k}_n_ge"] >= 0)
            df[f"{nul}_{k}_p_greater"] = (1 + ge) / (1 + n); df[f"{nul}_{k}_p_less"] = (1 + n - ge) / (1 + n)
    return df


def subject_stage(df):
    rows = []
    for (sub, stage, l1, l2), g in df.groupby(["subject", "stage", "l1", "l2"]):
        for nul in NULLS:
            for k in MEAS:
                rows.append(dict(subject=sub, stage=stage, l1=l1, l2=l2, null=nul, measure=k, n_epochs=int(g[f"{nul}_{k}_excess"].notna().sum()),
                                 ksg_data_mean=g[f"ksg_{k}"].mean(), surr_mean=g[f"{nul}_{k}_mean"].mean(), excess_mean=g[f"{nul}_{k}_excess"].mean(),
                                 z_mean=g[f"{nul}_{k}_z"].replace([np.inf, -np.inf], np.nan).mean(),
                                 frac_p_greater_le_05=(g[f"{nul}_{k}_p_greater"] <= 0.05).mean(), frac_p_less_le_05=(g[f"{nul}_{k}_p_less"] <= 0.05).mean()))
    return pd.DataFrame(rows)


def group_tests(ss):
    rows = []
    allst = ss.groupby(["subject", "l1", "l2", "null", "measure"]).agg(excess_mean=("excess_mean", "mean"), z_mean=("z_mean", "mean"),
            frac_p_greater_le_05=("frac_p_greater_le_05", "mean"), frac_p_less_le_05=("frac_p_less_le_05", "mean"),
            ksg_data_mean=("ksg_data_mean", "mean"), surr_mean=("surr_mean", "mean"), n_epochs=("n_epochs", "sum")).reset_index()
    allst["stage"] = "all_stages"
    for (stage, l1, l2, nul, k), g in pd.concat([ss, allst]).groupby(["stage", "l1", "l2", "null", "measure"]):
        v = g.excess_mean.dropna().values
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = stats.wilcoxon(v)[1] if len(v) >= 6 and np.any(v != 0) else np.nan
        rows.append(dict(stage=stage, l1=l1, l2=l2, l1_ms=1e3 * l1 / C.FS, l2_ms=1e3 * l2 / C.FS, null=nul, measure=k, n_subjects=len(v),
                         n_epochs_total=int(g.n_epochs.sum()), ksg_data_median=g.ksg_data_mean.median(), surr_median=g.surr_mean.median(),
                         excess_median=np.median(v), excess_min=v.min(), excess_max=v.max(), n_subjects_pos=int((v > 0).sum()),
                         rel_excess_median=np.median(v / g.dropna(subset=["excess_mean"]).surr_mean.abs().values),
                         z_median=g.z_mean.median(), frac_epochs_p_greater_le_05=g.frac_p_greater_le_05.mean(),
                         frac_epochs_p_less_le_05=g.frac_p_less_le_05.mean(), p_wilcoxon=p))
    out = pd.DataFrame(rows); out["q"] = np.nan
    for (nul, is_all), idx in out.groupby(["null", out.stage == "all_stages"]).groups.items():
        p = out.loc[idx, "p_wilcoxon"]; ok = p.notna()
        out.loc[p.index[ok], "q"] = multipletests(p[ok], method="fdr_bh")[1]
    return out


def agreement(df):
    rows = []
    for (l1, l2), g in df.groupby(["l1", "l2"]):
        for k in MEAS:
            a, b = g[f"ksg_{k}"], g[f"gc_{k}"]; ok = a.notna() & b.notna()
            per = g[ok].groupby("subject").apply(lambda s: stats.spearmanr(s[f"ksg_{k}"], s[f"gc_{k}"])[0])
            rows.append(dict(l1=l1, l2=l2, measure=k, n_epochs=int(ok.sum()), n_subjects=int(per.notna().sum()),
                             spearman_pooled=stats.spearmanr(a[ok], b[ok])[0], pearson_pooled=np.corrcoef(a[ok], b[ok])[0, 1],
                             spearman_subject_median=per.median(), spearman_subject_min=per.min(),
                             ksg_mean=a[ok].mean(), gc_mean=b[ok].mean(), mean_diff_ksg_minus_gc=(a[ok] - b[ok]).mean(),
                             gs_surr_ksg_mean=g[f"gs_{k}_mean"].mean(), ar_surr_ksg_mean=g[f"ar_{k}_mean"].mean()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    df = per_epoch(pd.read_csv(os.path.join(C.OUT, "ksg_surrogates_per_epoch.csv")))
    ss = subject_stage(df); ss.to_csv(os.path.join(C.OUT, "ksg_excess_subject_stage.csv"), index=False)
    group_tests(ss).to_csv(os.path.join(C.OUT, "ksg_excess_group_tests.csv"), index=False)
    agreement(df).to_csv(os.path.join(C.OUT, "ksg_vs_gaussian_agreement.csv"), index=False)
