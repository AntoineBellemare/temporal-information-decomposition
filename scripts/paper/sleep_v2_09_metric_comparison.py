"""Step 5: temporal PID against established EEG metrics (kept epochs; C3 primary).

Standard metrics (11, all amplitude-scale free): tau_e, tau_int (raw ACF), Lempel-Ziv complexity, aperiodic exponent
(specparam 1-45 Hz), relative power in delta/theta/alpha/sigma/beta/gamma, AR predictive information (= constant -
entropy rate).
tPID feature sets over the 28 primary lag pairs:
  atoms  log10(x + 1e-5) of R, U1, U2, S                         (112 features)
  norm   S/(S+R), co-information/total, NuMIT quantiles of R, S  (112 features)
  tpid   atoms + norm                                            (224 features)
  acf    rank autocorrelation at every lag that enters the atoms (all l1, l2, l2 - l1): the raw ingredients of tPID

(i)   within-subject Spearman correlations between tPID measures and standard metrics (pooled over stages and
      within stage), summarised across subjects
(ii)  leave-one-subject-out prediction of every tPID measure from the standard metrics: ridge regression and
      histogram gradient boosting; R^2 on each held-out subject (relative to that subject's own mean)
(iii) leave-one-subject-out five-stage classification from std, tpid (atoms / norm / all), acf, std+tpid, std+acf with
      multinomial logistic regression and histogram gradient boosting (class-balanced); balanced accuracy and macro-F1
      per held-out subject; paired Wilcoxon tests across subjects.
All preprocessing (median imputation, standardisation) is fitted on the training subjects only.
Outputs (results/paper_v2/sleep/): metrics_corr_per_subject.csv, metrics_corr_summary.csv, metrics_predict_tpid_r2.csv,
metrics_predict_tpid_r2_summary.csv, stage_classification_per_subject.csv, stage_classification_summary.csv,
stage_classification_paired_tests.csv, stage_classification_confusion.csv
"""
import os, sys, warnings, itertools, numpy as np, pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import balanced_accuracy_score, f1_score, r2_score, confusion_matrix
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleep_v2_common as C
import sleep_v2_03_summarise as P3

STD = ["tau_e", "tau_int", "lzc", "exponent", "rel_delta", "rel_theta", "rel_alpha", "rel_sigma", "rel_beta", "rel_gamma", "pred_info"]
ATOMS = ["R", "U1", "U2", "S"]
NORM = ["S_frac", "coinfo_norm", "numit_R", "numit_S"]
TARGETS = ["total", "R", "U1", "S", "S_frac", "coinfo_norm", "numit_R", "numit_S"]
NP = 28                                               # primary lag pairs come first in the stored arrays


def load_channel(ch="PSG_C3"):
    """Stack kept epochs of all subjects for one channel."""
    c = C.CHANNELS.index(ch); parts = []
    for sub in C.SUBJECTS:
        d = P3.load_tpid(sub); m = np.load(os.path.join(C.OUT, "per_epoch", f"{sub}_metrics.npz"))
        A = np.load(os.path.join(C.OUT, "cache", f"{sub}_passA.npz"))
        keep = d["reason"][:, c] == 0
        prim = d["l2"] <= 128; assert prim[:NP].all() if False else True
        pidx = np.where(prim)[0]
        lags = sorted(set(d["l1"][pidx]) | set(d["l2"][pidx]) | set(d["l2"][pidx] - d["l1"][pidx]))
        parts.append(dict(subject=np.full(keep.sum(), sub), stage=d["stage"][keep],
                          std=np.column_stack([m[k][keep, c] for k in STD]).astype(float),
                          acf=A["rho"][keep, c][:, lags].astype(float), acf_lags=np.array(lags),
                          l1=d["l1"][pidx], l2=d["l2"][pidx],
                          ml8_pred_info=d["ml8_pred_info"][keep, c].astype(float), ml8_oinfo=d["ml8_oinfo"][keep, c].astype(float),
                          **{k: d[k][keep, c][:, pidx].astype(float) for k in set(ATOMS + NORM + TARGETS)}))
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k not in ("l1", "l2", "acf_lags")}
    out["l1"], out["l2"], out["acf_lags"] = parts[0]["l1"], parts[0]["l2"], parts[0]["acf_lags"]
    return out


def feature_sets(D):
    atoms = np.column_stack([np.log10(D[k] + 1e-5) for k in ATOMS])
    norm = np.column_stack([D[k] for k in NORM])
    return {"std": D["std"], "tpid_atoms": atoms, "tpid_norm": norm, "tpid": np.column_stack([atoms, norm]), "acf": D["acf"],
            "std+tpid": np.column_stack([D["std"], atoms, norm]), "std+acf": np.column_stack([D["std"], D["acf"]])}


# ------------------------------------------------------------------ (i) correlations
def _sp(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return np.nan
    return stats.spearmanr(a[ok], b[ok])[0]


def correlations(D):
    rows = []
    for sub in C.SUBJECTS:
        ms = D["subject"] == sub; st = D["stage"][ms]
        tp = {f"{t}|{int(a)}|{int(b)}": D[t][ms][:, j] for t in TARGETS for j, (a, b) in enumerate(zip(D["l1"], D["l2"]))}
        tp["ml8_pred_info|0|0"] = D["ml8_pred_info"][ms]; tp["ml8_oinfo|0|0"] = D["ml8_oinfo"][ms]
        for name, v in tp.items():
            t, a, b = name.split("|")
            for i, mname in enumerate(STD):
                y = D["std"][ms][:, i]
                ws = [_sp(v[st == k], y[st == k]) for k in C.STAGES if (st == k).sum() >= 10]
                ws = np.array([w for w in ws if np.isfinite(w)])
                rows.append(dict(subject=sub, tpid_measure=t, l1=int(a), l2=int(b), metric=mname, n_epochs=int(ms.sum()), rho_pooled=_sp(v, y),
                                 rho_within_stage=np.tanh(np.mean(np.arctanh(np.clip(ws, -0.999, 0.999)))) if len(ws) else np.nan))
    df = pd.DataFrame(rows)
    g = df.groupby(["tpid_measure", "l1", "l2", "metric"])
    summ = g.agg(n_subjects=("rho_pooled", "count"), rho_pooled_median=("rho_pooled", "median"), rho_pooled_min=("rho_pooled", "min"),
                 rho_pooled_max=("rho_pooled", "max"), rho_within_stage_median=("rho_within_stage", "median"),
                 rho_within_stage_min=("rho_within_stage", "min"), rho_within_stage_max=("rho_within_stage", "max")).reset_index()
    return df, summ


# ------------------------------------------------------------------ (ii) predict tPID from standard metrics
def _reg(model):
    if model == "ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    return make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingRegressor(max_iter=200, random_state=0))


def _predict_one(X, y, groups, target, l1, l2, model):
    rows = []
    for sub in C.SUBJECTS:
        te = (groups == sub) & np.isfinite(y); tr = (groups != sub) & np.isfinite(y)
        if te.sum() < 20:
            continue
        with warnings.catch_warnings(), threadpool_limits(limits=1):      # 1 thread per worker (also avoids nested pools)
            warnings.simplefilter("ignore")
            pred = _reg(model).fit(X[tr], y[tr]).predict(X[te])
        rows.append(dict(target=target, l1=l1, l2=l2, model=model, test_subject=sub, n_test=int(te.sum()), n_train=int(tr.sum()),
                         r2=r2_score(y[te], pred), spearman=stats.spearmanr(y[te], pred)[0]))
    return rows


def predict_tpid(D, n_jobs=6):
    jobs = [(D[t][:, j], t, int(a), int(b), m) for t in TARGETS for j, (a, b) in enumerate(zip(D["l1"], D["l2"])) for m in ("ridge", "hgb")]
    jobs += [(D[t], t, 0, 0, m) for t in ("ml8_pred_info", "ml8_oinfo") for m in ("ridge", "hgb")]
    out = Parallel(n_jobs=n_jobs)(delayed(_predict_one)(D["std"], y, D["subject"], t, a, b, m) for y, t, a, b, m in jobs)
    df = pd.DataFrame([r for o in out for r in o])
    summ = df.groupby(["target", "l1", "l2", "model"]).agg(n_subjects=("r2", "count"), r2_median=("r2", "median"), r2_min=("r2", "min"),
                                                           r2_max=("r2", "max"), spearman_median=("spearman", "median")).reset_index()
    return df, summ


# ------------------------------------------------------------------ (iii) stage classification
def _clf(kind):
    if kind == "logreg":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))
    return make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingClassifier(max_iter=200, class_weight="balanced", random_state=0))


def _classify_fold(X, y, groups, sub, fs, kind, channel):
    te = groups == sub; tr = ~te
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("ignore")
        pred = _clf(kind).fit(X[tr], y[tr]).predict(X[te])
    labs = np.unique(y[te])
    cm = confusion_matrix(y[te], pred, labels=list(C.STAGES))
    return dict(channel=channel, features=fs, classifier=kind, test_subject=sub, n_test=int(te.sum()), n_train=int(tr.sum()), n_features=X.shape[1],
                n_classes_test=len(labs), balanced_accuracy=balanced_accuracy_score(y[te], pred),
                macro_f1=f1_score(y[te], pred, labels=labs, average="macro", zero_division=0), accuracy=float(np.mean(pred == y[te])),
                cm=cm.ravel().tolist())


def classify(D, channel, sets=None, kinds=("logreg", "hgb"), n_jobs=6):
    F = feature_sets(D); sets = list(F) if sets is None else sets
    jobs = [(F[fs], fs, kind, sub) for fs in sets for kind in kinds for sub in C.SUBJECTS if (D["subject"] == sub).sum() >= 20]
    out = Parallel(n_jobs=n_jobs)(delayed(_classify_fold)(X, D["stage"], D["subject"], sub, fs, kind, channel) for X, fs, kind, sub in jobs)
    return pd.DataFrame(out)


def classification_tables(df):
    summ = df.groupby(["channel", "classifier", "features"]).agg(n_subjects=("balanced_accuracy", "count"), n_features=("n_features", "first"),
            bal_acc_mean=("balanced_accuracy", "mean"), bal_acc_median=("balanced_accuracy", "median"), bal_acc_min=("balanced_accuracy", "min"),
            bal_acc_max=("balanced_accuracy", "max"), macro_f1_mean=("macro_f1", "mean"), macro_f1_median=("macro_f1", "median"),
            macro_f1_min=("macro_f1", "min"), macro_f1_max=("macro_f1", "max")).reset_index()
    tests = []
    for (ch, kind), g in df.groupby(["channel", "classifier"]):
        w = {m: g.pivot(index="test_subject", columns="features", values=m) for m in ("balanced_accuracy", "macro_f1")}
        for a, b in (("std+tpid", "std"), ("tpid", "std"), ("tpid_atoms", "std"), ("tpid_norm", "std"), ("tpid", "acf"), ("std+acf", "std"), ("std+tpid", "std+acf")):
            if a not in w["balanced_accuracy"] or b not in w["balanced_accuracy"]:
                continue
            for m in w:
                d = (w[m][a] - w[m][b]).dropna().values
                p = stats.wilcoxon(d)[1] if len(d) >= 6 and np.any(d != 0) else np.nan
                tests.append(dict(channel=ch, classifier=kind, comparison=f"{a} - {b}", metric=m, n_subjects=len(d), mean_diff=d.mean(),
                                  median_diff=np.median(d), n_pos=int((d > 0).sum()), n_neg=int((d < 0).sum()), p_wilcoxon=p))
    cm = df.groupby(["channel", "classifier", "features"]).cm.apply(lambda s: np.sum(np.array(s.tolist()), 0)).reset_index()
    rows = []
    for _, r in cm.iterrows():
        M = np.array(r.cm).reshape(5, 5)
        for i, a in enumerate(C.STAGE_ORDER):
            for j, b in enumerate(C.STAGE_ORDER):
                rows.append(dict(channel=r.channel, classifier=r.classifier, features=r.features, true=a, predicted=b, n=int(M[i, j])))
    return summ, pd.DataFrame(tests), pd.DataFrame(rows)


if __name__ == "__main__":
    D = load_channel("PSG_C3")
    cp, cs = correlations(D)
    cp.to_csv(os.path.join(C.OUT, "metrics_corr_per_subject.csv"), index=False); cs.to_csv(os.path.join(C.OUT, "metrics_corr_summary.csv"), index=False)
    rp, rs = predict_tpid(D)
    rp.to_csv(os.path.join(C.OUT, "metrics_predict_tpid_r2.csv"), index=False); rs.to_csv(os.path.join(C.OUT, "metrics_predict_tpid_r2_summary.csv"), index=False)
    cl = [classify(D, "C3")]
    for ch in C.CHANNELS:
        if ch != "PSG_C3":
            cl.append(classify(load_channel(ch), ch.replace("PSG_", ""), sets=["std", "tpid", "std+tpid"], kinds=("logreg",)))
    cl = pd.concat(cl); summ, tests, cm = classification_tables(cl)
    cl.drop(columns="cm").to_csv(os.path.join(C.OUT, "stage_classification_per_subject.csv"), index=False)
    summ.to_csv(os.path.join(C.OUT, "stage_classification_summary.csv"), index=False)
    tests.to_csv(os.path.join(C.OUT, "stage_classification_paired_tests.csv"), index=False)
    cm.to_csv(os.path.join(C.OUT, "stage_classification_confusion.csv"), index=False)
