"""PhiID assessment, step 5b: EEG pilot statistics (C3, kept epochs; subjects are the unit of inference).

 part "stats"     per subject x stage x tau means; group comparison of every atom / metric with the no-dependence floor
                  (paired t-test across subjects, Holm correction within stage over tau x quantities; cells need >= 5 epochs);
                  agreement between the Toeplitz route and the sample-covariance route; net integration balance
 part "classify"  does PhiID carry sleep-stage information beyond the autocorrelation values or the two-lag temporal PID?
                  Epoch-level 5-class stage classification, leave-one-subject-out (10 folds), balanced accuracy per held-out
                  subject; feature sets: 17 ACF values (all distinct lags tau, 2tau, 3tau), 96 temporal-PID atoms, 128 PhiID atoms,
                  88 aggregate metrics, and unions; gradient-boosted trees (primary; invariant to monotone transforms of the
                  features) and standardised multinomial logistic regression (secondary).
Outputs: results/paper_v2/phiid/eeg_subject_stage_means.csv, eeg_group_vs_floor.csv, eeg_group_vs_floor_counts.csv,
         eeg_route_agreement.csv, eeg_net_balance.csv, eeg_stage_classification_folds.csv, eeg_stage_classification_summary.csv
"""
import os, sys, warnings
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phiid_assess_common as PC

O = lambda name: os.path.join(PC.OUT, name)
MIN_EP = 5


def load():
    Z = np.load(O("eeg_pilot_per_epoch.npz"))
    return {k: Z[k] for k in Z.files}


def metric_array(A):
    """(n, n_tau, 16) atoms -> (n, n_tau, 11) metrics."""
    at = {k: A[..., i] for i, k in enumerate(PC.ATOMS)}; m = PC.metrics(at)
    return np.stack([m[k] for k in PC.METRIC_NAMES], -1)


def holm(p):
    p = np.asarray(p, float); out = np.full(p.shape, np.nan); ok = np.isfinite(p); idx = np.where(ok)[0]
    order = idx[np.argsort(p[idx])]; m = len(order); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i]); out[i] = min(1.0, run)
    return out


def part_stats(D):
    taus = D["taus"]; sub = D["sub"]; stage = D["stage"]
    Q = {"obs": np.concatenate([D["atoms_obs"], D["total_obs"][..., None], metric_array(D["atoms_obs"])], -1),
         "floor": np.concatenate([D["atoms_floor"], D["total_floor"][..., None], metric_array(D["atoms_floor"])], -1),
         "obs_smp": np.concatenate([D["atoms_obs_smp"], D["total_obs_smp"][..., None], metric_array(D["atoms_obs_smp"])], -1)}
    names = PC.ATOMS + ["total"] + PC.METRIC_NAMES
    kinds = ["atom"] * 16 + ["total"] + ["metric"] * 11
    has_floor = np.isfinite(D["total_floor"][:, 0])
    rows = []
    for s in np.unique(sub):
        for lab, m in [("all", sub == s)] + [(PC.STAGES[k], (sub == s) & (stage == k)) for k in range(5)]:
            m = m & has_floor
            if m.sum() < MIN_EP:
                continue
            mo, mf, ms = Q["obs"][m].mean(0), Q["floor"][m].mean(0), Q["obs_smp"][m].mean(0)
            for it, tau in enumerate(taus):
                for iq, q in enumerate(names):
                    rows.append(dict(subject=int(s), stage=lab, tau=int(tau), quantity=q, kind=kinds[iq], n_epochs=int(m.sum()),
                                     obs_bits=mo[it, iq], floor_bits=mf[it, iq], obs_sample_route_bits=ms[it, iq]))
    S = pd.DataFrame(rows); S.to_csv(O("eeg_subject_stage_means.csv"), index=False)
    g = []
    for (lab, tau, q, kind), d in S.groupby(["stage", "tau", "quantity", "kind"], sort=False):
        diff = d.obs_bits.values - d.floor_bits.values; n = len(d)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t, p = stats.ttest_1samp(diff, 0.0) if n >= 3 and np.std(diff) > 0 else (np.nan, np.nan)
        g.append(dict(stage=lab, tau=tau, quantity=q, kind=kind, n_subjects=n, mean_obs_bits=d.obs_bits.mean(), sd_obs_bits=d.obs_bits.std(ddof=1),
                      mean_floor_bits=d.floor_bits.mean(), sd_floor_bits=d.floor_bits.std(ddof=1), mean_diff_bits=diff.mean(), t=t, p=p,
                      n_subjects_obs_gt_floor=int(np.sum(diff > 0)), n_subjects_obs_negative=int(np.sum(d.obs_bits.values < 0)),
                      max_abs_obs_bits=float(np.max(np.abs(d.obs_bits.values)))))
    G = pd.DataFrame(g)
    G["p_holm"] = np.nan
    for lab in G.stage.unique():
        for fam in (["atom", "total"], ["metric"]):
            m = (G.stage == lab) & G.kind.isin(fam); G.loc[m, "p_holm"] = holm(G.loc[m, "p"].values)
    G["structurally_zero"] = G.max_abs_obs_bits < 1e-9
    G["verdict"] = np.where(G.structurally_zero, "zero", np.where((G.p_holm < 0.05) & (G.mean_diff_bits > 0), "above_floor",
                            np.where((G.p_holm < 0.05) & (G.mean_diff_bits < 0), "below_floor", "not_distinguishable")))
    G.to_csv(O("eeg_group_vs_floor.csv"), index=False)
    cnt = G.groupby(["stage", "quantity", "kind", "verdict"]).size().unstack(fill_value=0).reset_index()
    cnt.to_csv(O("eeg_group_vs_floor_counts.csv"), index=False)
    # Toeplitz route vs sample-covariance route
    r = []
    for it, tau in enumerate(taus):
        for iq, q in enumerate(names):
            x, y = Q["obs"][:, it, iq], Q["obs_smp"][:, it, iq]
            rho = stats.spearmanr(x, y)[0] if np.std(x) > 0 and np.std(y) > 0 else np.nan
            r.append(dict(tau=int(tau), quantity=q, n_epochs=len(x), median_toeplitz_bits=np.median(x), median_sample_bits=np.median(y),
                          median_abs_diff_bits=np.median(np.abs(x - y)), spearman=rho))
    pd.DataFrame(r).to_csv(O("eeg_route_agreement.csv"), index=False)
    # net integration balance: identically zero on the Toeplitz route; on the sample route compare |NIB| with the floor |NIB|
    inib = names.index("net_integration_balance"); iform = names.index("integration_formation")
    nb = []
    for it, tau in enumerate(taus):
        per = []
        for s in np.unique(sub):
            m = (sub == s) & has_floor
            per.append((np.mean(np.abs(Q["obs_smp"][m, it, inib])), np.mean(np.abs(Q["floor"][m, it, inib])), np.mean(np.abs(Q["obs_smp"][m, it, iform])),
                        np.mean(Q["obs_smp"][m, it, inib])))
        per = np.array(per); t, p = stats.ttest_1samp(per[:, 3], 0.0)
        nb.append(dict(tau=int(tau), n_subjects=len(per), max_abs_nib_toeplitz_bits=float(np.max(np.abs(Q["obs"][:, it, inib]))),
                       mean_abs_nib_sample_route_bits=per[:, 0].mean(), mean_abs_nib_floor_bits=per[:, 1].mean(),
                       mean_abs_formation_sample_route_bits=per[:, 2].mean(), ratio_abs_nib_to_abs_formation=per[:, 0].mean() / per[:, 2].mean(),
                       mean_signed_nib_sample_route_bits=per[:, 3].mean(), t_signed_nib_vs_zero=t, p_signed_nib_vs_zero=p))
    pd.DataFrame(nb).to_csv(O("eeg_net_balance.csv"), index=False)


def part_classify(D):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import balanced_accuracy_score
    from threadpoolctl import threadpool_limits
    taus = [int(t) for t in D["taus"]]; sub = D["sub"]; y = D["stage"]; n = len(y)
    lag_of = {}
    for it, tau in enumerate(taus):
        for j in range(3):
            lag_of.setdefault((j + 1) * tau, (it, j))
    acf = np.stack([D["abc"][:, it, j] for lag, (it, j) in sorted(lag_of.items())], 1)
    F = {"acf": acf, "tpid": D["tpid"].reshape(n, -1), "phiid_atoms": D["atoms_obs"].reshape(n, -1),
         "phiid_metrics": metric_array(D["atoms_obs"]).reshape(n, -1)}
    F["acf+phiid_atoms"] = np.c_[F["acf"], F["phiid_atoms"]]; F["acf+phiid_metrics"] = np.c_[F["acf"], F["phiid_metrics"]]
    F["tpid+phiid_atoms"] = np.c_[F["tpid"], F["phiid_atoms"]]
    models = {"gbt": lambda: HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_leaf_nodes=15, class_weight="balanced", random_state=0),
              "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))}
    rows = []
    for mname, mk in models.items():
        for fname, X in F.items():
            for s in np.unique(sub):
                te = sub == s
                # one OpenMP thread: multi-threaded histogram boosting is ~30x slower on this Windows host
                with warnings.catch_warnings(), threadpool_limits(limits=1, user_api="openmp"):
                    warnings.simplefilter("ignore")
                    clf = mk().fit(X[~te], y[~te]); pred = clf.predict(X[te])
                    ba = balanced_accuracy_score(y[te], pred)
                rows.append(dict(model=mname, features=fname, n_features=X.shape[1], held_out_subject=int(s), n_test_epochs=int(te.sum()),
                                 n_stages_in_test=int(len(np.unique(y[te]))), balanced_accuracy=ba, accuracy=float(np.mean(pred == y[te]))))
            pd.DataFrame(rows).to_csv(O("eeg_stage_classification_folds.csv"), index=False)
            print(mname, fname, "done", flush=True)
    R = pd.DataFrame(rows); R.to_csv(O("eeg_stage_classification_folds.csv"), index=False)
    summ = []
    for mname in models:
        for ref in ("acf", "tpid"):
            base = R[(R.model == mname) & (R.features == ref)].set_index("held_out_subject").balanced_accuracy
            for fname in F:
                v = R[(R.model == mname) & (R.features == fname)].set_index("held_out_subject").balanced_accuracy
                d = (v - base).values
                if fname == ref:
                    t = p = pw = np.nan
                else:
                    t, p = stats.ttest_1samp(d, 0.0); pw = stats.wilcoxon(d).pvalue if np.any(d != 0) else np.nan
                summ.append(dict(model=mname, features=fname, reference=ref, n_subjects=len(v), mean_balanced_accuracy=v.mean(), sd_balanced_accuracy=v.std(ddof=1),
                                 mean_diff_vs_reference=d.mean(), sd_diff=d.std(ddof=1), ci95_low=d.mean() - 2.262 * d.std(ddof=1) / np.sqrt(len(d)),
                                 ci95_high=d.mean() + 2.262 * d.std(ddof=1) / np.sqrt(len(d)), t=t, p_t=p, p_wilcoxon=pw,
                                 n_subjects_better_than_reference=int(np.sum(d > 0)), chance_level=0.2))
    pd.DataFrame(summ).to_csv(O("eeg_stage_classification_summary.csv"), index=False)


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    D = load()
    if part in ("stats", "all"):
        part_stats(D)
    if part in ("classify", "all"):
        part_classify(D)
