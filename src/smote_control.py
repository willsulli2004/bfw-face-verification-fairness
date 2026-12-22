"""
Embedding-space SMOTE control with logistic regression (Table 5, Section 7.3).

  features   |e1 - e2| on the RAW (not L2-normalised) embeddings, no scaling
  training   per subgroup 3,000 genuine + 6,000 impostor TRAIN pairs
             (pandas .sample, random_state=42); "baseline" model on those
             72,000 pairs; "smote" model after SMOTE (k=5, random_state=42)
             raises each subgroup's genuine class to 6,000 (96,000 rows)
  model      LogisticRegression(max_iter=1000, random_state=42), otherwise
             scikit-learn defaults (L2 penalty, C=1, lbfgs, with intercept)
  threshold  99th percentile of the model's P(genuine) on its OWN training
             impostor rows (1% FAR on the training subsample); accept if p >= thr
  evaluation every TEST pair; subject-level bootstrap (B = 2000, seed 42),
             and paired SMOTE-minus-baseline differences on the same resamples.

Outputs: smote_summary.csv, smote_per_subgroup.csv, smote_paired_differences.csv
"""
import warnings

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression

import common
from common import (ARCHS, OUT, SUBGROUPS, TARGET_FAR, boot_rates, ci, draw_counts, fairness, iterations,
                    load_embeddings, load_pairs, point_metrics, subject_tables)

GEN, IMP, SEED, MAX_ITER, N_BOOT, BOOT_SEED = 3000, 6000, 42, 1000, iterations(2000, 20), 42
KEYS = ["EO", "FNMR_ratio", "FMR_ratio", "FAR_gap", "FRR_gap", "DP"]


def feats(raw, i1, i2):
    return np.abs(raw[i1] - raw[i2])


def fit(X, y):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        clf = LogisticRegression(max_iter=MAX_ITER, random_state=SEED).fit(X, y)
    thr = float(np.quantile(clf.predict_proba(X[y == 0])[:, 1], 1 - TARGET_FAR))
    return clf, thr, int(clf.n_iter_[0]), any("onverge" in str(x.message) for x in w)


summ, per_sg, diffs, counts = [], [], [], None
for arch in ARCHS:
    names, _ = load_embeddings(arch)                              # makes sure the raw cache exists
    raw = np.load(common.CACHE / f"{arch}_emb.npy")               # raw float32 embeddings, same row order as names
    n2i = {n: i for i, n in enumerate(names)}
    train, test = load_pairs(arch, "train", n2i), load_pairs(arch, "test", n2i)
    df = pd.DataFrame(dict(sg=train["sg"], label=train["label"], i1=train["i1"], i2=train["i2"]))
    parts = []
    for _, g in df.groupby("sg"):                                 # subgroups in code order
        parts += [g[g.label == 1].sample(n=min(GEN, (g.label == 1).sum()), random_state=SEED),
                  g[g.label == 0].sample(n=min(IMP, (g.label == 0).sum()), random_state=SEED)]
    ts = pd.concat(parts, ignore_index=True)

    Xb, yb = feats(raw, ts.i1.to_numpy(), ts.i2.to_numpy()), ts.label.to_numpy()
    models = {"baseline": fit(Xb, yb)}
    Xs, ys = [], []
    for _, g in ts.groupby("sg"):
        Xg, yg = SMOTE(random_state=SEED, k_neighbors=5).fit_resample(
            feats(raw, g.i1.to_numpy(), g.i2.to_numpy()), g.label.to_numpy())
        Xs.append(Xg); ys.append(yg)
    Xs, ys = np.concatenate(Xs), np.concatenate(ys)
    models["smote"] = fit(Xs, ys)
    n_train = dict(baseline=(int((yb == 1).sum()), int((yb == 0).sum())),
                   smote=(int((ys == 1).sum()), int((ys == 0).sum())))
    del Xb, Xs

    boot = {}
    for name, (clf, thr, n_iter, warned) in models.items():
        p = np.empty(len(test["score"]))
        for k in range(0, len(p), 20_000):
            p[k:k + 20_000] = clf.predict_proba(feats(raw, test["i1"][k:k + 20_000], test["i2"][k:k + 20_000]))[:, 1]
        acc = p >= thr
        m, far, frr, sr = point_metrics(acc, test["label"], test["sg"])
        tabs = subject_tables(test, acc)
        if counts is None:
            counts = draw_counts([len(x["subjects"]) for x in tabs], N_BOOT, BOOT_SEED)
        bfar, bfrr, bsr = boot_rates(tabs, counts)
        boot[name] = (fairness(bfar, bfrr, bsr), m)
        row = dict(arch=arch, model=name, n_train_genuine=n_train[name][0], n_train_impostor=n_train[name][1],
                   feature_dim=raw.shape[1], lbfgs_iterations=n_iter, hit_max_iter=bool(n_iter >= MAX_ITER),
                   convergence_warning=warned, prob_threshold=thr, overall_FAR=m["overall_FAR"],
                   overall_FRR=m["overall_FRR"])
        for k in KEYS:
            lo, hi = ci(boot[name][0][k])
            row.update({k: m[k], f"{k}_lo": lo, f"{k}_hi": hi})
        row["frac_resamples_min_FAR_zero"] = float((bfar.min(1) == 0).mean())
        summ.append(row)
        per_sg += [dict(arch=arch, model=name, subgroup=s, FAR=far[g], FRR=frr[g], TPR=1 - frr[g])
                   for g, s in enumerate(SUBGROUPS)]
        print(arch, name, f"iters={n_iter} thr={thr:.4f} FAR={m['overall_FAR']:.4f} FRR={m['overall_FRR']:.4f} "
              f"EO={m['EO']:.4f} FNMR={m['FNMR_ratio']:.2f} FMR={m['FMR_ratio']:.2f}", flush=True)
    for k in KEYS:
        d = boot["smote"][0][k] - boot["baseline"][0][k]
        lo, hi = ci(d)
        diffs.append(dict(arch=arch, metric=k, smote_minus_baseline=boot["smote"][1][k] - boot["baseline"][1][k],
                          lo=lo, hi=hi, excludes_zero=bool(lo > 0 or hi < 0)))

OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(summ).to_csv(OUT / "smote_summary.csv", index=False)
pd.DataFrame(per_sg).to_csv(OUT / "smote_per_subgroup.csv", index=False)
pd.DataFrame(diffs).to_csv(OUT / "smote_paired_differences.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
pd.set_option("display.float_format", lambda v: f"{v:.4f}")
print(pd.DataFrame(summ).T.to_string()); print(pd.DataFrame(diffs).to_string(index=False))
