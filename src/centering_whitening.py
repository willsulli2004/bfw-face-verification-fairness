"""
The Table 2 and Table 3 quantities after mean-centring (and whitening) the
embeddings (Section 5.3).

Variants, all scored with cosine similarity on the SAME train / test pairs:
  original   the cosine_sim column of the pair CSVs (reproduces Table 2)
  centered   subtract the mean of the TRAIN images' L2-normalised embeddings,
             renormalise
  whitened   centre as above, then PCA-whiten with the TRAIN-image covariance
             (all components, eigenvalues floored at 1e-6 x the largest),
             renormalise
The mean and covariance come from the 16,000 train images only. For every
variant the global threshold is recalibrated to 1% FAR on TRAIN impostors;
Table 2 metrics carry the subject-level bootstrap CIs (B = 2000, seed 42).

Outputs: centering_whitening_metrics.csv
         centering_whitening_separability.csv  (train-pair score statistics,
                                                pooled and per subgroup)
"""
import numpy as np
import pandas as pd

from common import (ARCHS, OUT, SUBGROUPS, TARGET_FAR, boot_rates, ci, draw_counts, fairness, iterations,
                    load_embeddings, load_pairs, point_metrics, subject_tables)

N_BOOT, BOOT_SEED, EIG_FLOOR = iterations(2000, 20), 42, 1e-6
KEYS = ["EO", "FNMR_ratio", "FMR_ratio", "DP", "FAR_gap", "FRR_gap"]


def score(X, i1, i2, chunk=100_000):
    s = np.empty(len(i1))
    for k in range(0, len(i1), chunk):
        s[k:k + chunk] = np.einsum("ij,ij->i", X[i1[k:k + chunk]], X[i2[k:k + chunk]])
    return s


def unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def sep(gen, imp):
    imp_sorted = np.sort(imp)
    below = np.searchsorted(imp_sorted, gen, "left")
    ties = np.searchsorted(imp_sorted, gen, "right") - below
    n = len(gen) * len(imp)
    return dict(genuine_mean=gen.mean(), genuine_sd=gen.std(), impostor_mean=imp.mean(), impostor_sd=imp.std(),
                d_prime=(gen.mean() - imp.mean()) / np.sqrt((gen.var() + imp.var()) / 2),
                AUC=below.sum() / n + 0.5 * ties.sum() / n)


t2, t3, counts = [], [], None
for arch in ARCHS:
    names, E = load_embeddings(arch)
    n2i = {n: i for i, n in enumerate(names)}
    train, test = load_pairs(arch, "train", n2i), load_pairs(arch, "test", n2i)
    E = E.astype(np.float64)
    tr_img = np.unique(np.concatenate([train["i1"], train["i2"]]))
    mu = E[tr_img].mean(0)
    C = E - mu
    lam, V = np.linalg.eigh(np.cov(C[tr_img], rowvar=False))
    W = (C @ V) / np.sqrt(np.maximum(lam, EIG_FLOOR * lam.max()))
    variants = {"original": None, "centered": unit(C), "whitened": unit(W)}
    for name, X in variants.items():
        s_tr = train["score"] if X is None else score(X, train["i1"], train["i2"])
        s_te = test["score"] if X is None else score(X, test["i1"], test["i2"])
        thr = float(np.quantile(s_tr[train["label"] == 0], 1 - TARGET_FAR))
        acc = s_te >= thr
        m, far, frr, sr = point_metrics(acc, test["label"], test["sg"])
        tabs = subject_tables(test, acc)
        if counts is None:
            counts = draw_counts([len(x["subjects"]) for x in tabs], N_BOOT, BOOT_SEED)
        bfar, bfrr, bsr = boot_rates(tabs, counts)
        b = fairness(bfar, bfrr, bsr)
        zero = float((bfar.min(1) == 0).mean())
        row = dict(arch=arch, variant=name, threshold=thr, overall_FAR=m["overall_FAR"], overall_FRR=m["overall_FRR"])
        for k in KEYS:
            lo, hi = ci(b[k])
            row.update({k: m[k], f"{k}_lo": lo, f"{k}_hi": hi})
        row.update(lowest_FAR_subgroup=SUBGROUPS[int(far.argmin())], highest_FAR_subgroup=SUBGROUPS[int(far.argmax())],
                   lowest_FRR_subgroup=SUBGROUPS[int(frr.argmin())], highest_FRR_subgroup=SUBGROUPS[int(frr.argmax())],
                   frac_resamples_min_FAR_zero=zero, FMR_ratio_hi_unbounded=bool(zero > 0.025),
                   norm_of_train_mean_embedding=float(np.linalg.norm(mu)),
                   eigenvalues_at_floor=int((lam < EIG_FLOOR * lam.max()).sum()))
        t2.append(row)
        l, sg = train["label"], train["sg"]
        t3.append(dict(arch=arch, variant=name, subgroup="POOLED", **sep(s_tr[l == 1], s_tr[l == 0])))
        for g, sgn in enumerate(SUBGROUPS):
            t3.append(dict(arch=arch, variant=name, subgroup=sgn,
                           **sep(s_tr[(sg == g) & (l == 1)], s_tr[(sg == g) & (l == 0)])))
        print(arch, name, f"thr={thr:.4f} FRR={m['overall_FRR']:.4f} EO={m['EO']:.4f} "
              f"FNMR={m['FNMR_ratio']:.2f} FMR={m['FMR_ratio']:.2f}", flush=True)

OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(t2).to_csv(OUT / "centering_whitening_metrics.csv", index=False)
pd.DataFrame(t3).to_csv(OUT / "centering_whitening_separability.csv", index=False, float_format="%.6f")
pd.set_option("display.width", 250); pd.set_option("display.float_format", lambda v: f"{v:.4f}")
print(pd.DataFrame(t3)[lambda d: d.subgroup == "POOLED"].to_string(index=False))
