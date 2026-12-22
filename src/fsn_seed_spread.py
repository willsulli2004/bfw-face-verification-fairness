"""
Fair score normalisation (Section 7.2): spread across k-means seeds and the
cluster-level facts of the fit.

The FSN row of Table 4 uses k-means seed 42. Here the whole FSN fit is
repeated for seeds 42 and 0..9 (same TRAIN pairs, same TEST pairs) and the
min / max / mean / SD of every reported quantity over the 11 seeds is written
out, together with the cluster-level facts of the seed-42 fit.

Outputs: fsn_seed_spread_per_seed.csv, fsn_seed_spread.csv, fsn_fit_facts.csv
"""
import numpy as np
import pandas as pd

from common import (ARCHS, FSN_K, FSN_MIN_PAIRS, OUT, fit_fsn, load_embeddings, load_pairs,
                    point_metrics, run_methods)

SEEDS = [42] + list(range(10))
KEYS = ["EO", "FNMR_ratio", "FMR_ratio", "FAR_gap", "FRR_gap", "DP", "overall_FAR", "overall_FRR"]

per_seed, facts = [], []
for arch in ARCHS:
    names, E = load_embeddings(arch)
    n2i = {n: i for i, n in enumerate(names)}
    train, test = load_pairs(arch, "train", n2i), load_pairs(arch, "test", n2i)
    for s in SEEDS:
        res, info = run_methods(train, test, E, kmeans_seed=s, methods=["global", "fsn"])
        m, *_ = point_metrics(res["fsn"], test["label"], test["sg"])
        per_seed.append(dict(arch=arch, kmeans_seed=s, fsn_threshold=info["fsn_threshold"],
                             offset_min=info["fsn_offset_min"], offset_max=info["fsn_offset_max"],
                             fallback_clusters=info["fsn_fallback_clusters"], **m))
        print(arch, "seed", s, f"EO={m['EO']:.4f} FMR={m['FMR_ratio']:.2f}", flush=True)

    # facts of the seed-42 fit
    train_imgs = np.unique(np.concatenate([train["i1"], train["i2"]]))
    clus, off, n_fb = fit_fsn(train, E, train_imgs, 42)
    imp = train["label"] == 0
    c1, c2 = clus[train["i1"][imp]], clus[train["i2"][imp]]
    touch = np.bincount(np.concatenate([c1, c2[c1 != c2]]), minlength=FSN_K)
    size = np.bincount(clus[train_imgs], minlength=FSN_K)
    test_imgs = np.unique(np.concatenate([test["i1"], test["i2"]]))
    sg_of = np.array([n.split("/")[0] for n in names])
    pure = [pd.Series(sg_of[train_imgs][clus[train_imgs] == k]).value_counts(normalize=True).iloc[0]
            for k in range(FSN_K) if size[k] > 0]
    facts.append(dict(arch=arch, k=FSN_K, embedding_dim=E.shape[1], n_train_images_clustered=len(train_imgs),
                      n_test_images_assigned=len(test_imgs), kmeans_n_init=1, min_pairs_for_own_threshold=FSN_MIN_PAIRS,
                      cluster_size_min=int(size.min()), cluster_size_median=float(np.median(size)),
                      cluster_size_max=int(size.max()),
                      impostor_pairs_per_cluster_min=int(touch.min()), impostor_pairs_per_cluster_max=int(touch.max()),
                      fallback_clusters=n_fb, offset_min=float(off.min()), offset_max=float(off.max()),
                      mean_share_of_dominant_subgroup_in_cluster=float(np.mean(pure))))

ps = pd.DataFrame(per_seed)
OUT.mkdir(parents=True, exist_ok=True)
ps.to_csv(OUT / "fsn_seed_spread_per_seed.csv", index=False)
spread = []
for arch in ARCHS:
    a = ps[ps.arch == arch]
    for k in KEYS:
        spread.append(dict(arch=arch, metric=k, seed42=float(a[a.kmeans_seed == 42][k].iloc[0]), min=a[k].min(),
                           max=a[k].max(), mean=a[k].mean(), sd=a[k].std(ddof=1), n_seeds=len(a)))
sp = pd.DataFrame(spread)
sp.to_csv(OUT / "fsn_seed_spread.csv", index=False)
pd.DataFrame(facts).to_csv(OUT / "fsn_fit_facts.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.float_format", lambda v: f"{v:.4f}")
print(sp.to_string(index=False))
print(pd.DataFrame(facts).T.to_string())
