"""
Twenty repeated splits (Sections 5.2.1 and 7): the whole 80/20 subject split
AND the pair generation are redrawn with seeds 1..20 (in addition to the main
seed-42 split of the pair CSVs), and every method is recalibrated on each
split's TRAIN part and evaluated on its TEST part (k-means seed = split seed).

Pair generation (common.build_split_pairs): per subgroup an 80/20 subject
split, all genuine pairs of each subject, and 4x as many within-subgroup
impostor pairs (two different subjects, one random image each). The same split
and the same pairs are used for all four architectures.

Outputs:
  repeated_splits_per_split.csv   seed x arch x method metrics
  repeated_splits_summary.csv     min / median / max and "k of 20" counts
                                  (splits in which a method is lower / larger
                                  than Global on each metric)
"""
import numpy as np
import pandas as pd

from common import (ARCHS, METHODS, OUT, SPLIT_SEEDS, build_split_pairs, load_split_inputs, point_metrics,
                    run_methods, split_scores)

embs, sg_subj_imgs = load_split_inputs()

rows = []
for seed in SPLIT_SEEDS:
    pairs, _ = build_split_pairs(seed, sg_subj_imgs)
    for arch in ARCHS:
        E = embs[arch]
        train = dict(pairs["train"], score=split_scores(E, pairs["train"]["i1"], pairs["train"]["i2"]))
        test = dict(pairs["test"], score=split_scores(E, pairs["test"]["i1"], pairs["test"]["i2"]))
        res, info = run_methods(train, test, E, kmeans_seed=seed)
        for meth in METHODS:
            m, *_ = point_metrics(res[meth], test["label"], test["sg"])
            rows.append(dict(seed=seed, arch=arch, method=meth, global_threshold=info["global_threshold"],
                             n_train_pairs=len(train["score"]), n_test_pairs=len(test["score"]), **m))
    print(f"seed {seed} done", flush=True)

df = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT / "repeated_splits_per_split.csv", index=False)

summ = []
for arch in ARCHS:
    a = df[df.arch == arch]
    g = a[a.method == "global"].set_index("seed")
    for meth in METHODS:
        x = a[a.method == meth].set_index("seed")
        row = dict(arch=arch, method=meth, n_splits=len(x))
        for k in ["EO", "FNMR_ratio", "FMR_ratio", "FAR_gap", "FRR_gap", "DP", "overall_FAR", "overall_FRR"]:
            row.update({f"{k}_min": x[k].min(), f"{k}_median": x[k].median(), f"{k}_max": x[k].max()})
        if meth != "global":
            row.update(EO_lower_than_global=int((x.EO < g.EO).sum()),
                       FNMR_lower_than_global=int((x.FNMR_ratio < g.FNMR_ratio).sum()),
                       FAR_gap_larger_than_global=int((x.FAR_gap > g.FAR_gap).sum()),
                       FRR_gap_larger_than_global=int((x.FRR_gap > g.FRR_gap).sum()),
                       FMR_ratio_lower_than_global=int((x.FMR_ratio < g.FMR_ratio).sum()))
        summ.append(row)
s = pd.DataFrame(summ)
s.to_csv(OUT / "repeated_splits_summary.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
pd.set_option("display.float_format", lambda v: f"{v:.4f}")
print(s[["arch", "method", "EO_min", "EO_median", "EO_max", "FNMR_ratio_min", "FNMR_ratio_max", "FAR_gap_median",
         "FRR_gap_median", "EO_lower_than_global", "FAR_gap_larger_than_global",
         "FRR_gap_larger_than_global"]].to_string(index=False))
