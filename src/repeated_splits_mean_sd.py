"""
Mean +/- SD of every metric over the 20 repeated splits, every method
(Section 5.2.1 and Section 7).

The 20 splits are generated exactly as in repeated_splits.py (seeds 1..20,
common.build_split_pairs; in addition to the main seed-42 split of the pair
CSVs): per subgroup an 80/20 subject split, all genuine pairs of each subject
and 4x as many within-subgroup impostor pairs; every method is recalibrated on
each split's TRAIN part (k-means seed = split seed). If
repeated_splits_per_split.csv (written by repeated_splits.py) is present, the
per-split numbers computed here are checked against it.

Outputs:
  repeated_splits_mean_sd.csv        mean, SD, min, max per architecture and method
  repeated_splits_test_overlap.csv   test subjects each split shares with the seed-42 split
"""
import numpy as np
import pandas as pd

from common import (ARCHS, METHODS, OUT, SPLIT_SEEDS, build_split_pairs, load_pairs, load_split_inputs,
                    point_metrics, run_methods, split_scores)

KEYS = ["EO", "FNMR_ratio", "FMR_ratio", "FAR_gap", "FRR_gap", "DP", "overall_FAR", "overall_FRR"]
PER_SPLIT = OUT / "repeated_splits_per_split.csv"

embs, sg_subj_imgs = load_split_inputs()
main_test = load_pairs(ARCHS[0], "test")
main_test_subjects = set(main_test["subj1"]) | set(main_test["subj2"])

rows, overlap = [], []
for seed in SPLIT_SEEDS:
    pairs, test_subjects = build_split_pairs(seed, sg_subj_imgs)
    overlap.append(dict(seed=seed, n_test_subjects=len(test_subjects),
                        shared_with_seed42_test=len(test_subjects & main_test_subjects)))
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
pd.DataFrame(overlap).to_csv(OUT / "repeated_splits_test_overlap.csv", index=False)
if PER_SPLIT.exists():
    old = pd.read_csv(PER_SPLIT)
    same = old.shape == df.shape and np.allclose(old[KEYS].to_numpy(), df[KEYS].to_numpy(), rtol=1e-9, atol=1e-12)
    print(f"per-split numbers identical to {PER_SPLIT.name}:", same)

summ = []
for arch in ARCHS:
    for meth in METHODS:
        x = df[(df.arch == arch) & (df.method == meth)]
        row = dict(arch=arch, method=meth, n_splits=len(x))
        for k in KEYS:
            row.update({f"{k}_mean": x[k].mean(), f"{k}_sd": x[k].std(ddof=1),
                        f"{k}_min": x[k].min(), f"{k}_max": x[k].max()})
        row["FMR_ratio_median"] = x["FMR_ratio"].median()
        row["splits_with_min_FAR_zero"] = int((x["FMR_ratio"] > 1e6).sum())
        summ.append(row)
s = pd.DataFrame(summ)
s.to_csv(OUT / "repeated_splits_mean_sd.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
pd.set_option("display.float_format", lambda v: f"{v:.4f}")
print(s[["arch", "method", "EO_mean", "EO_sd", "FNMR_ratio_mean", "FNMR_ratio_sd", "FMR_ratio_mean", "FMR_ratio_sd",
         "FMR_ratio_median", "FAR_gap_mean", "FAR_gap_sd", "overall_FRR_mean", "overall_FRR_sd"]].to_string(index=False))
