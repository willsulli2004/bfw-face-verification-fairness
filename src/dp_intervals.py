"""
Subject-level 95% CI for the Demographic Parity difference (Section 5.2.1;
test set, global 1% FAR threshold; B = 2000, seed 42, the same subject
resamples as baseline_and_remediation.py), with the selection rate of every
subgroup.

DP = max - min over subgroups of the selection rate (pairs declared a match / all
pairs of the subgroup, genuine and impostor together at the 1:4 mix).

Output: dp_intervals.csv
"""
import numpy as np
import pandas as pd

from common import (ARCHS, OUT, SUBGROUPS, TARGET_FAR, boot_rates, ci, draw_counts, fairness, iterations, load_pairs,
                    point_metrics, subject_tables)

N_BOOT, BOOT_SEED = iterations(2000, 20), 42
rows, counts = [], None
for arch in ARCHS:
    train, test = load_pairs(arch, "train"), load_pairs(arch, "test")
    t = float(np.quantile(train["score"][train["label"] == 0], 1 - TARGET_FAR))
    acc = test["score"] >= t
    m, far, frr, sr = point_metrics(acc, test["label"], test["sg"])
    tabs = subject_tables(test, acc)
    if counts is None:
        counts = draw_counts([len(x["subjects"]) for x in tabs], N_BOOT, BOOT_SEED)
    bfar, bfrr, bsr = boot_rates(tabs, counts)
    lo, hi = ci(fairness(bfar, bfrr, bsr)["DP"])
    rows.append(dict(arch=arch, global_threshold=t, DP=m["DP"], DP_lo=lo, DP_hi=hi,
                     highest_selection_rate=SUBGROUPS[int(sr.argmax())],
                     lowest_selection_rate=SUBGROUPS[int(sr.argmin())],
                     **{f"selection_rate_{s}": sr[g] for g, s in enumerate(SUBGROUPS)}))

out = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT / "dp_intervals.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.float_format", lambda v: f"{v:.4f}")
print(out.T.to_string())
