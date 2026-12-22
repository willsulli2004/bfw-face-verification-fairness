"""
The Table 2 metrics at a 0.1% FAR operating point (Section 5.2.1).

Global threshold = 99.9th percentile of the TRAIN impostor scores; evaluated
on the test set with the same subject-level bootstrap as Table 2 (B = 2000,
seed 42, percentile intervals). At this operating point a subgroup has only
24 expected false matches among its 24,000 test impostor pairs, so the
lowest subgroup FAR is often zero and the FMR ratio is then unbounded.

Output: baseline_metrics_far_0p1.csv
"""
import numpy as np
import pandas as pd

from common import (ARCHS, OUT, SUBGROUPS, boot_rates, ci, draw_counts, fairness, iterations, load_pairs,
                    point_metrics, subject_tables)

FAR_TARGET, N_BOOT, BOOT_SEED = 0.001, iterations(2000, 20), 42
KEYS = ["EO", "FNMR_ratio", "FMR_ratio", "DP", "FAR_gap", "FRR_gap"]
rows, counts = [], None
for arch in ARCHS:
    train, test = load_pairs(arch, "train"), load_pairs(arch, "test")
    t = float(np.quantile(train["score"][train["label"] == 0], 1 - FAR_TARGET))
    acc = test["score"] >= t
    m, far, frr, sr = point_metrics(acc, test["label"], test["sg"])
    tabs = subject_tables(test, acc)
    if counts is None:
        counts = draw_counts([len(x["subjects"]) for x in tabs], N_BOOT, BOOT_SEED)
    bfar, bfrr, bsr = boot_rates(tabs, counts)
    b = fairness(bfar, bfrr, bsr)
    zero = float((bfar.min(1) == 0).mean())
    row = dict(arch=arch, target_FAR=FAR_TARGET, threshold=t, overall_FAR=m["overall_FAR"],
               overall_FRR=m["overall_FRR"])
    for k in KEYS:
        lo, hi = ci(b[k])
        row.update({k: m[k], f"{k}_lo": lo, f"{k}_hi": hi})
    row.update(min_subgroup_FAR=far.min(), max_subgroup_FAR=far.max(),
               lowest_FAR_subgroup=SUBGROUPS[int(far.argmin())], highest_FAR_subgroup=SUBGROUPS[int(far.argmax())],
               false_matches_in_lowest_FAR_subgroup=int(round(far.min() * 24000)),
               point_FMR_ratio_unbounded=bool(far.min() == 0),
               frac_resamples_min_FAR_zero=zero, FMR_ratio_hi_unbounded=bool(zero > 0.025),
               FMR_ratio_lo_unbounded=bool(zero > 0.975))
    rows.append(row)

out = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT / "baseline_metrics_far_0p1.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.float_format", lambda v: f"{v:.4f}")
print(out.T.to_string())
