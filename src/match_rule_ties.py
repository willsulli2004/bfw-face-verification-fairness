"""
Match rule (Section 3.3): is a match sim > t or sim >= t, and does it matter?

The code accepts when sim >= t. This script counts the scores exactly equal
to the global threshold and recomputes the Table 2 metrics under both rules.

Output: match_rule_ties.csv
"""
import numpy as np
import pandas as pd

from common import ARCHS, OUT, TARGET_FAR, load_pairs, point_metrics

rows = []
for arch in ARCHS:
    train, test = load_pairs(arch, "train"), load_pairs(arch, "test")
    t = float(np.quantile(train["score"][train["label"] == 0], 1 - TARGET_FAR))
    ge, *_ = point_metrics(test["score"] >= t, test["label"], test["sg"])
    gt, *_ = point_metrics(test["score"] > t, test["label"], test["sg"])
    rows.append(dict(arch=arch, global_threshold=t, rule_in_code="accept if sim >= t",
                     train_scores_equal_to_t=int((train["score"] == t).sum()),
                     test_scores_equal_to_t=int((test["score"] == t).sum()),
                     train_impostor_FAR_ge=float((train["score"][train["label"] == 0] >= t).mean()),
                     train_impostor_FAR_gt=float((train["score"][train["label"] == 0] > t).mean()),
                     **{f"{k}_ge": v for k, v in ge.items()}, **{f"{k}_gt": v for k, v in gt.items()},
                     identical_under_both_rules=bool(all(ge[k] == gt[k] for k in ge))))

out = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT / "match_rule_ties.csv", index=False)
pd.set_option("display.width", 250)
print(out.T.to_string())
