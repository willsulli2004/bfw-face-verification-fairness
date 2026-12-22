"""
The search grid of the joint threshold (Section 7.2).

common._joint_threshold does not use a fixed step: the candidate thresholds
are every distinct TRAIN score (genuine or impostor) of the subgroup, and the
one minimising max(|log(FAR/0.01)|, |log(FRR/target_FRR)|) on TRAIN is kept
(first minimum if several tie). This script reports, per subgroup, the size
of that candidate set, the chosen threshold and the TRAIN rates it gives.

Output: joint_threshold_grid.csv
"""
import numpy as np
import pandas as pd

from common import ARCHS, OUT, SUBGROUPS, TARGET_FAR, _joint_threshold, load_pairs

rows = []
for arch in ARCHS:
    tr = load_pairs(arch, "train")
    ts, tl, tg = tr["score"], tr["label"], tr["sg"]
    t_glob = float(np.quantile(ts[tl == 0], 1 - TARGET_FAR))
    target_frr = float((ts[tl == 1] < t_glob).mean())
    for g, sg in enumerate(SUBGROUPS):
        gen, imp = np.sort(ts[(tg == g) & (tl == 1)]), np.sort(ts[(tg == g) & (tl == 0)])
        cand = np.unique(np.concatenate([gen, imp]))
        far = (len(imp) - np.searchsorted(imp, cand, "left")) / len(imp)
        frr = np.searchsorted(gen, cand, "left") / len(gen)
        with np.errstate(divide="ignore"):
            obj = np.maximum(np.abs(np.log(far / TARGET_FAR)), np.abs(np.log(frr / target_frr)))
        j = int(np.argmin(obj))
        assert cand[j] == _joint_threshold(gen, imp, target_frr)
        rows.append(dict(arch=arch, subgroup=sg, global_threshold=t_glob, target_FRR_train=target_frr,
                         n_candidates=len(cand), candidate_min=cand[0], candidate_max=cand[-1],
                         median_candidate_spacing=float(np.median(np.diff(cand))),
                         joint_threshold=cand[j], objective_at_optimum=obj[j],
                         n_candidates_at_minimum=int((obj == obj[j]).sum()),
                         train_FAR_at_optimum=far[j], train_FRR_at_optimum=frr[j]))

out = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT / "joint_threshold_grid.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(out.to_string(index=False))
