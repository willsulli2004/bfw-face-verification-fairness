"""
Score separability (Table 3, Section 5.3), exact (no subsampling).

Per architecture, per split (train = the split Table 3 is built on; test
for reference), per subgroup and pooled over all subgroups:
  genuine / impostor mean and SD (population SD, ddof=0),
  d' = (mean_G - mean_I) / sqrt((var_G + var_I) / 2),
  P(G > I) over EVERY genuine x impostor combination, the tie probability,
  and AUC = P(G > I) + 0.5 * P(G = I).
The pooled row compares all genuine pairs with all impostor pairs of the
split (so a genuine pair of one subgroup also meets impostors of the others).

Output: separability.csv
"""
import numpy as np
import pandas as pd

from common import ARCHS, OUT, SUBGROUPS, load_pairs


def stats(gen, imp):
    imp_sorted = np.sort(imp)
    below = np.searchsorted(imp_sorted, gen, "left")            # impostors strictly below each genuine
    ties = np.searchsorted(imp_sorted, gen, "right") - below
    p_gt, p_eq = below.sum() / (len(gen) * len(imp)), ties.sum() / (len(gen) * len(imp))
    return dict(n_genuine=len(gen), n_impostor=len(imp),
                genuine_mean=gen.mean(), genuine_sd=gen.std(), impostor_mean=imp.mean(), impostor_sd=imp.std(),
                d_prime=(gen.mean() - imp.mean()) / np.sqrt((gen.var() + imp.var()) / 2),
                P_G_gt_I=p_gt, P_G_eq_I=p_eq, AUC=p_gt + 0.5 * p_eq)


rows = []
for arch in ARCHS:
    for split in ("train", "test"):
        d = load_pairs(arch, split)
        s, l, sg = d["score"], d["label"], d["sg"]
        for g, sgn in enumerate(SUBGROUPS):
            rows.append(dict(arch=arch, split=split, subgroup=sgn,
                             **stats(s[(sg == g) & (l == 1)], s[(sg == g) & (l == 0)])))
        rows.append(dict(arch=arch, split=split, subgroup="POOLED", **stats(s[l == 1], s[l == 0])))

out = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT / "separability.csv", index=False, float_format="%.6f")
pd.set_option("display.width", 250); pd.set_option("display.float_format", lambda v: f"{v:.4f}")
print(out.to_string(index=False))
