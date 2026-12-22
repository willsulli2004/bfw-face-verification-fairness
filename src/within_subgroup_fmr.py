"""
Within-subgroup FMR of Section 5.4, computed two ways at the global threshold.

  (a) ALL pairs of TEST images from different subjects inside a subgroup
      (118,750 per subgroup) - the diagonal of the 8x8 cross-demographic
      matrix; Section 5.4 quotes the mean of (a) over the eight subgroups
      (0.0059 to 0.0087 across architectures);
  (b) the 24,000 SAMPLED impostor pairs per subgroup in the test pair CSV -
      the FAR column of Table 1.

Output: within_subgroup_fmr.csv (one row per architecture and subgroup, plus
        a summary row per architecture)
"""
import numpy as np
import pandas as pd

from common import ARCHS, OUT, SUBGROUPS, TARGET_FAR, load_embeddings, load_pairs

rows = []
for arch in ARCHS:
    names, E = load_embeddings(arch)
    train, test = load_pairs(arch, "train"), load_pairs(arch, "test")
    t = float(np.quantile(train["score"][train["label"] == 0], 1 - TARGET_FAR))
    test_subjects = set(test["subj1"]) | set(test["subj2"])
    for g, sgn in enumerate(SUBGROUPS):
        idx = [i for i, n in enumerate(names) if n.split("/")[0] == sgn and n.split("/")[1] in test_subjects]
        subj = np.array([names[i].split("/")[1] for i in idx])
        S = E[idx].astype(np.float64) @ E[idx].astype(np.float64).T
        iu = np.triu_indices(len(idx), 1)
        diff = subj[iu[0]] != subj[iu[1]]
        m = (test["sg"] == g) & (test["label"] == 0)
        rows.append(dict(arch=arch, subgroup=sgn, global_threshold=t, n_test_images=len(idx),
                         all_pairs_n=int(diff.sum()), all_pairs_FMR=float((S[iu][diff] >= t).mean()),
                         sampled_pairs_n=int(m.sum()), sampled_pairs_FAR=float((test["score"][m] >= t).mean())))

df = pd.DataFrame(rows)
summ = df.groupby("arch", sort=False).agg(
    all_pairs_FMR_mean_of_8=("all_pairs_FMR", "mean"), all_pairs_FMR_min=("all_pairs_FMR", "min"),
    all_pairs_FMR_max=("all_pairs_FMR", "max"), sampled_pairs_FAR_mean_of_8=("sampled_pairs_FAR", "mean"),
    sampled_pairs_FAR_min=("sampled_pairs_FAR", "min"), sampled_pairs_FAR_max=("sampled_pairs_FAR", "max")).reset_index()
summ.insert(1, "subgroup", "MEAN/MIN/MAX over 8 subgroups")
OUT.mkdir(parents=True, exist_ok=True)
pd.concat([df, summ]).to_csv(OUT / "within_subgroup_fmr.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.float_format", lambda v: f"{v:.5f}")
print(df.to_string(index=False)); print(summ.to_string(index=False))
