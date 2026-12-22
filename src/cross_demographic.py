"""
Cross-demographic impostors (Section 5.4).

Every pair of TEST images from different subjects is scored (about 8 million
pairs per architecture) and FMR is computed at the architecture's global
threshold, per (subgroup A, subgroup B) cell. The mixed-gallery FAR of a
subgroup is the FMR of its probes against all other test identities.

Outputs:
  cross_demographic_fmr_matrix.csv   8x8 FMR matrix per architecture
  cross_demographic_summary.csv      means, max cross cell, mixed-gallery FAR ratio
"""
import numpy as np
import pandas as pd

from common import ARCHS, OUT, SUBGROUPS, TARGET_FAR, load_embeddings, load_pairs

mat_rows, sum_rows = [], []
for arch in ARCHS:
    names, E = load_embeddings(arch)
    train, test = load_pairs(arch, "train"), load_pairs(arch, "test")
    t = float(np.quantile(train["score"][train["label"] == 0], 1 - TARGET_FAR))
    test_subjects = set(test["subj1"]) | set(test["subj2"])

    idx = [i for i, n in enumerate(names) if n.split("/")[1] in test_subjects]
    sg = np.array([SUBGROUPS.index(names[i].split("/")[0]) for i in idx])
    subj = np.array([names[i].split("/")[1] for i in idx])
    S = E[idx].astype(np.float64) @ E[idx].astype(np.float64).T
    diff_subj = subj[:, None] != subj[None, :]
    acc = (S >= t) & diff_subj

    n_pairs = int(diff_subj.sum() // 2)
    fmr = np.zeros((8, 8))
    for a in range(8):
        for b in range(8):
            blk = np.ix_(sg == a, sg == b)
            fmr[a, b] = acc[blk].sum() / diff_subj[blk].sum()
            mat_rows.append(dict(arch=arch, subgroup_a=SUBGROUPS[a], subgroup_b=SUBGROUPS[b],
                                 FMR=fmr[a, b], n_pairs=int(diff_subj[blk].sum() // (2 if a == b else 1))))
    off = ~np.eye(8, dtype=bool)
    cross = np.where(off, fmr, -1)
    a_max, b_max = np.unravel_index(cross.argmax(), cross.shape)

    # mixed deployment: each subgroup's probes against ALL other test identities
    mixed = np.array([acc[sg == g].sum() / diff_subj[sg == g].sum() for g in range(8)])
    sum_rows.append(dict(
        arch=arch, global_threshold=t, n_test_images=len(idx), n_pairs_scored=n_pairs,
        mean_cross_subgroup_FMR_56_cells=float(fmr[off].mean()),
        mean_within_subgroup_FMR_all_pairs=float(np.diag(fmr).mean()),
        min_within_subgroup_FMR_all_pairs=float(np.diag(fmr).min()),
        max_within_subgroup_FMR_all_pairs=float(np.diag(fmr).max()),
        max_cross_cell=f"{SUBGROUPS[a_max]} vs {SUBGROUPS[b_max]}", max_cross_cell_FMR=float(fmr[a_max, b_max]),
        asian_females_vs_asian_males_FMR=float(fmr[0, 1]),
        within_to_cross_ratio=float(np.diag(fmr).mean() / fmr[off].mean()),
        mixed_FAR_ratio=float(mixed.max() / max(mixed.min(), 1e-9)),
        mixed_highest=SUBGROUPS[int(mixed.argmax())], mixed_lowest=SUBGROUPS[int(mixed.argmin())],
        mixed_order_high_to_low=" > ".join(SUBGROUPS[i] for i in np.argsort(-mixed)),
        **{f"mixed_FAR_{SUBGROUPS[g]}": float(mixed[g]) for g in range(8)}))

OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(mat_rows).to_csv(OUT / "cross_demographic_fmr_matrix.csv", index=False)
out = pd.DataFrame(sum_rows)
out.to_csv(OUT / "cross_demographic_summary.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
print(out.T.to_string())
