"""
Subgroup-label permutation test for the Table 2 disparities (Section 5.2.1;
test set, global 1% FAR threshold).

Null hypothesis: subgroup labels carry no information. Each permutation
  * deals the 160 test subjects at random into 8 pseudo-groups of 20; a
    subject's genuine pairs move with it (pseudo-group FRR);
  * deals the within-subgroup impostor subject-pair blocks (all impostor pairs
    of one unordered pair of subjects) at random into 8 equal pseudo-groups
    (pseudo-group FAR).
The pair-to-decision map never changes, so subject clustering is preserved.
p = (1 + #{null >= observed}) / (1 + N_PERM), one-sided.

Output: permutation_test.csv
"""
import numpy as np
import pandas as pd

from common import ARCHS, EPS, OUT, TARGET_FAR, iterations, load_pairs

N_PERM, SEED = iterations(1000, 20), 42
KEYS = ["EO", "TPR_gap", "FNMR_ratio", "FAR_gap", "FMR_ratio"]


def metrics(far, frr):
    """far, frr: (..., 8) arrays -> dict of (...,) arrays."""
    far_gap, tpr_gap = far.max(-1) - far.min(-1), frr.max(-1) - frr.min(-1)
    return dict(EO=np.maximum(far_gap, tpr_gap), TPR_gap=tpr_gap, FAR_gap=far_gap,
                FNMR_ratio=frr.max(-1) / np.maximum(frr.min(-1), EPS),
                FMR_ratio=far.max(-1) / np.maximum(far.min(-1), EPS))


rows = []
for arch in ARCHS:
    train, test = load_pairs(arch, "train"), load_pairs(arch, "test")
    t = float(np.quantile(train["score"][train["label"] == 0], 1 - TARGET_FAR))
    acc, lab, sg = test["score"] >= t, test["label"], test["sg"]
    far_obs = np.array([acc[(sg == g) & (lab == 0)].mean() for g in range(8)])
    frr_obs = np.array([(~acc[(sg == g) & (lab == 1)]).mean() for g in range(8)])
    obs = metrics(far_obs, frr_obs)

    gen = pd.DataFrame(dict(s=test["subj1"][lab == 1], rej=~acc[lab == 1])).groupby("s")["rej"].agg(["sum", "count"])
    s1, s2 = test["subj1"][lab == 0].astype(str), test["subj2"][lab == 0].astype(str)
    blk = pd.DataFrame(dict(b=np.where(s1 < s2, s1 + "|" + s2, s2 + "|" + s1), a=acc[lab == 0]))
    blk = blk.groupby("b")["a"].agg(["sum", "count"])
    n_s, n_b = len(gen), len(blk)                     # 160 subjects, 8 * C(20,2) = 1520 blocks
    assert n_s % 8 == 0 and n_b % 8 == 0
    g_rej, g_n = gen["sum"].to_numpy(float), gen["count"].to_numpy(float)
    b_acc, b_n = blk["sum"].to_numpy(float), blk["count"].to_numpy(float)

    rng = np.random.default_rng(SEED)
    far_null, frr_null = np.zeros((N_PERM, 8)), np.zeros((N_PERM, 8))
    for p in range(N_PERM):
        ps, pb = rng.permutation(n_s).reshape(8, -1), rng.permutation(n_b).reshape(8, -1)
        frr_null[p] = g_rej[ps].sum(1) / g_n[ps].sum(1)
        far_null[p] = b_acc[pb].sum(1) / b_n[pb].sum(1)
    null = metrics(far_null, frr_null)
    for k in KEYS:
        rows.append(dict(arch=arch, metric=k, observed=float(obs[k]), null_mean=float(null[k].mean()),
                         null_median=float(np.median(null[k])), null_p95=float(np.percentile(null[k], 95)),
                         null_max=float(null[k].max()), n_null_ge_observed=int((null[k] >= obs[k]).sum()),
                         p_value=float((1 + (null[k] >= obs[k]).sum()) / (1 + N_PERM)),
                         n_perm=N_PERM, n_subjects=n_s, n_impostor_blocks=n_b,
                         frac_null_min_FAR_zero=float((far_null.min(1) == 0).mean())))

out = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT / "permutation_test.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.float_format", lambda v: f"{v:.4f}")
print(out.to_string(index=False))
