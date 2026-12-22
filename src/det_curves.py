"""
DET curves on the test set (data behind Figure 1, Section 5.2.1).

For each curve, 200 operating points: target FMR log-spaced from 1e-4 to 1,
threshold = the k-th highest impostor score with k = round(target * N_imp)
(k >= 1), match rule sim >= threshold. FMR and FNMR are then the exact rates
at that threshold.

Outputs:
  det_curves_pooled.csv        pooled curve per architecture (4 x 200 points)
  det_curves_by_subgroup.csv   one curve per architecture x subgroup
                               (repeated thresholds dropped, so slightly under 200 points)

figures.py draws Figure 1 and the per-subgroup DET grid from these files.
"""
import numpy as np
import pandas as pd

from common import ARCHS, OUT, SUBGROUPS, TARGET_FAR, load_pairs

N_POINTS, FMR_MIN = 200, 1e-4
F_POOLED, F_SG = OUT / "det_curves_pooled.csv", OUT / "det_curves_by_subgroup.csv"


def det(gen, imp, dedup):
    imp_desc, gen_sorted = np.sort(imp)[::-1], np.sort(gen)
    k = np.clip(np.round(np.geomspace(FMR_MIN, 1.0, N_POINTS) * len(imp)).astype(int), 1, len(imp))
    thr = imp_desc[(np.unique(k) if dedup else k) - 1]
    fmr = (len(imp) - np.searchsorted(imp_desc[::-1], thr, "left")) / len(imp)
    fnmr = np.searchsorted(gen_sorted, thr, "left") / len(gen)
    return thr, fmr, fnmr


def compute():
    pooled, by_sg = [], []
    for arch in ARCHS:
        train, test = load_pairs(arch, "train"), load_pairs(arch, "test")
        t = float(np.quantile(train["score"][train["label"] == 0], 1 - TARGET_FAR))
        s, l, sg = test["score"], test["label"], test["sg"]
        thr, fmr, fnmr = det(s[l == 1], s[l == 0], dedup=False)      # pooled: all 200 grid points
        pooled += [dict(arch=arch, point=i + 1, threshold=thr[i], FMR=fmr[i], FNMR=fnmr[i],
                        global_threshold_1pct=t) for i in range(N_POINTS)]
        for g, sgn in enumerate(SUBGROUPS):
            thr, fmr, fnmr = det(s[(sg == g) & (l == 1)], s[(sg == g) & (l == 0)], dedup=True)
            by_sg += [dict(arch=arch, subgroup=sgn, threshold=thr[i], FMR=fmr[i], FNMR=fnmr[i],
                           FMR_at_global_1pct=float((s[(sg == g) & (l == 0)] >= t).mean()),
                           FNMR_at_global_1pct=float((s[(sg == g) & (l == 1)] < t).mean()))
                      for i in range(len(thr))]
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pooled).to_csv(F_POOLED, index=False, float_format="%.6g")
    pd.DataFrame(by_sg).to_csv(F_SG, index=False, float_format="%.6g")
    print(f"wrote {F_POOLED.name} ({len(pooled)} rows) and {F_SG.name} ({len(by_sg)} rows)")


if __name__ == "__main__":
    compute()
