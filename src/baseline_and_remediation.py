"""
Baseline and remediation results on the main (seed-42) split.

  * Table 1: SphereFace per-subgroup FAR, FRR, TPR and selection rate at the
             global threshold                     -> per_subgroup_by_method.csv
  * Table 2: threshold, overall FAR / FRR and the fairness metrics with
             subject-level 95% CIs                -> baseline_metrics_ci.csv
  * Table 4: Global / FRR-equalizing / FAR-equalizing / Joint / FSN rows per
             architecture, with subject-level CIs (incl. FAR gap and FMR ratio)
                                                  -> remediation_metrics_ci.csv
             per-subgroup thresholds and rates    -> per_subgroup_by_method.csv
  * Section 7.1: paired subject-level differences of every method against
             Global                               -> remediation_paired_differences.csv
  * FSN sensitivity to the k-means seed (seeds 42 and 0-4)
                                                  -> fsn_seed_sensitivity.csv

Subject-level bootstrap: within each subgroup the 20 test subjects are
resampled with replacement N_BOOT times; a genuine pair is weighted by its
subject's draw count, an impostor pair by the product of its two subjects'
counts; all thresholds / FSN parameters stay fixed at their TRAIN values.
The same resamples are used for every method and architecture (the test
subjects are identical across architectures), so differences are paired.
"""
import numpy as np
import pandas as pd

from common import (ARCHS, METHODS, OUT, SUBGROUPS, boot_rates, ci, draw_counts, fairness, iterations,
                    load_embeddings, load_pairs, point_metrics, run_methods, subject_tables)

N_BOOT = iterations(2000, 20)
BOOT_SEED = 42
KMEANS_SEED = 42
FSN_EXTRA_SEEDS = [0, 1, 2, 3, 4]      # k-means sensitivity of the FSN row
KEYS = ["DP", "EO", "FNMR_ratio", "FMR_ratio", "FAR_gap", "FRR_gap"]

t2_rows, t4_rows, diff_rows, sg_rows, sens_rows = [], [], [], [], []
counts = None

for arch in ARCHS:
    print(f"=== {arch} ===", flush=True)
    names, E = load_embeddings(arch)
    n2i = {n: i for i, n in enumerate(names)}
    train, test = load_pairs(arch, "train", n2i), load_pairs(arch, "test", n2i)

    # sanity: cached embeddings reproduce the cosine_sim column of the CSV
    k = np.random.default_rng(0).choice(len(test["score"]), min(20000, len(test["score"])), replace=False)
    err = np.abs(np.einsum("ij,ij->i", E[test["i1"][k]], E[test["i2"][k]]) - test["score"][k]).max()
    print(f"  max |recomputed cosine - CSV cosine| on {len(k):,} test pairs: {err:.2e}", flush=True)

    res, info = run_methods(train, test, E, kmeans_seed=KMEANS_SEED)
    print(f"  FSN: threshold {info['fsn_threshold']:.4f}, offsets [{info['fsn_offset_min']:+.4f}, "
          f"{info['fsn_offset_max']:+.4f}], fallback clusters {info['fsn_fallback_clusters']}", flush=True)

    boot = {}
    for meth in METHODS:
        m, far, frr, sr = point_metrics(res[meth], test["label"], test["sg"])
        tabs = subject_tables(test, res[meth])
        if counts is None:
            counts = draw_counts([len(t["subjects"]) for t in tabs], N_BOOT, BOOT_SEED)
            print("  test subjects per subgroup:", [len(t["subjects"]) for t in tabs], flush=True)
        # the all-ones 'resample' must reproduce the pair-level point estimate exactly
        ones = [np.ones((1, len(t["subjects"]))) for t in tabs]
        chk = fairness(*boot_rates(tabs, ones))
        assert all(np.isclose(chk[k_][0], m[k_]) for k_ in KEYS), (arch, meth)

        bfar, bfrr, bsr = boot_rates(tabs, counts)
        b = fairness(bfar, bfrr, bsr)
        b["min_FAR_is_zero"] = (bfar.min(1) == 0)
        boot[meth] = b

        row = dict(arch=arch, method=meth, overall_FAR=m["overall_FAR"], overall_FRR=m["overall_FRR"])
        for k_ in KEYS:
            lo, hi = ci(b[k_])
            row.update({k_: m[k_], f"{k_}_lo": lo, f"{k_}_hi": hi})
        row["frac_resamples_min_FAR_zero"] = float(b["min_FAR_is_zero"].mean())
        row["FMR_ratio_hi_unbounded"] = bool(row["frac_resamples_min_FAR_zero"] > 0.025)
        t4_rows.append(row)
        if meth == "global":
            t2_rows.append(dict(arch=arch, threshold=info["global_threshold"],
                                **{k_: v for k_, v in row.items() if k_ not in ("arch", "method")}))
        thr = info.get(f"{meth}_thresholds")
        for g, sgn in enumerate(SUBGROUPS):
            sg_rows.append(dict(arch=arch, method=meth, subgroup=sgn,
                                threshold=(thr[g] if thr is not None else
                                           info["global_threshold"] if meth == "global" else info["fsn_threshold"]),
                                FAR=far[g], FRR=frr[g], TPR=1 - frr[g], selection_rate=sr[g]))

    for meth in METHODS[1:]:
        for k_ in ["EO", "FAR_gap", "FRR_gap", "FNMR_ratio"]:
            d = boot[meth][k_] - boot["global"][k_]
            lo, hi = ci(d)
            pt = [r for r in t4_rows if r["arch"] == arch and r["method"] == meth][0][k_] - \
                 [r for r in t4_rows if r["arch"] == arch and r["method"] == "global"][0][k_]
            diff_rows.append(dict(arch=arch, method=meth, metric=k_, diff_vs_global=pt, lo=lo, hi=hi,
                                  excludes_zero=bool(lo > 0 or hi < 0),
                                  frac_resamples_increase=float((d > 0).mean())))

    # FSN depends on the k-means initialisation: show how much the row moves
    for s in FSN_EXTRA_SEEDS:
        r_, i_ = run_methods(train, test, E, kmeans_seed=s, methods=["global", "fsn"])
        m, *_ = point_metrics(r_["fsn"], test["label"], test["sg"])
        sens_rows.append(dict(arch=arch, kmeans_seed=s, **m))
    m, *_ = point_metrics(res["fsn"], test["label"], test["sg"])
    sens_rows.append(dict(arch=arch, kmeans_seed=KMEANS_SEED, **m))

OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(t2_rows).to_csv(OUT / "baseline_metrics_ci.csv", index=False)
pd.DataFrame(t4_rows).to_csv(OUT / "remediation_metrics_ci.csv", index=False)
pd.DataFrame(diff_rows).to_csv(OUT / "remediation_paired_differences.csv", index=False)
pd.DataFrame(sg_rows).to_csv(OUT / "per_subgroup_by_method.csv", index=False)
pd.DataFrame(sens_rows).to_csv(OUT / "fsn_seed_sensitivity.csv", index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
pd.set_option("display.float_format", lambda x: f"{x:.4f}")
print(pd.DataFrame(t4_rows).to_string(index=False))
print(pd.DataFrame(diff_rows).to_string(index=False))
