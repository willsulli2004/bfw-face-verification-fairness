"""
Builds the paper's Tables 1-5 as Markdown from the CSVs in results/.

  tables/table1_sphereface_per_subgroup.md   <- per_subgroup_by_method.csv
  tables/table2_baseline_fairness.md         <- baseline_metrics_ci.csv
  tables/table3_score_distributions.md       <- separability.csv (train, pooled)
  tables/table4_remediation.md               <- remediation_metrics_ci.csv
  tables/table5_smote.md                     <- smote_summary.csv

Rates are rounded to 4 decimals and ratios to 2 (ratios of 1,000 or more to a
whole number). An FMR-ratio upper bound is shown as "unbounded" when the
lowest subgroup FAR is zero in more than 2.5% of the bootstrap resamples.

    python src/tables.py [--results DIR] [--out DIR]
"""
import argparse
from pathlib import Path

import pandas as pd

from common import ARCHS, OUT, REPO, SUBGROUPS

NAME = dict(sphereface="SphereFace", vgg16="VGG16", resnet50="ResNet50", senet50="SENet50")
METHOD = dict(**{"global": "Global"}, frr_eq="FRR-eq.", far_eq="FAR-eq.", joint="Joint", fsn="FSN")


def r4(x):
    return f"{x:.4f}"


def ratio(x):
    return f"{x:,.0f}×" if x >= 1000 else f"{x:.2f}×"


def with_ci(x, lo, hi, fmt=r4, hi_unbounded=False):
    return f"{fmt(x)} [{fmt(lo)}, {'unbounded' if hi_unbounded else fmt(hi)}]"


def markdown(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(":-" if i == 0 else "-:" for i in range(len(cols))) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def table1(res):
    d = pd.read_csv(res / "per_subgroup_by_method.csv")
    d = d[(d.arch == "sphereface") & (d.method == "global")].set_index("subgroup").loc[SUBGROUPS]
    t = pd.DataFrame({"Subgroup": SUBGROUPS, "FAR": d.FAR.map(r4).values, "FRR": d.FRR.map(r4).values,
                      "TPR": d.TPR.map(r4).values, "Sel. Rate": d.selection_rate.map(r4).values})
    thr = d.threshold.iloc[0]
    return (f"Table 1. SphereFace per-subgroup results under a single global threshold calibrated to "
            f"1% FAR on the training set (t* = {thr:.4f}).", t)


def table2(res):
    d = pd.read_csv(res / "baseline_metrics_ci.csv").set_index("arch").loc[ARCHS]
    t = pd.DataFrame({
        "Architecture": [NAME[a] for a in ARCHS],
        "Threshold": d.threshold.map(r4).values,
        "Overall FAR": d.overall_FAR.map(r4).values,
        "Overall FRR": d.overall_FRR.map(r4).values,
        "DP Diff": d.DP.map(r4).values,
        "EO Diff [95% CI]": [with_ci(r.EO, r.EO_lo, r.EO_hi) for r in d.itertuples()],
        "FNMR Ratio [95% CI]": [with_ci(r.FNMR_ratio, r.FNMR_ratio_lo, r.FNMR_ratio_hi, ratio) for r in d.itertuples()],
        "FMR Ratio [95% CI]": [with_ci(r.FMR_ratio, r.FMR_ratio_lo, r.FMR_ratio_hi, ratio, r.FMR_ratio_hi_unbounded)
                               for r in d.itertuples()]})
    return ("Table 2. Cross-architecture fairness metrics under each architecture's own 1%-FAR-calibrated "
            "global threshold, with subject-level bootstrap 95% confidence intervals (the DP intervals are "
            "in baseline_metrics_ci.csv and dp_intervals.csv).", t)


def table3(res):
    d = pd.read_csv(res / "separability.csv")
    d = d[(d.split == "train") & (d.subgroup == "POOLED")].set_index("arch").loc[ARCHS]
    t = pd.DataFrame({"Architecture": [NAME[a] for a in ARCHS],
                      "Genuine Mean": d.genuine_mean.map(r4).values, "Impostor Mean": d.impostor_mean.map(r4).values,
                      "Genuine Std": d.genuine_sd.map(r4).values, "Impostor Std": d.impostor_sd.map(r4).values,
                      "Separability P(G>I)": d.P_G_gt_I.map(r4).values})
    return ("Table 3. Score distribution statistics for genuine and impostor pairs on the training sets "
            "(all subgroups pooled).", t)


def table4(res):
    d = pd.read_csv(res / "remediation_metrics_ci.csv")
    rows = []
    for a in ARCHS:
        for m in METHOD:
            r = d[(d.arch == a) & (d.method == m)].iloc[0]
            rows.append({"Architecture": NAME[a] if m == "global" else "", "Method": METHOD[m],
                         "EO Diff": r4(r.EO), "FNMR Ratio": ratio(r.FNMR_ratio),
                         "FAR Gap [95% CI]": with_ci(r.FAR_gap, r.FAR_gap_lo, r.FAR_gap_hi),
                         "FMR Ratio": ratio(r.FMR_ratio)})
    return ("Table 4. Post-hoc remediation: fairness metrics on the test set under the single global "
            "threshold and under four post-hoc methods, with subject-level bootstrap 95% confidence "
            "intervals for the FAR gap.", pd.DataFrame(rows))


def table5(res):
    d = pd.read_csv(res / "smote_summary.csv")
    rows = []
    for a in ARCHS:
        b = d[(d.arch == a) & (d.model == "baseline")].iloc[0]
        s = d[(d.arch == a) & (d.model == "smote")].iloc[0]
        rows.append({"Architecture": NAME[a],
                     "EO Diff (base.)": with_ci(b.EO, b.EO_lo, b.EO_hi),
                     "EO Diff (SMOTE)": with_ci(s.EO, s.EO_lo, s.EO_hi),
                     "FNMR (base.)": ratio(b.FNMR_ratio), "FNMR (SMOTE)": ratio(s.FNMR_ratio),
                     "FMR (base.)": ratio(b.FMR_ratio), "FMR (SMOTE)": ratio(s.FMR_ratio)})
    far = ", ".join(f"{100 * d[(d.arch == a) & (d.model == 'baseline')].overall_FAR.iloc[0]:.2f}% ({NAME[a]})"
                    for a in ARCHS)
    return ("Table 5. Embedding-space SMOTE: logistic regression baseline versus SMOTE-balanced "
            "classifier. EO values carry subject-level bootstrap 95% confidence intervals. "
            f"Baseline test FAR is {far}.", pd.DataFrame(rows))


TABLES = {"table1_sphereface_per_subgroup.md": table1, "table2_baseline_fairness.md": table2,
          "table3_score_distributions.md": table3, "table4_remediation.md": table4, "table5_smote.md": table5}


def main(argv=None):
    p = argparse.ArgumentParser(description="Build the paper's tables (Markdown) from the result CSVs.")
    p.add_argument("--results", type=Path, default=OUT, help="folder with the result CSVs (default: results/)")
    p.add_argument("--out", type=Path, default=REPO / "tables", help="output folder (default: tables/)")
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    for fname, build in TABLES.items():
        caption, t = build(a.results)
        (a.out / fname).write_text(f"{caption}\n\n{markdown(t)}\n", encoding="utf-8")
        print(f"{caption.split('.')[0]} -> {a.out / fname}")


if __name__ == "__main__":
    main()
