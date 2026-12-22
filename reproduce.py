"""Rebuild the paper's tables and figures, and optionally run the whole analysis again.

    python reproduce.py            # tables/ and figures/ from the committed results/, then the tests
                                   # (no BFW data needed)
    python reproduce.py --data     # full pipeline on the BFW data in BFW_DATA_DIR: build the pair
                                   # files if missing, run every analysis script (rewrites results/),
                                   # then the tables, figures and tests

After the default mode, `git status` should show no changes (the PNG files can
differ in a few pixels when a different matplotlib or font version draws them).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
SRC = REPO / "src"
PY = sys.executable
ARCHS = ["sphereface", "vgg16", "resnet50", "senet50"]

# (script, what it produces in the paper, the files it writes to results/), in run order.
STEPS = [
    ("baseline_and_remediation.py",
     "Table 1, Table 2, Table 4, Section 7.1 paired differences, FSN seed sensitivity",
     ["per_subgroup_by_method.csv", "baseline_metrics_ci.csv", "remediation_metrics_ci.csv",
      "remediation_paired_differences.csv", "fsn_seed_sensitivity.csv"]),
    ("dp_intervals.py", "Section 5.2.1: DP difference with subject-level 95% CI",
     ["dp_intervals.csv"]),
    ("permutation_test.py", "Section 5.2.1: subgroup-label permutation test",
     ["permutation_test.csv"]),
    ("repeated_splits.py", "Sections 5.2.1 and 7: 20 repeated splits, ranges and k-of-20 counts",
     ["repeated_splits_per_split.csv", "repeated_splits_summary.csv"]),
    ("repeated_splits_mean_sd.py", "Sections 5.2.1 and 7: 20 repeated splits, mean and SD",
     ["repeated_splits_mean_sd.csv", "repeated_splits_test_overlap.csv"]),
    ("det_curves.py", "Figure 1 data: DET curves, pooled and per subgroup",
     ["det_curves_pooled.csv", "det_curves_by_subgroup.csv"]),
    ("far_0p1.py", "Section 5.2.1: Table 2 metrics at 0.1% FAR",
     ["baseline_metrics_far_0p1.csv"]),
    ("separability.py", "Table 3 and Section 5.3: score distributions, d', AUC",
     ["separability.csv"]),
    ("centering_whitening.py", "Section 5.3: Tables 2 and 3 after centering and whitening",
     ["centering_whitening_metrics.csv", "centering_whitening_separability.csv"]),
    ("cross_demographic.py", "Section 5.4: cross-demographic FMR",
     ["cross_demographic_fmr_matrix.csv", "cross_demographic_summary.csv"]),
    ("within_subgroup_fmr.py", "Section 5.4: within-subgroup FMR, all pairs vs sampled pairs",
     ["within_subgroup_fmr.csv"]),
    ("fsn_seed_spread.py", "Section 7.2: FSN over 11 k-means seeds and cluster facts",
     ["fsn_seed_spread_per_seed.csv", "fsn_seed_spread.csv", "fsn_fit_facts.csv"]),
    ("joint_grid.py", "Section 7.2: joint-threshold search grid",
     ["joint_threshold_grid.csv"]),
    ("smote_control.py", "Table 5 and Section 7.3: SMOTE control with logistic regression",
     ["smote_summary.csv", "smote_per_subgroup.csv", "smote_paired_differences.csv"]),
    ("match_rule_ties.py", "Section 3.3: match rule (>= vs >) and ties at the threshold",
     ["match_rule_ties.csv"]),
    ("pair_sampling_audit.py", "Section 3.2: how the pair files were sampled",
     ["pair_sampling_audit.csv"]),
]


def step(title: str, cmd: list[str], env=None) -> None:
    print(f"\n== {title}\n   {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, cwd=REPO, env=env)


def missing_pair_files(data_dir: Path) -> list[str]:
    return [a for a in ARCHS
            if not all((data_dir / f"{a}_{s}_pairs.csv").exists() for s in ("train", "test"))]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", action="store_true",
                        help="run the full analysis on the BFW data in BFW_DATA_DIR (rewrites results/)")
    parser.add_argument("--no-tests", action="store_true", help="skip the test suite at the end")
    args = parser.parse_args(argv)

    if args.data:
        if "BFW_DATA_DIR" not in os.environ:
            parser.error("--data needs BFW_DATA_DIR set to the folder that holds BFW-Release/ (see README.md)")
        data_dir = Path(os.environ["BFW_DATA_DIR"])
        features = data_dir / "BFW-Release" / "features"
        absent = [a for a in ARCHS if not (features / f"{a}.zip").exists()]
        if absent:
            parser.error(f"missing {', '.join(f'{a}.zip' for a in absent)} in {features}")
        missing = missing_pair_files(data_dir)
        if missing:
            step(f"Pair files (Section 3.2) for {', '.join(missing)}", [PY, str(SRC / "build_pairs.py"), *missing])
        else:
            print("\n== Pair files found in BFW_DATA_DIR; not rebuilding them.")
        for script, item, outputs in STEPS:
            step(f"{item}\n   -> results/{', results/'.join(outputs)}", [PY, str(SRC / script)])

    step("Tables 1-5 -> tables/", [PY, str(SRC / "tables.py")])
    step("Figure 1 and the per-subgroup DET grid -> figures/", [PY, str(SRC / "figures.py")])
    if not args.no_tests:
        step("Tests", [PY, "-m", "pytest", "-q"])
    print("\nDone. `git status` should show no changes to tables/ and results/"
          + (" (results/ was rewritten from the data)." if args.data else "."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
