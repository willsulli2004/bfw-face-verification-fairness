# Fairness of face verification on Balanced Faces in the Wild

[![DOI](https://zenodo.org/badge/1506405721.svg)](https://doi.org/10.5281/zenodo.25538568)

Code and results for the paper

> W. Sullivan, I. Fonua and S. Latifi, "Algorithmic Bias, Parity Metrics, and
> Fairness Remediation in Biometric Datasets." Submitted to *Electronics* (MDPI).

The study asks how far the error rates of a face-verification matcher differ
across demographic subgroups, how much the answer depends on which fairness
metric is used, and whether common post-hoc fixes reduce the disparity or only
move it from one error type to the other.

It uses the precomputed face embeddings of the Balanced Faces in the Wild (BFW)
dataset: eight subgroups (Asian, Black, Indian and White; female and male), 100
subjects and 2,500 images each, and four embedding models (SphereFace, VGG16,
ResNet50, SENet50). A cosine-similarity matcher is calibrated to 1% false accept
rate (FAR) on a training split of subjects and evaluated on held-out subjects.

- **Metrics:** demographic parity difference (DP), equalized odds difference
  (EO), FNMR ratio, FMR ratio and the absolute FAR gap.
- **Uncertainty:** subject-level bootstrap intervals (B = 2,000), a
  subgroup-label permutation test (1,000 permutations) and 20 repeated
  subject splits.
- **Remediation:** FRR-equalizing, FAR-equalizing and joint per-subgroup
  thresholds, fair score normalization (FSN), and an embedding-space SMOTE
  control with logistic regression.
- **Further analyses:** score distributions and separability, DET curves, a
  0.1% FAR operating point, mean-centering and whitening of the embeddings,
  and cross-demographic false matches.

In brief: at one global 1%-FAR threshold, subgroup FAR differs by 16× to 40×
(FMR ratio 16.14× for SphereFace to 39.58× for VGG16), and this FAR disparity
exceeds every value of the permutation null for all four models (p = 0.001).
The FRR disparity (EO 0.121 to 0.213) is clearly established only for VGG16.
DP stays small (0.021 to 0.051) because false accepts and false rejects partly
cancel in the selection rate. Per-subgroup thresholds that equalize FRR lower
EO but inflate FAR disparity (SphereFace FMR ratio 16.14× to 2,189×);
FAR-equalizing thresholds, joint thresholds and FSN do the reverse. SMOTE
changes the trained matcher's disparity very little. Cross-demographic false
matches are 43 to 127 times rarer than within-subgroup ones.

## Quick start

Python 3.14 was used. The default command needs no BFW data:

```
pip install -r requirements.txt
python reproduce.py
```

`reproduce.py` rebuilds every table in `tables/` and the figures in `figures/`
from the committed CSV files in `results/`, then runs the tests. Afterwards
`git status` should show no changes (a PNG can differ in a few pixels when a
different matplotlib or FreeType version draws it).

To run the whole analysis again from the BFW embeddings (see [Data](#data)):

```
export BFW_DATA_DIR=/path/to/bfw        # the folder that holds BFW-Release/
python reproduce.py --data
```

This builds the pair files if they are not in `BFW_DATA_DIR` yet, runs every
analysis script in order (rewriting `results/`), and then rebuilds the tables
and figures. Each step prints the paper table, figure or section it produces.
A single script can also be run on its own, for example
`python src/separability.py`.

## Paper tables and figures

| Paper | Script (`src/`) | Result file (`results/`) | Built file |
| --- | --- | --- | --- |
| Table 1: SphereFace per-subgroup FAR, FRR, TPR, selection rate | `baseline_and_remediation.py` | `per_subgroup_by_method.csv` (method = global) | `tables/table1_sphereface_per_subgroup.md` |
| Table 2: thresholds, overall FAR / FRR, DP, EO, FNMR and FMR ratios with subject-level CIs | `baseline_and_remediation.py` | `baseline_metrics_ci.csv` | `tables/table2_baseline_fairness.md` |
| Table 3: genuine / impostor score statistics, P(G>I) | `separability.py` | `separability.csv` (split = train, subgroup = POOLED) | `tables/table3_score_distributions.md` |
| Table 4: remediation methods, FAR gap with CIs | `baseline_and_remediation.py` | `remediation_metrics_ci.csv`, per-subgroup thresholds in `per_subgroup_by_method.csv` | `tables/table4_remediation.md` |
| Table 5: SMOTE control | `smote_control.py` | `smote_summary.csv`, `smote_per_subgroup.csv` | `tables/table5_smote.md` |
| Figure 1: pooled DET curves | `det_curves.py`, then `figures.py` | `det_curves_pooled.csv` | `figures/figure1_det.png` |
| Per-subgroup DET curves (not in the paper) | `det_curves.py`, then `figures.py` | `det_curves_by_subgroup.csv` | `figures/det_curves_by_subgroup.png` |
| Section 3.2: pair sampling (counts, duplicates, per-subject balance) | `pair_sampling_audit.py` | `pair_sampling_audit.csv` | |
| Section 3.3: match rule, ties at the threshold | `match_rule_ties.py` | `match_rule_ties.csv` | |
| Section 5.2.1: DP intervals | `dp_intervals.py` | `dp_intervals.csv` | |
| Section 5.2.1: permutation test | `permutation_test.py` | `permutation_test.csv` | |
| Sections 5.2.1 and 7: 20 repeated splits, ranges and "k of 20" counts | `repeated_splits.py` | `repeated_splits_summary.csv`, `repeated_splits_per_split.csv` | |
| Sections 5.2.1 and 7: 20 repeated splits, mean and SD | `repeated_splits_mean_sd.py` | `repeated_splits_mean_sd.csv`, `repeated_splits_test_overlap.csv` | |
| Section 5.2.1: 0.1% FAR operating point | `far_0p1.py` | `baseline_metrics_far_0p1.csv` | |
| Section 5.3: per-subgroup d′ and AUC | `separability.py` | `separability.csv` | |
| Section 5.3: centering and whitening | `centering_whitening.py` | `centering_whitening_metrics.csv`, `centering_whitening_separability.csv` | |
| Section 5.4: cross-demographic FMR | `cross_demographic.py` | `cross_demographic_summary.csv`, `cross_demographic_fmr_matrix.csv` | |
| Section 5.4: within-subgroup FMR, all pairs vs. sampled pairs | `within_subgroup_fmr.py` | `within_subgroup_fmr.csv` | |
| Section 7.1: paired differences against the global threshold | `baseline_and_remediation.py` | `remediation_paired_differences.csv` | |
| Section 7.2: FSN and the k-means seed | `baseline_and_remediation.py`, `fsn_seed_spread.py` | `fsn_seed_sensitivity.csv`, `fsn_seed_spread.csv`, `fsn_seed_spread_per_seed.csv`, `fsn_fit_facts.csv` | |
| Section 7.2: joint-threshold search | `joint_grid.py` | `joint_threshold_grid.csv` | |
| Section 7.3: SMOTE paired differences, test FAR, convergence | `smote_control.py` | `smote_paired_differences.csv`, `smote_summary.csv` | |

## Repository layout

```
reproduce.py      single entry point (see Quick start)
src/
  common.py                    paths, data loading, metrics, thresholds, FSN,
                               subject-level bootstrap, repeated-split pairs
  build_pairs.py               train / test pair files: 80/20 subject split
                               (seed 42), all genuine pairs, 4:1 within-subgroup impostors
  baseline_and_remediation.py  Tables 1, 2 and 4, paired differences, FSN seed sensitivity
  dp_intervals.py              DP with subject-level intervals
  permutation_test.py          subgroup-label permutation test
  repeated_splits.py           20 repeated splits: per-split metrics and k-of-20 counts
  repeated_splits_mean_sd.py   20 repeated splits: mean and SD
  det_curves.py                DET curves (data for Figure 1)
  far_0p1.py                   Table 2 metrics at 0.1% FAR
  separability.py              Table 3, d', AUC
  centering_whitening.py       Tables 2 and 3 after centering / whitening
  cross_demographic.py         cross-demographic false matches
  within_subgroup_fmr.py       within-subgroup FMR from all pairs and from sampled pairs
  fsn_seed_spread.py           FSN over 11 k-means seeds
  joint_grid.py                joint-threshold search grid
  smote_control.py             Table 5, SMOTE control
  match_rule_ties.py           >= vs > at the threshold
  pair_sampling_audit.py       how the pair files were sampled
  tables.py                    Tables 1-5 as Markdown, from results/
  figures.py                   Figure 1 and the per-subgroup DET grid, from results/
results/          every CSV the scripts write
tables/           the paper's tables, built by tables.py
figures/          figure1_det.png, det_curves_by_subgroup.png
tests/            unit tests and a synthetic-data smoke test (no network, no BFW data)
```

## Data

BFW is distributed by its authors (J. P. Robinson et al., "Face Recognition:
Too Bias, or Not Too Bias?", CVPR Workshops 2020) from the project page
<https://github.com/visionjo/facerec-bias-bfw>, under their terms.
**No BFW data is included in this repository:** no images, embeddings or pair
files. Only the four feature archives of the release are needed. Place them,
unchanged, as follows and point `BFW_DATA_DIR` at the top folder:

```
$BFW_DATA_DIR/
  BFW-Release/features/
    sphereface.zip      members: sphereface/<subgroup>/<subject>/<image>.npy
    vgg16.zip
    resnet50.zip
    senet50.zip
  sphereface_train_pairs.csv   written by src/build_pairs.py
  sphereface_test_pairs.csv    (likewise for vgg16, resnet50, senet50)
```

`<subgroup>` is one of `asian_females`, `asian_males`, `black_females`,
`black_males`, `indian_females`, `indian_males`, `white_females`,
`white_males`. The pair files have the columns `img1, img2, subject1,
subject2, subgroup, label, cosine_sim` (label 1 = genuine, 0 = impostor).

Environment variables: `BFW_DATA_DIR` (default `data/` in the repository),
`BFW_EMB_CACHE` (where decoded embeddings are cached, default
`_embedding_cache/`) and `BFW_RESULTS_DIR` (default `results/`).

## Reproducibility notes

- **Pair files.** `build_pairs.py` uses seed 42, but it iterates over the
  subjects of a Python `set`, whose order depends on the interpreter's hash
  seed. Rebuilt pair files therefore have the same subject split and the same
  genuine pairs as the original ones, but the impostor pairs can differ, and
  the numbers computed from them can differ slightly from the paper. The
  committed `results/` were computed from the original pair files; in them the
  VGG16, ResNet50 and SENet50 files share the same impostor pairs and the
  SphereFace file has its own (Section 3.2; `pair_sampling_audit.csv`). The 20
  repeated splits use NumPy generators and are fully determined by their seeds.
- **Fixed settings.** Bootstrap B = 2,000 with seed 42 (the same subject
  resamples for every method and architecture), 1,000 permutations with seed
  42, repeated-split seeds 1 to 20, k-means seed 42 for Table 4 (`n_init = 1`,
  k = 100), SMOTE and logistic regression `random_state = 42`.
- **Runtime.** The repeated-split and FSN-seed scripts are the slowest: they
  fit k-means on 16,000 embeddings for every split or seed. The
  cross-demographic and within-subgroup scripts compare all test images with
  each other (about 4,000 × 4,000 per model). The first script to read a
  feature archive caches the decoded embeddings in `BFW_EMB_CACHE`.
- **Packages.** `requirements.txt` pins the versions used: numpy 2.4.6,
  pandas 3.0.3, scikit-learn 1.9.0, imbalanced-learn 0.14.2, and matplotlib
  3.11.2 for the figures only. Other versions can change the last digits of
  some values, and k-means or logistic regression results can change slightly.
- **Tests.** `python -m pytest` runs the unit tests and a smoke test that
  builds a tiny synthetic BFW-like dataset in a temporary folder and runs every
  script on it end to end. For that test only, the environment variable
  `BFW_SMOKE_TEST=1` lowers the bootstrap, permutation and repeated-split
  counts; never set it for a real run.

## Citation

See [`CITATION.cff`](CITATION.cff); GitHub shows a "Cite this repository"
button for it.

## License

Code: MIT ([`LICENSE`](LICENSE)). The BFW dataset is distributed by its
authors under their own terms and is not part of this repository.
