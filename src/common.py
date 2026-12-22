"""
Shared code for every analysis script: paths, data loading, the fairness
metrics, the threshold and score-normalisation methods, the subject-level
bootstrap and the repeated-split pair generator.

Methods (Sections 3.3 and 7 of the paper):

  global    single threshold = 99th percentile of TRAIN impostor scores
  frr_eq    per-subgroup threshold = target_FRR quantile of that subgroup's
            TRAIN genuine scores, target_FRR = overall TRAIN FRR under global
  far_eq    per-subgroup threshold = 99th percentile of that subgroup's own
            TRAIN impostor scores
  joint     per-subgroup TRAIN threshold minimising
            max(|log(FAR_g/0.01)|, |log(FRR_g/target_FRR)|)
  fsn       fair score normalisation (Terhorst et al.): k-means (k=100) on
            the L2-normalised TRAIN embeddings, per-cluster 1%-FAR threshold
            from the TRAIN impostor pairs touching the cluster, each score
            shifted by the mean of its two samples' cluster offsets
            (t_cluster - t_global), then one global threshold recalibrated
            to 1% FAR on the normalised TRAIN impostor scores.

A pair is a match when its cosine similarity is >= the threshold.

Paths (environment variables):

  BFW_DATA_DIR     folder holding BFW-Release/features/<arch>.zip and the pair
                   CSVs <arch>_{train,test}_pairs.csv (default: data/ in the
                   repository root). The scripts only read from it, except
                   build_pairs.py, which writes the pair CSVs there.
  BFW_EMB_CACHE    where the decoded embeddings are cached
                   (default: _embedding_cache/ in the repository root)
  BFW_RESULTS_DIR  where the result CSVs are written (default: results/)
"""

import io
import os
import zipfile
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
ROOT = Path(os.environ.get("BFW_DATA_DIR", REPO / "data"))
ZIP_DIR = ROOT / "BFW-Release" / "features"
OUT = Path(os.environ.get("BFW_RESULTS_DIR", REPO / "results"))
CACHE = Path(os.environ.get("BFW_EMB_CACHE", REPO / "_embedding_cache"))

ARCHS = ["sphereface", "vgg16", "resnet50", "senet50"]
SUBGROUPS = ["asian_females", "asian_males", "black_females", "black_males",
             "indian_females", "indian_males", "white_females", "white_males"]
SG_CODE = {s: i for i, s in enumerate(SUBGROUPS)}
METHODS = ["global", "frr_eq", "far_eq", "joint", "fsn"]
TARGET_FAR = 0.01
FSN_K = 100
FSN_MIN_PAIRS = 100      # clusters touched by fewer TRAIN impostor pairs keep the global threshold
EPS = 1e-9               # floor for the denominators of the FNMR and FMR ratios

# Test-only switch. tests/test_smoke.py sets BFW_SMOKE_TEST=1 to run every script
# end to end on a tiny synthetic dataset in a few seconds: it lowers the number of
# bootstrap resamples, permutations and repeated splits through iterations() below.
# Leave it unset for real runs; the defaults written in each script then apply.
SMOKE_TEST = os.environ.get("BFW_SMOKE_TEST") == "1"


def iterations(default, smoke):
    """`default`, or `smoke` when BFW_SMOKE_TEST=1 (synthetic-data tests only)."""
    return smoke if SMOKE_TEST else default


# --------------------------------------------------------------------------
# data loading
# --------------------------------------------------------------------------
def load_embeddings(arch):
    """Return (names, E): names are 'subgroup/subject/file.npy' (arch prefix
    stripped, sorted), E is float32 and L2-normalised row-wise."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f_emb, f_names = CACHE / f"{arch}_emb.npy", CACHE / f"{arch}_names.txt"
    if f_emb.exists() and f_names.exists():
        names = f_names.read_text().splitlines()
        raw = np.load(f_emb)
    else:
        with zipfile.ZipFile(ZIP_DIR / f"{arch}.zip") as z:
            members = sorted(n for n in z.namelist() if n.endswith(".npy"))
            vecs = [np.load(io.BytesIO(z.read(n))).ravel().astype(np.float32) for n in members]
        names = [n.split("/", 1)[1] for n in members]
        raw = np.vstack(vecs)
        np.save(f_emb, raw)
        f_names.write_text("\n".join(names))
    E = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    return names, E.astype(np.float32)


def load_pairs(arch, split, name_to_idx=None):
    """Pair CSV -> dict of arrays (score, label, subgroup code, subjects and,
    with name_to_idx, the row of each image in the embedding matrix)."""
    df = pd.read_csv(ROOT / f"{arch}_{split}_pairs.csv")
    d = dict(score=df["cosine_sim"].to_numpy(np.float64),
             label=df["label"].to_numpy(np.int8),
             sg=df["subgroup"].map(SG_CODE).to_numpy(np.int8),
             subj1=df["subject1"].to_numpy(), subj2=df["subject2"].to_numpy())
    if name_to_idx is not None:
        d["i1"] = df["img1"].str.split("/", n=1).str[1].map(name_to_idx).to_numpy(np.int64)
        d["i2"] = df["img2"].str.split("/", n=1).str[1].map(name_to_idx).to_numpy(np.int64)
    return d


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def per_subgroup(accept, label, sg):
    """FAR, FRR, selection rate per subgroup (arrays of length 8)."""
    far, frr, sr = np.zeros(8), np.zeros(8), np.zeros(8)
    for g in range(8):
        m = sg == g
        a, l = accept[m], label[m]
        far[g] = a[l == 0].mean()
        frr[g] = (~a[l == 1]).mean()
        sr[g] = a.mean()
    return far, frr, sr


def fairness(far, frr, sr):
    """DP, EO, FNMR ratio, FMR ratio, FAR gap and FRR gap. Works on (8,)
    arrays or on (B, 8) arrays of bootstrap resamples."""
    far, frr, sr = np.atleast_2d(far), np.atleast_2d(frr), np.atleast_2d(sr)
    far_gap = far.max(1) - far.min(1)
    frr_gap = frr.max(1) - frr.min(1)          # == TPR gap
    out = dict(DP=sr.max(1) - sr.min(1),
               EO=np.maximum(far_gap, frr_gap),
               FNMR_ratio=frr.max(1) / np.maximum(frr.min(1), EPS),
               FMR_ratio=far.max(1) / np.maximum(far.min(1), EPS),
               FAR_gap=far_gap, FRR_gap=frr_gap)
    return out


def point_metrics(accept, label, sg):
    far, frr, sr = per_subgroup(accept, label, sg)
    m = {k: float(v[0]) for k, v in fairness(far, frr, sr).items()}
    m["overall_FAR"] = float(accept[label == 0].mean())
    m["overall_FRR"] = float((~accept[label == 1]).mean())
    return m, far, frr, sr


# --------------------------------------------------------------------------
# remediation methods
# --------------------------------------------------------------------------
def _joint_threshold(gen, imp, target_frr):
    gen, imp = np.sort(gen), np.sort(imp)
    cand = np.unique(np.concatenate([gen, imp]))
    far = (len(imp) - np.searchsorted(imp, cand, "left")) / len(imp)
    frr = np.searchsorted(gen, cand, "left") / len(gen)
    with np.errstate(divide="ignore"):
        obj = np.maximum(np.abs(np.log(far / TARGET_FAR)), np.abs(np.log(frr / target_frr)))
    return float(cand[np.argmin(obj)])


def fit_fsn(train, E, train_img_idx, seed):
    """Return (cluster id per image, offset per cluster, n fallback clusters)."""
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=FSN_K, n_init=1, random_state=seed).fit(E[train_img_idx])
    clus = km.predict(E)
    imp = train["label"] == 0
    s, c1, c2 = train["score"][imp], clus[train["i1"][imp]], clus[train["i2"][imp]]
    t_glob = np.quantile(s, 1 - TARGET_FAR)
    diff = c1 != c2                                  # a pair inside one cluster counts once
    cc, ss = np.concatenate([c1, c2[diff]]), np.concatenate([s, s[diff]])
    off, n_fallback = np.zeros(FSN_K), 0
    for k in range(FSN_K):
        v = ss[cc == k]
        if len(v) >= FSN_MIN_PAIRS:
            off[k] = np.quantile(v, 1 - TARGET_FAR) - t_glob
        else:
            n_fallback += 1
    return clus, off, n_fallback


def fsn_scores(d, clus, off):
    return d["score"] - 0.5 * (off[clus[d["i1"]]] + off[clus[d["i2"]]])


def run_methods(train, test, E, kmeans_seed=42, methods=METHODS):
    """Calibrate every method on TRAIN only; return test accept decisions + info."""
    tl, ts, tg = train["label"], train["score"], train["sg"]
    res, info = {}, {}

    t_glob = float(np.quantile(ts[tl == 0], 1 - TARGET_FAR))
    target_frr = float((ts[tl == 1] < t_glob).mean())
    info["global_threshold"], info["target_frr_train"] = t_glob, target_frr
    res["global"] = test["score"] >= t_glob

    thr = {"frr_eq": np.zeros(8), "far_eq": np.zeros(8), "joint": np.zeros(8)}
    for g in range(8):
        gen, imp = ts[(tg == g) & (tl == 1)], ts[(tg == g) & (tl == 0)]
        thr["frr_eq"][g] = np.quantile(gen, target_frr)
        thr["far_eq"][g] = np.quantile(imp, 1 - TARGET_FAR)
        if "joint" in methods:
            thr["joint"][g] = _joint_threshold(gen, imp, target_frr)
    for m in ("frr_eq", "far_eq", "joint"):
        if m in methods:
            res[m] = test["score"] >= thr[m][test["sg"]]
            info[f"{m}_thresholds"] = thr[m]

    if "fsn" in methods:
        train_imgs = np.unique(np.concatenate([train["i1"], train["i2"]]))
        clus, off, n_fb = fit_fsn(train, E, train_imgs, kmeans_seed)
        t_fsn = float(np.quantile(fsn_scores(train, clus, off)[tl == 0], 1 - TARGET_FAR))
        res["fsn"] = fsn_scores(test, clus, off) >= t_fsn
        info["fsn_threshold"], info["fsn_fallback_clusters"] = t_fsn, n_fb
        info["fsn_offset_min"], info["fsn_offset_max"] = float(off.min()), float(off.max())
    return res, info


# --------------------------------------------------------------------------
# subject-level bootstrap
# --------------------------------------------------------------------------
def subject_tables(test, accept):
    """Per subgroup: sufficient statistics indexed by test subject so that a
    resample is just a vector of subject counts.
      genuine pair weight  = count of its subject
      impostor pair weight = product of its two subjects' counts"""
    tabs = []
    for g in range(8):
        m = test["sg"] == g
        subs = np.unique(np.concatenate([test["subj1"][m], test["subj2"][m]]))
        idx = {s: i for i, s in enumerate(subs)}
        n = len(subs)
        a, l = accept[m], test["label"][m]
        s1 = np.fromiter((idx[s] for s in test["subj1"][m]), np.int64, m.sum())
        s2 = np.fromiter((idx[s] for s in test["subj2"][m]), np.int64, m.sum())
        gm, im = l == 1, l == 0
        gen_n = np.bincount(s1[gm], minlength=n).astype(float)
        gen_fr = np.bincount(s1[gm], weights=(~a[gm]).astype(float), minlength=n)
        imp_n, imp_fa = np.zeros((n, n)), np.zeros((n, n))
        np.add.at(imp_n, (s1[im], s2[im]), 1.0)
        np.add.at(imp_fa, (s1[im], s2[im]), a[im].astype(float))
        tabs.append(dict(subjects=subs, gen_n=gen_n, gen_fr=gen_fr, imp_n=imp_n, imp_fa=imp_fa))
    return tabs


def draw_counts(n_subjects_per_sg, n_boot, seed):
    """counts[g] has shape (n_boot, n_subjects): how often each subject was drawn."""
    rng = np.random.default_rng(seed)
    return [rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(float)
            for n in n_subjects_per_sg]


def boot_rates(tabs, counts):
    """(B, 8) arrays of FAR, FRR, selection rate under the subject resamples."""
    B = counts[0].shape[0]
    far, frr, sr = np.zeros((B, 8)), np.zeros((B, 8)), np.zeros((B, 8))
    for g, (t, C) in enumerate(zip(tabs, counts)):
        gn, gf = C @ t["gen_n"], C @ t["gen_fr"]
        inn = np.einsum("bi,ij,bj->b", C, t["imp_n"], C)
        ifa = np.einsum("bi,ij,bj->b", C, t["imp_fa"], C)
        far[:, g], frr[:, g] = ifa / inn, gf / gn
        sr[:, g] = ((gn - gf) + ifa) / (gn + inn)
    return far, frr, sr


def ci(x, lo=2.5, hi=97.5):
    """Percentile interval (2.5th and 97.5th percentiles by default)."""
    return float(np.percentile(x, lo)), float(np.percentile(x, hi))


# --------------------------------------------------------------------------
# repeated splits (seeds 1..20, in addition to the main seed-42 split)
# --------------------------------------------------------------------------
SPLIT_SEEDS = list(range(1, iterations(21, 3)))
SPLIT_TRAIN_FRACTION, SPLIT_IMPOSTOR_RATIO = 0.8, 4


def load_split_inputs():
    """Embeddings of all four architectures (same image order is required)
    and the image rows of each subject: {subgroup: {subject: [row, ...]}}."""
    embs, ref_names = {}, None
    for arch in ARCHS:
        names, E = load_embeddings(arch)
        assert ref_names is None or names == ref_names, "image lists differ across architectures"
        ref_names, embs[arch] = names, E
    sg_subj_imgs = {s: {} for s in SUBGROUPS}
    for i, n in enumerate(ref_names):
        sgn, sub, _ = n.split("/")
        sg_subj_imgs[sgn].setdefault(sub, []).append(i)
    return embs, sg_subj_imgs


def build_split_pairs(seed, sg_subj_imgs):
    """One repeated split: per subgroup an 80/20 subject split, all genuine
    pairs of each subject (every image combination) and 4x as many
    within-subgroup impostor pairs (two different subjects, one random image
    each). Returns ({"train": pairs, "test": pairs}, set of test subjects)."""
    rng = np.random.default_rng(seed)
    out = {"train": dict(i1=[], i2=[], label=[], sg=[]), "test": dict(i1=[], i2=[], label=[], sg=[])}
    test_subjects = set()
    for g, sgn in enumerate(SUBGROUPS):
        subs = sorted(sg_subj_imgs[sgn])
        perm = rng.permutation(len(subs))
        n_tr = int(len(subs) * SPLIT_TRAIN_FRACTION)
        test_subjects |= {subs[j] for j in perm[n_tr:]}
        for split, sel in (("train", perm[:n_tr]), ("test", perm[n_tr:])):
            imgs = [np.asarray(sg_subj_imgs[sgn][subs[j]]) for j in sel]
            gen = np.array([p for im in imgs for p in combinations(im, 2)])
            n_imp = len(gen) * SPLIT_IMPOSTOR_RATIO
            a = rng.integers(0, len(imgs), n_imp)
            b = (a + rng.integers(1, len(imgs), n_imp)) % len(imgs)          # always a different subject
            ia = np.array([imgs[x][rng.integers(len(imgs[x]))] for x in a])
            ib = np.array([imgs[x][rng.integers(len(imgs[x]))] for x in b])
            d = out[split]
            d["i1"] += [gen[:, 0], ia]; d["i2"] += [gen[:, 1], ib]
            d["label"] += [np.ones(len(gen), np.int8), np.zeros(n_imp, np.int8)]
            d["sg"] += [np.full(len(gen) + n_imp, g, np.int8)]
    return {s: {k: np.concatenate(v) for k, v in d.items()} for s, d in out.items()}, test_subjects


def split_scores(E, i1, i2, chunk=100_000):
    """Cosine similarity of the image pairs (rows of the L2-normalised E)."""
    s = np.empty(len(i1))
    for k in range(0, len(i1), chunk):
        s[k:k + chunk] = np.einsum("ij,ij->i", E[i1[k:k + chunk]], E[i2[k:k + chunk]], dtype=np.float64)
    return s
