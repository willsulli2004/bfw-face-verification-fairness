"""
Build the genuine / impostor pair lists of the main protocol (Section 3.2).

For each architecture, from BFW-Release/features/<arch>.zip:
- the subjects of each subgroup are split 80% train / 20% test by subject ID
  (not by image), separately within each subgroup, with random seed 42;
- genuine pairs are all same-subject image combinations;
- impostor pairs are sampled WITHIN the subgroup only (two different subjects,
  one random image of each), about 4 impostor pairs per genuine pair.

The seed is reset for every architecture and the subject IDs and folder
structure are identical across the four zips, so every architecture gets the
same train / test subjects and the same genuine pairs.

Reproducibility: subjects are iterated from a Python set, whose order depends
on the interpreter's hash seed, so the impostor draws (and the row order) can
differ from one interpreter run to the next. See README.md.

Output, in BFW_DATA_DIR: <arch>_train_pairs.csv and <arch>_test_pairs.csv with
columns img1, img2, subject1, subject2, subgroup, label, cosine_sim.

    python src/build_pairs.py                 # all four architectures
    python src/build_pairs.py sphereface      # one or more named architectures
"""
import io
import random
import sys
import zipfile
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

from common import ARCHS, ROOT, ZIP_DIR

IMPOSTOR_RATIO = 4   # impostor pairs per genuine pair
TRAIN_FRACTION = 0.8
RANDOM_SEED = 42


def cosine_sim(a, b):
    a = a.flatten()
    b = b.flatten()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def build_pairs_for_architecture(arch):
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    zip_path = ZIP_DIR / f"{arch}.zip"
    print(f"\n=== {arch} ===")
    print("Loading zip and indexing entries...")

    with zipfile.ZipFile(zip_path, "r") as z:
        names = [n for n in z.namelist() if n.endswith(".npy")]

        # subgroup -> subject_id -> list of zip member names
        subgroup_to_subject_to_files = defaultdict(lambda: defaultdict(list))

        print(f"Loading {len(names)} embeddings into memory...")
        embeddings = {}
        for name in names:
            # name format: <arch>/<subgroup>/<subject_id>/<image>.npy
            parts = name.split("/")
            subgroup, subject_id = parts[1], parts[2]
            with z.open(name) as f:
                arr = np.load(io.BytesIO(f.read()))
            embeddings[name] = arr.flatten()
            subgroup_to_subject_to_files[subgroup][subject_id].append(name)

    for sg, subj_dict in subgroup_to_subject_to_files.items():
        print(f"  {sg}: {len(subj_dict)} subjects, {sum(len(v) for v in subj_dict.values())} images")

    train_rows = []
    test_rows = []

    for subgroup, subj_dict in subgroup_to_subject_to_files.items():
        subject_ids = list(subj_dict.keys())
        random.shuffle(subject_ids)
        split_idx = int(len(subject_ids) * TRAIN_FRACTION)
        train_subjects = set(subject_ids[:split_idx])
        test_subjects = set(subject_ids[split_idx:])

        for split_name, subject_set, out_rows in [
            ("train", train_subjects, train_rows),
            ("test", test_subjects, test_rows),
        ]:
            # Genuine pairs: all same-subject combinations
            genuine_pairs = []
            for subj in subject_set:
                files = subj_dict[subj]
                if len(files) < 2:
                    continue
                for f1, f2 in combinations(files, 2):
                    genuine_pairs.append((f1, f2, subj, subj))

            # Impostor pairs: two different subjects of the same subgroup, one random
            # image of each, drawn with replacement until 4x the genuine count
            n_impostor_target = len(genuine_pairs) * IMPOSTOR_RATIO
            subj_list = list(subject_set)
            impostor_pairs = []
            attempts = 0
            max_attempts = n_impostor_target * 10 + 1000
            while len(impostor_pairs) < n_impostor_target and attempts < max_attempts and len(subj_list) >= 2:
                attempts += 1
                s1, s2 = random.sample(subj_list, 2)
                f1 = random.choice(subj_dict[s1])
                f2 = random.choice(subj_dict[s2])
                impostor_pairs.append((f1, f2, s1, s2))

            print(f"  [{subgroup}/{split_name}] genuine={len(genuine_pairs)} impostor={len(impostor_pairs)}")

            for f1, f2, s1, s2 in genuine_pairs:
                sim = cosine_sim(embeddings[f1], embeddings[f2])
                out_rows.append([f1, f2, s1, s2, subgroup, 1, sim])
            for f1, f2, s1, s2 in impostor_pairs:
                sim = cosine_sim(embeddings[f1], embeddings[f2])
                out_rows.append([f1, f2, s1, s2, subgroup, 0, sim])

    cols = ["img1", "img2", "subject1", "subject2", "subgroup", "label", "cosine_sim"]
    train_df = pd.DataFrame(train_rows, columns=cols)
    test_df = pd.DataFrame(test_rows, columns=cols)

    train_path = ROOT / f"{arch}_train_pairs.csv"
    test_path = ROOT / f"{arch}_test_pairs.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"Saved {len(train_df)} train pairs to {train_path}")
    print(f"Saved {len(test_df)} test pairs to {test_path}")


def main(archs):
    for arch in archs:
        if arch not in ARCHS:
            raise SystemExit(f"unknown architecture {arch!r}; choose from {ARCHS}")
        build_pairs_for_architecture(arch)


if __name__ == "__main__":
    main(sys.argv[1:] or ARCHS)
