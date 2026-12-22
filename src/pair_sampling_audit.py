"""
How the main-protocol pair CSVs were sampled (Section 3.2).

For every architecture / split / subgroup: subjects, genuine and impostor
counts, repeated impostor image pairs (impostors are drawn WITH replacement,
which leaves duplicates), and how evenly impostor pairs are spread over
subjects and over unordered subject pairs. Also checks whether each
architecture's file has the same rows as the SphereFace file.

Output: pair_sampling_audit.csv
"""
import numpy as np
import pandas as pd

from common import ARCHS, OUT, ROOT, SUBGROUPS

rows, ref = [], {}
for arch in ARCHS:
    for split in ("train", "test"):
        df = pd.read_csv(ROOT / f"{arch}_{split}_pairs.csv")
        a = df["img1"].str.split("/", n=1).str[1]
        b = df["img2"].str.split("/", n=1).str[1]
        key = (a + "|" + b).to_numpy()
        same_as_first = True if split not in ref else bool(np.array_equal(key, ref[split]))
        ref.setdefault(split, key)
        lo, hi = np.where(a < b, a, b), np.where(a < b, b, a)
        df["upair"] = lo + "|" + hi                                   # unordered image pair
        s1, s2 = df["subject1"].astype(str), df["subject2"].astype(str)
        df["usub"] = np.where(s1 < s2, s1 + "|" + s2, s2 + "|" + s1)  # unordered subject pair
        for sg in SUBGROUPS:
            g = df[df.subgroup == sg]
            gen, imp = g[g.label == 1], g[g.label == 0]
            n_sub = pd.concat([g.subject1, g.subject2]).nunique()
            per_subj = pd.concat([imp.subject1, imp.subject2]).value_counts()
            per_cell = imp["usub"].value_counts()
            rows.append(dict(
                arch=arch, split=split, subgroup=sg, n_subjects=n_sub,
                n_genuine=len(gen), n_impostor=len(imp), impostor_to_genuine=len(imp) / len(gen),
                genuine_per_subject_min=int(gen.subject1.value_counts().min()),
                genuine_per_subject_max=int(gen.subject1.value_counts().max()),
                genuine_duplicate_rows=int(gen["upair"].duplicated().sum()),
                impostor_duplicate_rows=int(imp["upair"].duplicated().sum()),
                impostor_unique_image_pairs=int(imp["upair"].nunique()),
                impostor_possible_image_pairs=n_sub * (n_sub - 1) // 2 * 25 * 25,
                impostor_rows_per_subject_min=int(per_subj.min()),
                impostor_rows_per_subject_mean=float(per_subj.mean()),
                impostor_rows_per_subject_max=int(per_subj.max()),
                subject_pairs_possible=n_sub * (n_sub - 1) // 2, subject_pairs_sampled=len(per_cell),
                impostor_rows_per_subject_pair_min=int(per_cell.min()),
                impostor_rows_per_subject_pair_max=int(per_cell.max()),
                same_rows_as_sphereface_file=same_as_first))
    print(arch, "done", flush=True)

out = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT / "pair_sampling_audit.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(out[out.arch == "sphereface"].drop(columns=["arch"]).to_string(index=False))
print("all architectures share identical pair rows:", bool(out.same_rows_as_sphereface_file.all()))
