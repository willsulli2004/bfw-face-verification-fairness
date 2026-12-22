"""A tiny synthetic stand-in for the BFW release, for the smoke test.

Writes BFW-Release/features/<arch>.zip for the four architectures with the
same member layout as the real release (<arch>/<subgroup>/<subject>/<image>.npy).
Each subject has its own random direction; images are that direction plus
noise, with a subgroup-dependent noise level so that the subgroups differ.
No real data is involved.
"""
import io
import zipfile
from pathlib import Path

import numpy as np

ARCHS = ["sphereface", "vgg16", "resnet50", "senet50"]
SUBGROUPS = ["asian_females", "asian_males", "black_females", "black_males",
             "indian_females", "indian_males", "white_females", "white_males"]


def write_fake_bfw(root, n_subjects=10, n_images=6, dim=16, seed=0):
    root = Path(root)
    features = root / "BFW-Release" / "features"
    features.mkdir(parents=True, exist_ok=True)
    for a, arch in enumerate(ARCHS):
        rng = np.random.default_rng(seed + a)
        with zipfile.ZipFile(features / f"{arch}.zip", "w") as z:
            for g, sg in enumerate(SUBGROUPS):
                noise = 0.8 + 0.1 * g
                for s in range(n_subjects):
                    subject = f"n{g:02d}{s:03d}"
                    centre = rng.normal(size=dim)
                    for i in range(n_images):
                        v = (centre + noise * rng.normal(size=dim) * np.sqrt(dim) / 3).astype(np.float32)
                        buf = io.BytesIO()
                        np.save(buf, v)
                        z.writestr(f"{arch}/{sg}/{subject}/{subject}_{i:04d}.npy", buf.getvalue())
    return root
