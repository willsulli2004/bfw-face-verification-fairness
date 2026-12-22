"""End-to-end smoke test on synthetic data.

Builds a tiny fake BFW release in a temporary folder, builds the pair files
with src/build_pairs.py, runs every analysis script listed in reproduce.STEPS,
then the table and figure builders, and checks that each script writes exactly
the result files it is listed with. BFW_SMOKE_TEST=1 lowers the bootstrap,
permutation and repeated-split counts (see common.iterations); the real run
never sets it. Needs scikit-learn and imbalanced-learn, as the real run does.
"""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

import reproduce
from synthetic import ARCHS, write_fake_bfw

pytest.importorskip("sklearn")
pytest.importorskip("imblearn")

SRC = reproduce.SRC
PAIR_COLUMNS = ["img1", "img2", "subject1", "subject2", "subgroup", "label", "cosine_sim"]


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("smoke")
    data = write_fake_bfw(root / "data")
    env = dict(os.environ, BFW_DATA_DIR=str(data), BFW_RESULTS_DIR=str(root / "results"),
               BFW_EMB_CACHE=str(root / "cache"), BFW_SMOKE_TEST="1", MPLBACKEND="Agg")
    return root, data, env


def run(script, env, *args):
    p = subprocess.run([sys.executable, str(SRC / script), *args], env=env, capture_output=True, text=True)
    assert p.returncode == 0, f"{script} failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}"
    return p.stdout


def test_pipeline_end_to_end(workspace):
    root, data, env = workspace
    results = root / "results"

    run("build_pairs.py", env)
    for arch in ARCHS:
        for split in ("train", "test"):
            df = pd.read_csv(data / f"{arch}_{split}_pairs.csv")
            assert list(df.columns) == PAIR_COLUMNS
            assert set(df.label) == {0, 1}

    seen = set()
    for script, _, outputs in reproduce.STEPS:
        before = set(os.listdir(results)) if results.exists() else set()
        run(script, env)
        after = set(os.listdir(results))
        assert set(outputs) <= after, f"{script} did not write {sorted(set(outputs) - after)}"
        assert after - before - set(outputs) == set(), f"{script} wrote unlisted files {sorted(after - before - set(outputs))}"
        for f in outputs:
            assert len(pd.read_csv(results / f)) > 0, f"{f} is empty"
        seen |= set(outputs)
    assert seen == set(os.listdir(results))

    run("tables.py", env, "--results", str(results), "--out", str(root / "tables"))
    assert len(list((root / "tables").glob("table*.md"))) == 5
    pytest.importorskip("matplotlib")
    run("figures.py", env, "--results", str(results), "--out", str(root / "figures"))
    assert (root / "figures" / "figure1_det.png").stat().st_size > 0
    assert (root / "figures" / "det_curves_by_subgroup.png").stat().st_size > 0
