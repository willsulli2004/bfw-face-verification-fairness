"""The committed results/ and tables/ are consistent with the scripts."""
import re

import pandas as pd

import reproduce
import tables

RESULTS = reproduce.REPO / "results"


def test_every_result_file_is_written_by_a_listed_script():
    listed = [f for _, _, outs in reproduce.STEPS for f in outs]
    assert len(listed) == len(set(listed)), "two scripts write the same file"
    assert set(listed) == {p.name for p in RESULTS.glob("*.csv")}


def test_listed_outputs_match_the_names_in_each_script():
    for script, _, outputs in reproduce.STEPS:
        text = (reproduce.SRC / script).read_text()
        lines = [l for l in text.splitlines() if "to_csv(OUT /" in l or l.startswith("F_")]
        written = set(re.findall(r'OUT / "([^"]+\.csv)"', "\n".join(lines)))
        assert written == set(outputs), script


def test_tables_rebuild_identically(tmp_path):
    tables.main(["--results", str(RESULTS), "--out", str(tmp_path)])
    for f in tables.TABLES:
        assert (tmp_path / f).read_text(encoding="utf-8") == \
            (reproduce.REPO / "tables" / f).read_text(encoding="utf-8"), f


def test_dp_intervals_agree_with_baseline_file():
    a = pd.read_csv(RESULTS / "baseline_metrics_ci.csv").set_index("arch")
    b = pd.read_csv(RESULTS / "dp_intervals.csv").set_index("arch")
    assert (a[["DP", "DP_lo", "DP_hi"]] - b.loc[a.index, ["DP", "DP_lo", "DP_hi"]]).abs().max().max() < 1e-12


def test_selection_rate_is_the_pair_mix_of_tpr_and_far():
    d = pd.read_csv(RESULTS / "per_subgroup_by_method.csv")
    g = d[d.method == "global"]
    assert ((0.2 * g.TPR + 0.8 * g.FAR - g.selection_rate).abs() < 1e-12).all()
