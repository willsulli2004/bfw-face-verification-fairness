"""Unit tests of the shared metric, threshold and resampling code (no data needed)."""
import numpy as np
import pytest

import common as c


def _toy(seed=0, n=400):
    rng = np.random.default_rng(seed)
    sg = np.repeat(np.arange(8), n).astype(np.int8)
    label = np.tile(np.r_[np.ones(n // 5), np.zeros(n - n // 5)], 8).astype(np.int8)
    score = rng.normal(size=8 * n) + 2.0 * label + 0.1 * sg
    return score, label, sg


def test_metric_definitions():
    far = np.array([0.01, 0.02, 0.04, 0.01, 0.01, 0.01, 0.005, 0.01])
    frr = np.array([0.10, 0.20, 0.10, 0.30, 0.10, 0.10, 0.10, 0.15])
    sr = 0.2 * (1 - frr) + 0.8 * far
    m = {k: v[0] for k, v in c.fairness(far, frr, sr).items()}
    assert m["FAR_gap"] == pytest.approx(0.035)
    assert m["FRR_gap"] == pytest.approx(0.20)
    assert m["EO"] == pytest.approx(0.20)               # larger of FAR gap and TPR gap
    assert m["FNMR_ratio"] == pytest.approx(3.0)
    assert m["FMR_ratio"] == pytest.approx(8.0)
    assert m["DP"] == pytest.approx(sr.max() - sr.min())


def test_ratio_denominator_floor():
    far = np.array([0.0] + [0.01] * 7)
    m = c.fairness(far, np.full(8, 0.1), np.full(8, 0.2))
    assert m["FMR_ratio"][0] == pytest.approx(0.01 / c.EPS)


def test_point_metrics_and_match_rule():
    score, label, sg = _toy()
    t = float(np.quantile(score[label == 0], 0.99))
    m, far, frr, sr = c.point_metrics(score >= t, label, sg)
    assert m["overall_FAR"] == pytest.approx((score[label == 0] >= t).mean())
    assert m["overall_FRR"] == pytest.approx((score[label == 1] < t).mean())
    assert far.shape == frr.shape == sr.shape == (8,)


def test_joint_threshold_minimises_objective():
    rng = np.random.default_rng(1)
    gen, imp = rng.normal(2, 1, 500), rng.normal(0, 1, 2000)
    target = 0.2
    t = c._joint_threshold(gen, imp, target)
    far, frr = (imp >= t).mean(), (gen < t).mean()
    obj = max(abs(np.log(far / c.TARGET_FAR)), abs(np.log(frr / target)))
    for cand in np.unique(np.r_[gen, imp])[::25]:
        f, r = (imp >= cand).mean(), (gen < cand).mean()
        with np.errstate(divide="ignore"):
            o = max(abs(np.log(f / c.TARGET_FAR)), abs(np.log(r / target)))
        assert obj <= o + 1e-12


def _subject_pairs(seed=2, n_sub=5, per=6):
    """Test-set-like pairs: per subgroup, genuine pairs per subject and impostors between subjects."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(8):
        subs = [f"s{g}_{i}" for i in range(n_sub)]
        for s in subs:
            rows += [(g, s, s, 1, rng.normal(2)) for _ in range(per)]
        for _ in range(4 * n_sub * per):
            a, b = rng.choice(n_sub, 2, replace=False)
            rows.append((g, subs[a], subs[b], 0, rng.normal(0)))
    g, s1, s2, l, sc = map(np.array, zip(*rows))
    return dict(sg=g.astype(np.int8), subj1=s1, subj2=s2, label=l.astype(np.int8), score=sc)


def test_bootstrap_all_ones_reproduces_point_estimate():
    test = _subject_pairs()
    acc = test["score"] >= 1.5
    m, *_ = c.point_metrics(acc, test["label"], test["sg"])
    tabs = c.subject_tables(test, acc)
    ones = [np.ones((1, len(t["subjects"]))) for t in tabs]
    b = c.fairness(*c.boot_rates(tabs, ones))
    for k in ["DP", "EO", "FNMR_ratio", "FMR_ratio", "FAR_gap", "FRR_gap"]:
        assert b[k][0] == pytest.approx(m[k])


def test_draw_counts_are_reproducible_resamples():
    a = c.draw_counts([5, 7], 50, 42)
    b = c.draw_counts([5, 7], 50, 42)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert a[0].shape == (50, 5) and (a[0].sum(1) == 5).all() and (a[1].sum(1) == 7).all()


def test_percentile_interval():
    assert c.ci(np.arange(1001)) == (25.0, 975.0)


def test_repeated_split_pairs():
    idx, k = {}, 0
    for g, sg in enumerate(c.SUBGROUPS):
        idx[sg] = {}
        for s in range(10):
            idx[sg][f"{g}_{s}"] = list(range(k, k + 4))
            k += 4
    p1, t1 = c.build_split_pairs(3, idx)
    p2, t2 = c.build_split_pairs(3, idx)
    assert t1 == t2 and all(np.array_equal(p1["test"][x], p2["test"][x]) for x in p1["test"])
    assert len(t1) == 8 * 2                                            # 20% of 10 subjects per subgroup
    for split in ("train", "test"):
        d = p1[split]
        n_gen, n_imp = (d["label"] == 1).sum(), (d["label"] == 0).sum()
        assert n_imp == 4 * n_gen
        imp = d["label"] == 0
        assert ((d["i1"][imp] // 4) != (d["i2"][imp] // 4)).all()    # impostors: different subjects
        assert ((d["i1"][~imp] // 4) == (d["i2"][~imp] // 4)).all()   # genuine: same subject


def test_defaults_are_the_published_settings():
    assert not c.SMOKE_TEST
    assert c.iterations(2000, 20) == 2000
    assert c.SPLIT_SEEDS == list(range(1, 21))
    assert (c.TARGET_FAR, c.FSN_K, c.FSN_MIN_PAIRS) == (0.01, 100, 100)
