"""src/models/toxic_eval.py: metrics against hand computations, clustered standard errors."""
import numpy as np
import pandas as pd
import pytest

from src.models import toxic_eval as ev


def test_average_precision_hand_example():
    # Ranked: 1 (pos), 2 (neg), 3 (pos): AP = 0.5 * 1 + 0.5 * 2/3
    assert ev.average_precision([1, 0, 1], [0.9, 0.8, 0.7]) == pytest.approx(0.5 + 1 / 3)
    assert ev.average_precision([1, 1, 0, 0], [4, 3, 2, 1]) == 1.0
    assert np.isnan(ev.average_precision([0, 0], [1, 2]))


def test_average_precision_ties_are_one_block():
    # All scores tied: one threshold, precision = base rate, independent of row order.
    y = np.array([0, 1, 0, 0, 1])
    assert ev.average_precision(y, np.ones(5)) == pytest.approx(0.4)
    assert ev.average_precision(y[::-1], np.ones(5)) == pytest.approx(0.4)


def test_weights_equal_duplication():
    rng = np.random.default_rng(0)
    y, s = rng.integers(0, 2, 200), rng.random(200)
    w = rng.integers(1, 4, 200)
    assert ev.average_precision(y, s, w) == pytest.approx(ev.average_precision(np.repeat(y, w), np.repeat(s, w)))


def test_ratio_se_matches_binomial_when_rows_are_clusters():
    rng = np.random.default_rng(1)
    y = (rng.random(20_000) < 0.3).astype(float)
    R, se = ev.ratio_se(y, np.ones_like(y), np.arange(len(y)))
    assert se == pytest.approx(np.sqrt(R * (1 - R) / len(y)), rel=1e-3)


def test_clustering_inflates_se_for_duplicated_rows():
    rng = np.random.default_rng(2)
    y = (rng.random(5_000) < 0.3).astype(float)
    yy = np.repeat(y, 4)
    _, se_iid = ev.ratio_se(yy, np.ones_like(yy), np.arange(len(yy)))
    _, se_cl = ev.ratio_se(yy, np.ones_like(yy), np.repeat(np.arange(len(y)), 4))
    assert se_cl / se_iid == pytest.approx(2.0, rel=0.01)                 # sqrt(4 copies)


def test_lift_value_and_se_against_bootstrap():
    rng = np.random.default_rng(3)
    n = 30_000
    cl = rng.integers(0, 3_000, n)
    shock = rng.normal(0, 1, 3_000)[cl]                                     # shared within cluster
    y = (rng.random(n) < 1 / (1 + np.exp(-(shock - 1)))).astype(float)
    f = (shock + rng.normal(0, 1, n) > 0.5).astype(float)
    lift, se = ev.lift_se(y, f, cl)
    assert lift == pytest.approx((y[f == 1].mean()) / y.mean())
    boots = []
    for b in range(300):
        c = np.bincount(rng.integers(0, 3_000, 3_000), minlength=3_000)[cl]
        boots.append(((c * y * f).sum() / (c * f).sum()) / ((c * y).sum() / c.sum()))
    assert se == pytest.approx(np.std(boots), rel=0.15)


def test_clusters_are_60s_windows():
    t = np.array([0, 59_999, 60_000, 180_000, 179_999])
    np.testing.assert_array_equal(ev.clusters(t), [0, 0, 1, 3, 2])


def test_evaluate_per_fold_and_pooled():
    rng = np.random.default_rng(4)
    n = 4_000
    df = pd.DataFrame({"fold": np.repeat(["2026-01", "2026-02"], n // 2),
                       "t": np.sort(rng.integers(0, 10**9, n)),
                       "y": (rng.random(n) < 0.3).astype(float)})
    df["score"] = np.clip(0.3 + 0.3 * (df["y"] - 0.3) + rng.normal(0, 0.2, n), 0, 1)
    df.loc[5, "y"] = np.nan                                                 # ignored
    out = ev.evaluate(df, "y", "score", n_boot=20).set_index("fold")
    assert list(out.index) == ["2026-01", "2026-02", "pooled"]
    assert out.loc["pooled", "n"] == n - 1
    assert (out["pr_auc"] > out["base_rate"]).all()                         # informative score
    assert out.loc["2026-01", "lift@0.5"] > 1 and out.loc["2026-01", "lift@0.5_se"] > 0
    rand = ev.evaluate_fold(df["y"].fillna(0), rng.random(n), df["t"], n_boot=0)
    assert rand["pr_auc"] == pytest.approx(rand["base_rate"], abs=0.03)     # random score: AP ~ base rate


def test_bootstrap_ap_matches_weighted_ap():
    # The sort-once bootstrap must equal the direct weighted AP for the same weights.
    rng = np.random.default_rng(5)
    y, s = rng.integers(0, 2, 500).astype(float), np.round(rng.random(500), 2)   # ties included
    cl = ev.clusters(np.sort(rng.integers(0, 60_000 * 50, 500)))
    G = cl.max() + 1
    w = np.bincount(np.random.default_rng(9).integers(0, G, G), minlength=G).astype(float)[cl]
    o = np.argsort(-s, kind="stable")
    last = np.r_[s[o][1:] != s[o][:-1], True]
    assert ev._ap_sorted((y * w)[o], ((1 - y) * w)[o], last) == pytest.approx(ev.average_precision(y, s, w))


def test_top_fraction_flags_and_constant_score_null():
    s = np.array([0.9, 0.1, 0.5, 0.7, 0.3, 0.2, 0.8, 0.4, 0.6, 0.0])
    np.testing.assert_array_equal(np.flatnonzero(ev.top_fraction_flags(s, 0.2)), [0, 6])
    rng = np.random.default_rng(6)
    n = 50_000
    y = (rng.random(n) < 0.1).astype(float)
    out = ev.evaluate_fold(y, np.full(n, 0.1), np.arange(n) * 1000, thresholds=(), n_boot=0)
    assert out["lift@top10"] == pytest.approx(1.0, abs=0.08)
    assert out["recall@top10"] == pytest.approx(0.1, abs=0.01)
    assert out["pr_auc"] == pytest.approx(y.mean())                        # one tie block


def test_paired_ap_diff():
    rng = np.random.default_rng(7)
    n = 20_000
    y = (rng.random(n) < 0.1).astype(float)
    good = y + rng.normal(0, 1, n)
    cl = ev.clusters(np.arange(n) * 3000)
    d, se = ev.bootstrap_ap_diff(y, good, good, cl, n_boot=20)
    assert d == 0 and se == 0                                               # identical scores
    d, se = ev.bootstrap_ap_diff(y, good, rng.random(n), cl, n_boot=50)
    assert d == pytest.approx(ev.average_precision(y, good) - ev.average_precision(y, rng.random(n)), abs=0.02)
    assert d / se > 5
