"""src/features/toxic_folds.py: fold plan (holdout, minimum training window), per-fold half-spread
tables (no data at or after the cutoff), per-fold labels, group-aware masks."""
import numpy as np
import pandas as pd
import pytest

from src.features import toxic_folds as tf
from src.features import toxic_orders as to

DAY = tf.DAY_MS


def ms(s):
    return int(pd.Timestamp(s, tz="UTC").timestamp() * 1000)


def month_ts(months):
    return np.array([ms(m + "-15") for m in months], np.int64)


MONTHS = ["2025-11", "2025-12", "2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06",
          "2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12"]


# ---- fold plan: holdout and minimum training window ----

def test_plan_roles_on_project_calendar():
    plan = {f.name: f for f in tf.fold_plan(month_ts(MONTHS))}
    assert plan["2025-11"].role == "dropped_short_train" and plan["2025-12"].role == "dropped_short_train"
    assert plan["2025-12"].train_days == pytest.approx(3.0, abs=0.01)      # 2025-11-28 to 11-30 23:55
    assert [m for m, f in plan.items() if f.role == "fold"] == MONTHS[2:12]  # 2026-01 .. 2026-10
    assert plan["2026-11"].role == "holdout"
    assert plan["2026-12"].role == "unused_after_holdout"


def test_min_training_window_boundary():
    start = ms("2026-01-01")
    for days, role in ((29.999, "dropped_short_train"), (30.0, "fold")):
        data_start = start - tf.SPLIT_GAP_MS - int(days * DAY)
        f = tf.fold_plan(month_ts(["2026-01"]), holdout="2026-11", data_start=data_start)[0]
        assert f.role == role


def test_holdout_never_in_any_fold_or_table_window():
    t = np.sort(np.random.default_rng(0).integers(ms("2025-11-28"), ms("2026-12-09"), 50_000))
    plan = tf.fold_plan(t)
    ho = tf.holdout_fold(plan)
    in_ho = ho.test_mask(t)
    assert in_ho.any()
    for f in tf.walk_forward_folds(plan):
        assert not (f.train_mask(t) & in_ho).any() and not (f.test_mask(t) & in_ho).any()
        assert not (f.train_mask(t) & (t >= ho.test_start)).any()       # nothing after it either
        assert f.cutoff < ho.test_start                                     # table window ends before
    assert max(f.test_end for f in tf.walk_forward_folds(plan)) <= ho.test_start


def test_train_ends_gap_before_test():
    t = np.sort(np.random.default_rng(1).integers(ms("2025-11-28"), ms("2026-11-01"), 50_000))
    for f in tf.walk_forward_folds(tf.fold_plan(t)):
        tr, te = f.train_mask(t), f.test_mask(t)
        assert t[tr].max() < f.test_start - to.SPLIT_GAP_MS and t[te].min() >= f.test_start
        assert not (tr & te).any()


def test_group_aware_masks_keep_groups_whole():
    t = np.array([ms("2026-01-31 23:56"), ms("2026-02-01 00:01"), ms("2026-01-10"), ms("2026-02-10")])
    g = np.array([7, 7, 1, 2])
    f = next(x for x in tf.fold_plan(t, data_start=ms("2025-12-01")) if x.name == "2026-02")
    tr, te = f.train_mask(t, g), f.test_mask(t, g)
    np.testing.assert_array_equal(te, [False, False, False, True])        # group 7 placed in the gap
    np.testing.assert_array_equal(tr, [False, False, True, False])
    te_rows = f.test_mask(t)                                                # row-wise would split it
    assert te_rows[1] and not te_rows[0]


# ---- per-fold half-spread tables ----

def table_trades(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    t0 = ms("2026-03-01")
    return pd.DataFrame({"currency": rng.choice(["BTC", "ETH"], n), "t": np.sort(rng.integers(t0 - 40 * DAY, t0 + 20 * DAY, n)),
                         "k": rng.normal(0, 0.05, n), "T": np.full(n, 20 / 365), "h_vp": rng.gamma(2, 0.2, n)})


def test_table_uses_only_trades_before_cutoff_and_inside_window():
    tr = table_trades()
    cutoff = ms("2026-03-01") - tf.SPLIT_GAP_MS
    base = tf.halfspread_table(tr, cutoff)
    poisoned = tr.copy()
    late = poisoned["t"] >= cutoff                                          # test period and gap
    early = poisoned["t"] < cutoff - tf.HS_WINDOW_MS                        # before the window
    poisoned.loc[late | early, "h_vp"] = 1e6
    pd.testing.assert_frame_equal(base, tf.halfspread_table(poisoned, cutoff))
    inside = (tr["t"] >= cutoff - tf.HS_WINDOW_MS) & (tr["t"] < cutoff)
    w = tr[inside]
    cell = w[(w["currency"] == "BTC")]
    mb, tb = tf.cell_keys(cell["k"].to_numpy(), cell["T"].to_numpy())
    exp = pd.Series(cell["h_vp"].to_numpy()).groupby([mb, tb]).median()
    got = base.set_index(["currency", "m_bucket", "t_bucket"]).loc["BTC"]
    for (m, e), v in exp.items():
        if (pd.Series(mb == m) & pd.Series(tb == e)).sum() >= tf.HS_MIN_N:
            assert got.loc[(m, e), "h_vp"] == pytest.approx(v)


def test_planted_leaky_window_is_caught(monkeypatch):
    # A table that also reads the test period changes when test-period data changes: the poisoning
    # check above would fail for it, so the check can catch that bug.
    tr = table_trades()
    cutoff = ms("2026-03-01") - tf.SPLIT_GAP_MS
    leaky = lambda d, c: tf.halfspread_table(d, c + 20 * DAY, window_ms=tf.HS_WINDOW_MS + 20 * DAY)
    poisoned = tr.copy()
    poisoned.loc[poisoned["t"] >= cutoff, "h_vp"] = 1e6
    assert not leaky(tr, cutoff).equals(leaky(poisoned, cutoff))


def test_table_fallback_and_no_threshold_rules():
    cutoff = ms("2026-03-01")
    t = np.full(300, cutoff - DAY)
    tr = pd.DataFrame({"currency": "BTC", "t": t, "T": 20 / 365,
                       "k": np.r_[np.zeros(250), np.full(50, 0.3 * np.sqrt(20 / 365))],
                       "h_vp": np.r_[np.full(250, 0.4), np.full(50, 2.0)]})
    tab = tf.halfspread_table(tr, cutoff).set_index(["currency", "m_bucket", "t_bucket"])
    e = "[7.0, 30.0)"
    assert tab.loc[("BTC", "(-0.2, 0.2]", e), "source"] == "cell" and tab.loc[("BTC", "(-0.2, 0.2]", e), "h_vp"] == 0.4
    assert tab.loc[("BTC", "(0.2, 0.5]", e), "source"] == "expiry_fallback"   # 50 < 200 trades
    assert tab.loc[("BTC", "(0.2, 0.5]", e), "h_vp"] == 0.4                    # median of all 300
    assert tab.loc[("ETH", "(-0.2, 0.2]", e), "source"] == "none"              # no ETH trades
    neg = tr.assign(h_vp=-0.1)
    assert (tf.halfspread_table(neg, cutoff, require_positive=True)["source"] == "none").all()


def test_fold_labels_effective_rule_math():
    o = pd.DataFrame({"currency": ["BTC", "BTC", "ETH"], "k": [0.0, 0.0, 0.0], "T": [20 / 365] * 3,
                      "vega_coin_w": [0.5, 0.5, 0.5], "price": [0.02] * 3, "markout_10s": [0.003, 0.001, 0.009],
                      "markout_60s": [0.003, np.nan, 0.009], "markout_5m": [0.003, 0.001, 0.009]})
    tab = pd.DataFrame({"currency": ["BTC", "ETH"], "m_bucket": ["(-0.2, 0.2]"] * 2,
                        "t_bucket": ["[7.0, 30.0)"] * 2, "h_vp": [0.4, np.nan]})
    lab = tf.fold_labels(o, tab, "effective")
    np.testing.assert_allclose(lab["threshold_coin"].to_numpy()[:2], [0.002, 0.002])
    assert lab["toxic_10s"].tolist()[:2] == [1.0, 0.0]
    assert np.isnan(lab["toxic_60s"].iloc[1])                               # unlabelled markout
    assert np.isnan(lab["toxic_10s"].iloc[2])                               # no threshold


# ---- fee-inclusive break-even threshold ----

def test_maker_fee_cap():
    # min(0.0003, 12.5% of price): the cap binds below a price of 0.0024 coin.
    np.testing.assert_allclose(tf.maker_fee_coin([0.0008, 0.0024, 0.01, 0.2]),
                               [0.0001, 0.0003, 0.0003, 0.0003])


def test_tick_step():
    np.testing.assert_allclose(tf.tick_coin([0.0049, 0.005, 0.03]), [0.0001, 0.0005, 0.0005])


def test_breakeven_threshold_cases():
    # H = h / 100 * vega.
    # a) H = 0.004, price 0.02: 0.004 - 0.0003 = 0.0037 > tick 0.0005 -> 0.0037
    # b) H = 0.0006, price 0.02: 0.0006 - 0.0003 = 0.0003 < tick 0.0005 -> floor 0.0005
    # c) H = 0.0002, price 0.003: 0.0002 - 0.0003 < 0 -> small tick 0.0001
    # d) H = 0.0004, price 0.0016: capped fee 0.0002 -> 0.0002 > tick 0.0001
    # e) negative h (taker traded through mark): floor
    # f) no table value: NaN
    h = np.array([0.8, 0.12, 0.04, 0.08, -0.5, np.nan])
    vega = np.full(6, 0.5)
    price = np.array([0.02, 0.02, 0.003, 0.0016, 0.02, 0.02])
    np.testing.assert_allclose(tf.breakeven_threshold(h, vega, price),
                               [0.0037, 0.0005, 0.0001, 0.0002, 0.0005, np.nan])


def test_breakeven_labels_floor_flag_and_scale():
    o = pd.DataFrame({"currency": ["BTC"] * 3, "k": [0.0] * 3, "T": [20 / 365] * 3, "vega_coin_w": [0.5] * 3,
                      "price": [0.02, 0.02, 0.003], "markout_10s": [0.0006, 0.0004, 0.00011],
                      "markout_60s": [0.0006, 0.0004, 0.00011], "markout_5m": [0.0006, 0.0004, 0.00011]})
    tab = pd.DataFrame({"currency": ["BTC"], "m_bucket": ["(-0.2, 0.2]"], "t_bucket": ["[7.0, 30.0)"], "h_vp": [0.12]})
    lab = tf.fold_labels(o, tab)                                            # breakeven by default
    # H = 0.12 / 100 * 0.5 = 0.0006; H - fee = 0.0003: below the 0.0005 tick at price 0.02 (floor),
    # above the 0.0001 tick at price 0.003 (no floor).
    np.testing.assert_allclose(lab["threshold_coin"], [0.0005, 0.0005, 0.0003])
    assert lab["floor_binds"].tolist() == [1.0, 1.0, 0.0]
    assert lab["toxic_60s"].tolist() == [1.0, 0.0, 0.0]
    np.testing.assert_allclose(lab["threshold_vp"], np.array([0.0005, 0.0005, 0.0003]) / 0.5 * 100)
    lab2 = tf.fold_labels(o, tab, scale=2.0)
    np.testing.assert_allclose(lab2["threshold_coin"], [0.001, 0.001, 0.0006])
    assert lab2["toxic_60s"].tolist() == [0.0, 0.0, 0.0]


def test_breakeven_table_keeps_non_positive_medians():
    cutoff = ms("2026-03-01")
    tr = pd.DataFrame({"currency": "BTC", "t": np.full(300, cutoff - DAY), "T": 20 / 365, "k": 0.0,
                       "h_vp": -0.1})
    tab = tf.halfspread_table(tr, cutoff).set_index(["currency", "m_bucket", "t_bucket"])
    assert tab.loc[("BTC", "(-0.2, 0.2]", "[7.0, 30.0)"), "h_vp"] == pytest.approx(-0.1)
    old = tf.halfspread_table(tr, cutoff, require_positive=True)
    assert (old["source"] == "none").all()


def test_effective_half_spread_sign():
    np.testing.assert_allclose(tf.effective_half_spread_vp([0.011, 0.009], [0.010, 0.010], [1, -1], [0.5, 0.5]),
                               [0.2, 0.2])


def test_real_fold_tables_end_before_test_and_holdout():
    from src.db.connection import REPO_ROOT
    p = REPO_ROOT / "results" / "phase3_halfspread_folds.csv"
    if not p.exists():
        pytest.skip("fold tables not built")
    tab = pd.read_csv(p)
    for m, g in tab.groupby("month"):
        start = ms(m + "-01")
        assert (g["cutoff_ms"] == start - tf.SPLIT_GAP_MS).all()
        assert (g["window_start_ms"] == g["cutoff_ms"] - tf.HS_WINDOW_MS).all()
    folds = tab[tab["role"] == "fold"]
    assert folds["cutoff_ms"].max() < ms(tf.HOLDOUT_MONTH + "-01")


# ---- sweep grouping ----

def test_sweep_groups_merge_across_instruments():
    df = pd.DataFrame({"currency": ["BTC"] * 4 + ["ETH"], "instrument_name": ["A", "B", "A", "C", "A"],
                       "t": [5, 5, 5, 6, 5], "side": [1, 1, -1, 1, 1]})
    o, s = to.group_ids(df, "order"), to.group_ids(df, "sweep")
    assert len(set(o)) == 5
    assert s[0] == s[1] and len(set(s)) == 4                                # A and B buys at t=5 merge


# ---- inner validation split (fifth round) ----

def test_inner_split_no_overlap_and_gap():
    t = np.arange(ms("2026-01-01"), ms("2026-03-01"), 60_000, dtype=np.int64)   # one order a minute
    folds = {f.name: f for f in tf.walk_forward_folds(tf.fold_plan(t))}
    f = folds["2026-02"]
    train, test = f.train_mask(t), f.test_mask(t)
    inner, val = tf.inner_split(t, train, f.cutoff)
    assert not (inner & val).any() and not (val & test).any() and not (inner & test).any()
    assert (inner | val).sum() < train.sum()                                   # the gap drops rows
    assert t[val].max() < f.cutoff < t[test].min()
    assert t[val].min() - t[inner].max() > tf.SPLIT_GAP_MS                     # gap respected
    span = f.cutoff - t[train].min()
    assert t[val].min() == pytest.approx(f.cutoff - 0.2 * span, abs=60_000)    # last 20% of period
    assert val.sum() == pytest.approx(0.2 * train.sum(), rel=0.01)


def test_vip1_fee_tier():
    # VIP1: min(0.00025, 10.42% of price). Cap binds below a price of 0.0024.
    np.testing.assert_allclose(tf.maker_fee_coin([0.001, 0.02], tf.VIP1), [0.0001042, 0.00025])
    # H = 0.0008 at price 0.02: Standard 0.0005 (= tick floor), VIP1 0.00055 (above the floor).
    np.testing.assert_allclose(tf.breakeven_threshold([0.16], [0.5], [0.02]), [0.0005])
    np.testing.assert_allclose(tf.breakeven_threshold([0.16], [0.5], [0.02], tf.VIP1), [0.00055])
