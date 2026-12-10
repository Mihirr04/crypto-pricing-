"""src/features/toxic_orders.py: OTM filter, perp-trade filter, order grouping, group-aware splits.

The perp-trade filter is checked against a naive scan of the raw bars (is there a perpetual bar
whose last trade lies in [t, t + N]?). A planted bug (looking at the perp's age before t instead of
the label window) must fail that check, so the check can catch a wrong filter.
"""
import numpy as np
import pandas as pd
import pytest

from src.features import toxic_dataset as td
from src.features import toxic_orders as to
from tests.test_toxic_dataset import inputs

D = 86_400_000


@pytest.fixture(scope="module")
def labelled():
    """Pipeline output on synthetic inputs whose perpetual trades rarely (some windows have none)."""
    trades, bars = inputs(seed=5)
    rng = np.random.default_rng(5)
    perp = bars["is_perp"].to_numpy(bool)
    keep = ~perp | (rng.random(len(bars)) < 0.02)          # keep 2% of perp bars
    bars = bars[keep].reset_index(drop=True)
    out = td.build_in_memory(trades, bars, "BTC", td.load_table())
    pop = out[(out["excl_reason"] == "") & (out["drop_reason"] == "")].copy()
    perp_ts = np.sort(bars.loc[bars["is_perp"], "last_trade_ts_ms"].to_numpy(np.int64))
    return pop, perp_ts


def naive_perp_traded(t: np.ndarray, n: int, perp_ts: np.ndarray) -> np.ndarray:
    return np.array([bool(((perp_ts >= x) & (perp_ts <= x + n)).any()) for x in t])


# ---- OTM filter ----

def test_is_otm_definition():
    K = np.array([90, 100, 110, 90, 100, 110], float)
    call = np.array([1, 1, 1, 0, 0, 0], bool)
    np.testing.assert_array_equal(td.is_otm(K, np.full(6, 100.0), call),
                                  [False, True, True, True, False, False])   # K = F: OTM call, ITM put


def test_split_otm_partitions_rows_and_matches_pipeline_flag(labelled):
    pop, _ = labelled
    otm, itm = to.split_otm(pop)
    assert len(otm) + len(itm) == len(pop) and len(otm) > 0 and len(itm) > 0
    assert not set(otm.index) & set(itm.index)
    assert otm["otm"].astype(bool).all() and not itm["otm"].astype(bool).any()   # same rule as prepare()
    c = otm["is_call"].astype(bool)
    assert (otm.loc[c, "K"] >= otm.loc[c, "F0"]).all() and (otm.loc[~c, "K"] < otm.loc[~c, "F0"]).all()


# ---- perp-trade filter ----

def test_perp_traded_boundaries():
    df = pd.DataFrame({"perp_age_end_10s_ms": [0, 9_999, 10_000, 10_001, np.nan]})
    np.testing.assert_array_equal(to.perp_traded(df, "10s"), [True, True, True, False, False])


def test_perp_filter_matches_naive_bar_scan(labelled):
    pop, perp_ts = labelled
    f = to.apply_perp_filter(pop)
    lost_any = 0
    for name, n in td.HORIZONS.items():
        had = pop[f"toxic_{name}"].notna().to_numpy()
        naive = naive_perp_traded(pop["t"].to_numpy(np.int64), n, perp_ts)
        kept = f[f"toxic_{name}"].notna().to_numpy()
        np.testing.assert_array_equal(kept, had & naive)
        lost = had & ~naive
        lost_any += lost.sum()
        assert (f.loc[lost, f"label_drop_{name}"] == "no_perp_trade").all()
        assert f.loc[lost, f"markout_{name}"].isna().all()
        # A dropped window is theta only: the forward did not move.
        np.testing.assert_allclose(pop.loc[lost, f"F_{name}"], pop.loc[lost, "F0"], rtol=1e-12)
    assert lost_any > 0                                     # the sparse perp produced such windows


def test_planted_perp_filter_bug_is_caught(labelled, monkeypatch):
    pop, perp_ts = labelled
    # Bug: checks that the perp traded within N before t, not inside the label window.
    monkeypatch.setattr(to, "perp_traded",
                        lambda df, name: df["perp_age_ms"].to_numpy(float) <= td.HORIZONS[name])
    f = to.apply_perp_filter(pop)
    had = pop["toxic_10s"].notna().to_numpy()
    naive = naive_perp_traded(pop["t"].to_numpy(np.int64), 10_000, perp_ts)
    assert (f["toxic_10s"].notna().to_numpy() != (had & naive)).any()


# ---- order grouping ----

def fills():
    """Two fills of one order (same ccy, instrument, t, side) and one separate order."""
    base = {"currency": "BTC", "instrument_name": "X", "expiry_ms": 0, "K": 1.0, "is_call": True,
            "otm": True, "F0": 1.0, "forward_method": "f", "basis_staleness_ms": 0, "perp_age_ms": 0,
            "vega_coin": 1.0, "half_spread_vp": 1.0, "half_spread_source": "cell", "is_eth": 0.0,
            "secs_since_last": 3.0, "perp_ret_1m": 0.0, "perp_ret_5m": 0.0, "flow_imb_1m": 0.0,
            "flow_imb_5m": 0.0, "d_atm_iv_1h": 0.0, "k": 0.1, "T": 0.1, "size_ratio": 9.0}
    rows = [dict(base, trade_id=1, t=1000, side=1, amount=1.0, price=0.010, iv=0.5, half_spread_coin=0.002),
            dict(base, trade_id=2, t=1000, side=1, amount=3.0, price=0.011, iv=0.6, half_spread_coin=0.002),
            dict(base, trade_id=3, t=1000, side=-1, amount=2.0, price=0.009, iv=0.5, half_spread_coin=0.002)]
    df = pd.DataFrame(rows)
    for name in td.HORIZONS:
        df[f"markout_{name}"] = [0.006, 0.001, 0.003]
        df[f"label_drop_{name}"] = ""
        df[f"F_{name}"] = 1.0
        df[f"perp_age_end_{name}_ms"] = 0.0
    return df


def test_to_orders_fill_weighted_label():
    o = to.to_orders(fills()).set_index("side")
    assert len(o) == 2 and o.loc[1, "n_fills"] == 2 and o.loc[1, "amount"] == 4.0
    # (1 * 0.006 + 3 * 0.001) / 4 = 0.00225 > 0.002: toxic, though the larger fill alone is not.
    assert o.loc[1, "markout_60s"] == pytest.approx(0.00225)
    assert o.loc[1, "toxic_60s"] == 1.0 and o.loc[-1, "toxic_60s"] == 1.0
    assert o.loc[1, "price"] == pytest.approx((0.010 + 3 * 0.011) / 4)
    assert o.loc[1, "secs_since_last"] == 3.0


def test_order_size_ratio_is_strictly_trailing():
    # 25 earlier orders of size 1 in one bucket, then two orders in the same ms of sizes 4 and 6.
    t = np.r_[np.arange(25) * 1000, 30_000, 30_000]
    a = np.r_[np.ones(25), 4.0, 6.0]
    r = to.trailing_median_ratio(t, a, np.zeros(27, int))
    assert np.isnan(r[:20]).all() and r[20] == 1.0          # needs SIZE_MIN_N earlier orders
    np.testing.assert_allclose(r[25:], [4.0, 6.0])         # same-ms orders do not see each other


# ---- group-aware walk-forward splits ----

def ms(s):
    return int(pd.Timestamp(s, tz="UTC").timestamp() * 1000)


def test_splits_keep_groups_whole_and_respect_gap():
    t = np.array([ms("2026-01-10"), ms("2026-01-31 23:56"), ms("2026-02-01 00:01"),   # group 7 straddles
                  ms("2026-01-31 23:54"), ms("2026-02-03"), ms("2026-03-02")])
    g = np.array([1, 7, 7, 2, 3, 4])
    folds = {m: (tr, te) for m, tr, te in to.walk_forward_splits(t, g)}
    assert list(folds) == ["2026-02", "2026-03"]
    tr, te = folds["2026-02"]
    for gid in np.unique(g):                                 # never on both sides
        assert not (tr[g == gid].any() and te[g == gid].any())
    np.testing.assert_array_equal(tr, [True, False, False, True, False, False])   # group 7 is in the gap
    np.testing.assert_array_equal(te, [False, False, False, False, True, False])
    assert t[tr].max() < ms("2026-02-01") - to.SPLIT_GAP_MS                      # labels end before test
    tr3, te3 = folds["2026-03"]
    assert tr3[[0, 1, 2, 3, 4]].all() and te3[5] and not tr3[5]                    # expanding


def test_rowwise_split_would_break_group():
    # The same data split per row (no groups) puts group 7 on both sides of February's boundary:
    # this is what the group-aware split prevents.
    t = np.array([ms("2026-01-10"), ms("2026-01-31 23:50"), ms("2026-02-01 00:01"), ms("2026-02-05")])
    g = np.array([1, 7, 7, 3])
    m, tr, te = next(iter(to.walk_forward_splits(t, None)))
    assert m == "2026-02" and tr[g == 7].any() and te[g == 7].any()
    m, tr, te = next(iter(to.walk_forward_splits(t, g)))
    assert m == "2026-02" and tr[g == 7].all() and not te[g == 7].any()


def test_splits_on_real_orders_have_gap():
    from src.db.connection import REPO_ROOT
    p = REPO_ROOT / "data" / "phase3" / "toxic_orders_otm.parquet"
    if not p.exists():
        pytest.skip("v1 order table not built")
    o = pd.read_parquet(p, columns=["t", "currency", "instrument_name", "side"])
    assert not o.duplicated(["currency", "instrument_name", "t", "side"]).any()   # one row per order
    t = o["t"].to_numpy(np.int64)
    for m, tr, te in to.walk_forward_splits(t, np.arange(len(o))):
        start = ms(m + "-01")
        assert not (tr & te).any()
        assert t[tr].max() < start - to.SPLIT_GAP_MS and t[te].min() >= start
