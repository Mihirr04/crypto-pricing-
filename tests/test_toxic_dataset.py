"""src/features/toxic_dataset.py: labels, features against naive versions, no lookahead.

No-lookahead check (as in tests/test_vol_dataset.py): rerun the pipeline for sampled trades on
inputs truncated to what was known before t (option trades strictly before t plus the trade
itself, bars whose last trade is at or before t - 1 ms). Every feature must be identical.
Planted bugs: a deliberately leaky feature must make the checks fail, so the checks can catch it.
"""
import numpy as np
import pandas as pd
import pytest

from src.features import toxic_dataset as td
from src.features.forward import MS_PER_YEAR
from src.pricing import black76
from tests.test_vol_dataset import synthetic_inputs

H = 3_600_000
FEATURE_COLS = td.FEATURES + ["F0", "iv", "basis_staleness_ms", "half_spread_coin", "drop_reason"]


@pytest.fixture(scope="module")
def table():
    return td.load_table()


def inputs(seed=3):
    """Phase 2 synthetic inputs plus sizes, instruments, same-ms trades and excluded trades."""
    trades, bars = synthetic_inputs(seed)
    rng = np.random.default_rng(seed)
    n = len(trades)
    trades["amount"] = np.round(rng.lognormal(0, 1, n), 1).clip(0.1)
    trades["instrument_name"] = (trades["expiry_ms"].astype(str) + "-" + trades["strike"].astype(int).astype(str)
                                 + "-" + trades["option_type"])
    dup = rng.choice(n - 1, 40, replace=False)                 # 40 trades share a ms with the next
    t = trades["t"].to_numpy().copy()
    t[dup + 1] = t[dup]
    trades["t"] = t
    trades["is_block"] = rng.random(n) < 0.02
    trades["is_combo"] = rng.random(n) < 0.02
    trades["is_liq"] = rng.random(n) < 0.01
    return trades.sort_values("t", kind="stable").reset_index(drop=True), bars


def run(trades, bars, table, halts=None):
    return td.build_in_memory(trades, bars, "BTC", table, halts).set_index("trade_id")


# ---- units ----

def test_exclusion_order():
    tr = pd.DataFrame({"is_block": [1, 0, 0, 0, 0], "is_combo": [1, 1, 0, 0, 0], "is_liq": [1, 1, 1, 0, 0],
                       "t": [5, 5, 5, 9, 5], "expiry_ms": [8, 8, 8, 8, 8]}).astype({"is_block": bool,
                                                                                  "is_combo": bool, "is_liq": bool})
    assert list(td.exclusion_reason(tr)) == ["block", "combo", "liquidation", "post_expiry", ""]


def test_halt_mask_overlap():
    halts = pd.DataFrame({"start_ms": [100, 1000], "end_ms": [900, 1100]})
    t = np.array([0, 50, 95, 500, 905, 950, 1101, 1200])
    np.testing.assert_array_equal(td.halt_mask(t, 10, halts),
                                  [False, False, True, True, False, False, False, False])
    np.testing.assert_array_equal(td.halt_mask(np.array([950]), 60, halts), [True])   # 950+60 >= 1000


def test_load_halts_units(tmp_path):
    # Regression: pandas parsed the timestamps at us resolution and // 10**6 gave seconds.
    pd.DataFrame({"start_utc": ["2025-12-16T09:00:01+00:00", "2026-01-01T00:00:00+00:00"],
                  "minutes": [26.5, 5.0], "halt": [True, False]}).to_csv(tmp_path / "w.csv", index=False)
    h = td.load_halts(tmp_path / "w.csv")
    assert len(h) == 1 and h["start_ms"].iloc[0] == 1765875601000
    assert h["end_ms"].iloc[0] - h["start_ms"].iloc[0] == 26.5 * 60_000


def test_labels_math(table):
    trades, bars = inputs()
    out = run(trades, bars, table)
    pop = out[(out["excl_reason"] == "") & (out["drop_reason"] == "")]
    assert len(pop) > 500
    # V(t) at the trade's own IV is the trade price (solver tolerance).
    np.testing.assert_allclose(pop["v0"], pop["price"], atol=1e-8)
    perp_ts, perp_px = bars[bars["is_perp"]].sort_values("last_trade_ts_ms")[["last_trade_ts_ms", "last_price"]].T.to_numpy()
    for tid in pop.index[::97]:
        r = pop.loc[tid]
        for name, n in td.HORIZONS.items():
            if not np.isfinite(r[f"markout_{name}"]):
                continue
            p0 = perp_px[np.searchsorted(perp_ts, r["t"] - 1, "right") - 1]
            pN = perp_px[np.searchsorted(perp_ts, r["t"] + n, "right") - 1]
            FN = r["F0"] * pN / p0
            vN = black76.price(FN, r["K"], r["T"] - n / MS_PER_YEAR, r["iv"], r["is_call"]) / FN
            assert r[f"markout_{name}"] == pytest.approx(r["side"] * (vN - r["price"]), abs=1e-9)
            vega = black76.vega(r["F0"], r["K"], r["T"], r["iv"]) / r["F0"]
            assert r["half_spread_coin"] == pytest.approx(r["half_spread_vp"] / 100 * vega)
            assert r[f"toxic_{name}"] == float(r[f"markout_{name}"] > r["half_spread_coin"])


def test_halted_horizons_have_no_label(table):
    trades, bars = inputs()
    t_mid = int(trades["t"].median())
    halts = pd.DataFrame({"start_ms": [t_mid + 30_000], "end_ms": [t_mid + 90_000]})
    out = run(trades, bars, table, halts)
    pop = out[(out["excl_reason"] == "") & (out["drop_reason"] == "")]
    near = pop[(pop["t"] > t_mid) & (pop["t"] < t_mid + 19_000)]      # 10 s ends before the halt; 60 s and 5 m reach it
    assert len(near) and near["toxic_10s"].notna().all()
    assert near["toxic_5m"].isna().all() and (near["label_drop_5m"] == "halt").all()


def test_flow_features_match_naive(table):
    trades, bars = inputs()
    out = run(trades, bars, table)
    ob = out[out["excl_reason"] == ""]
    for tid in ob.index[::53]:
        r = ob.loc[tid]
        w = ob[(ob["t"] >= r["t"] - 60_000) & (ob["t"] < r["t"])]
        exp = (w["side"] * w["amount"]).sum() / w["amount"].sum() if len(w) else 0.0
        assert r["flow_imb_1m"] == pytest.approx(exp)
        prev = ob[(ob["instrument_name"] == r["instrument_name"]) & (ob["t"] < r["t"])]
        exp_gap = (r["t"] - prev["t"].max()) / 1000 if len(prev) else np.nan
        np.testing.assert_allclose(r["secs_since_last"], exp_gap)
        if np.isfinite(r["size_ratio"]):
            m, tb = td.buckets(np.array([r["k"]]), np.array([r["T"]]))
            mb, tbb = td.buckets(ob["k"].to_numpy(), ob["T"].to_numpy())
            same = ob[(mb.to_numpy() == m[0]) & (tbb.to_numpy() == tb[0])
                      & (ob["t"] >= r["t"] - td.SIZE_WINDOW_MS) & (ob["t"] < r["t"])]
            assert len(same) >= td.SIZE_MIN_N
            assert r["size_ratio"] == pytest.approx(r["amount"] / same["amount"].median())


# ---- no lookahead ----

def truncate(trades, bars, row):
    tr = trades[(trades["t"] < row["t"]) | (trades["trade_id"] == row["trade_id"])]
    return tr, bars[bars["last_trade_ts_ms"] <= row["t"] - 1]


def lookahead_mismatches(trades, bars, table, sample_ids) -> list[str]:
    full = run(trades, bars, table)
    bad = []
    for tid in sample_ids:
        row = trades[trades["trade_id"] == tid].iloc[0]
        part = run(*truncate(trades, bars, row), table)
        a, b = full.loc[tid, FEATURE_COLS], part.loc[tid, FEATURE_COLS]
        for c in FEATURE_COLS:
            x, y = a[c], b[c]
            same = (x == y) or (isinstance(x, float) and isinstance(y, float) and np.isnan(x) and np.isnan(y))
            if not same:
                bad.append(f"{tid}:{c}")
    return bad


def sample(trades, n=20, seed=0):
    ob = trades[~(trades["is_block"] | trades["is_combo"] | trades["is_liq"])]
    late = ob[ob["t"] > ob["t"].quantile(0.5)]
    return list(np.random.default_rng(seed).choice(late["trade_id"], n, replace=False))


def test_no_lookahead_synthetic(table):
    trades, bars = inputs()
    full = run(trades, bars, table)
    pop = full[(full["excl_reason"] == "") & (full["drop_reason"] == "")]
    assert pop["d_atm_iv_1h"].notna().mean() > 0.2 and pop["size_ratio"].notna().mean() > 0.2
    ids = sample(trades) + list(trades.loc[trades["t"].duplicated(keep=False), "trade_id"][:6])
    assert lookahead_mismatches(trades, bars, table, ids) == []


def test_own_trade_never_enters_its_features(table):
    # Truncation keeps the trade itself, so own-trade leakage needs its own check: changing the
    # trade's side and size must not change its flow features.
    trades, bars = inputs()
    full = run(trades, bars, table)
    for tid in sample(trades, 8, seed=1):
        tr = trades.copy()
        m = tr["trade_id"] == tid
        tr.loc[m, "direction"] = np.where(tr.loc[m, "direction"] == "buy", "sell", "buy")
        tr.loc[m, "amount"] *= 50
        alt = run(tr, bars, table)
        cols = ["size_ratio", "flow_imb_1m", "flow_imb_5m", "secs_since_last", "d_atm_iv_1h"]
        a, b = full.loc[tid, cols].to_numpy(float), alt.loc[tid, cols].to_numpy(float)
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
        np.testing.assert_array_equal(a[1:], b[1:])        # NaN compares equal here
        if np.isfinite(a[0]):
            assert b[0] == pytest.approx(a[0] * 50)        # only its own amount, in the numerator


def test_planted_future_return_is_caught(table, monkeypatch):
    # Planted bug: a perp return that peeks 1 minute past the trade. The truncation check must fail.
    trades, bars = inputs()
    orig = td.prepare

    def leaky(trades_, perp, futs):
        df = orig(trades_, perp, futs)
        p_future, _ = td.asof(*perp, df["t"].to_numpy(np.int64) + 60_000)
        df["perp_ret_1m"] = np.log(p_future / df["perp0"])
        return df
    monkeypatch.setattr(td, "prepare", leaky)
    assert len(lookahead_mismatches(trades, bars, table, sample(trades, 8))) > 0


def test_planted_own_trade_flow_is_caught(table, monkeypatch):
    # Planted bug: flow window that includes the trade's own millisecond (right edge t inclusive).
    trades, bars = inputs()
    orig = td.add_flow_features

    def leaky(base, pool):
        b = orig(base, pool)
        t = b["t"].to_numpy(np.int64)
        amt, sgn = b["amount"].to_numpy(float), b["side"].to_numpy(float)
        cs_a = np.concatenate([[0.0], np.cumsum(amt)])
        cs_s = np.concatenate([[0.0], np.cumsum(sgn * amt)])
        hi = np.searchsorted(t, t, side="right")
        lo = np.searchsorted(t, t - 60_000, side="left")
        b["flow_imb_1m"] = (cs_s[hi] - cs_s[lo]) / (cs_a[hi] - cs_a[lo])
        return b
    monkeypatch.setattr(td, "add_flow_features", leaky)
    tid = sample(trades, 1, seed=2)[0]
    full = run(trades, bars, table)
    tr = trades.copy()
    m = tr["trade_id"] == tid
    tr.loc[m, "direction"] = np.where(tr.loc[m, "direction"] == "buy", "sell", "buy")
    assert run(tr, bars, table).loc[tid, "flow_imb_1m"] != full.loc[tid, "flow_imb_1m"]


def test_no_lookahead_real_window(table):
    """Same truncation check on 3 real hours of ETH from the database (skipped if unreachable)."""
    try:
        from src.db.connection import connect
        conn = connect()
    except Exception:
        pytest.skip("database unreachable")
    import datetime as dt
    t0 = int(dt.datetime(2026, 6, 15, 12, tzinfo=dt.timezone.utc).timestamp() * 1000)
    with conn:
        cur = conn.execute(td.TRADES_SQL, {"ccy": "ETH", "t0": t0 - 2 * H, "t1": t0 + H})
        trades = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
        from src.features import vol_dataset as vd
        bcur = conn.execute(vd.BARS_SQL, {"ccy": "ETH", "t0": t0 - 4 * H, "t1": t0 + 2 * H})
        bars = pd.DataFrame(bcur.fetchall(), columns=[d.name for d in bcur.description])
    trades = trades.sort_values("t", kind="stable").reset_index(drop=True)
    assert len(trades) > 100
    rng = np.random.default_rng(0)
    late = trades[(trades["t"] >= t0) & ~(trades["is_block"] | trades["is_combo"] | trades["is_liq"])]
    ids = list(rng.choice(late["trade_id"], min(12, len(late)), replace=False))
    full = run(trades, bars, table)
    assert full.loc[ids, "flow_imb_5m"].notna().all()
    assert lookahead_mismatches(trades, bars, table, ids) == []
