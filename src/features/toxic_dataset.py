"""Phase 3 toxic-flow dataset: one row per option trade, markout labels at 10 s, 60 s, 5 min, and
features known strictly before the trade. No model.

Usage, from the repo root (writes data/phase3/toxic_dataset.parquet and results/phase3_*.csv):
    .venv\\Scripts\\python.exe -m src.features.toxic_dataset

Math and fixed parameters: docs/phase3_dataset.md. Summary (t = trade time, t- = t - 1 ms):
- F0 = Phase 2 forward (src/features/forward.py) evaluated at t-. Basis staleness = t - t0, t0 the
  time of the oldest dated-future trade the forward uses.
- F_N = F0 * perp(t + N) / perp(t-)  (basis held constant over the horizon; data_notes.md).
- sigma = the trade's own IV, solved from its coin price at (F0, K, T0).
- V(t) = B76(F0, K, T0, sigma) / F0 (= trade price); V_N = B76(F_N, K, T0 - N, sigma) / F_N.
- markout_N = s * (V_N - V(t)), coin per contract; s = +1 taker buy, -1 taker sell.
- half_spread_coin = h_vp / 100 * vega / F0, h_vp from results/phase3_halfspread_table.csv.
- toxic_N = markout_N > half_spread_coin.
Features use only data with timestamp < t (option trades strictly before t, bars whose last
trade is at or before t-). Labels use data up to t + N by design.
Units: coin prices, USD per coin for F and perp, ms UTC times, T in years ACT/365, vols decimal.
"""
from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
import pandas as pd

from src.features import vol_dataset as vd
from src.features.forward import MS_PER_YEAR, asof, forward
from src.models.evaluation import EXPIRY_EDGES_DAYS, MONEYNESS_EDGES
from src.pricing import black76
from src.pricing.implied_vol import implied_vol_coin

# ---- Fixed parameters (2026-12-10, before any label was computed) ----
HORIZONS = {"10s": 10_000, "60s": 60_000, "5m": 300_000}
MIN_T_DAYS = 1.0
MAX_BASIS_STALENESS_MS = 600_000     # drop rows whose basis is more than 10 min old
SIZE_WINDOW_MS = 7 * 86_400_000      # trailing median size window
SIZE_MIN_N = 20                      # trades needed in the window, else NaN
FLOW_WINDOWS = {"1m": 60_000, "5m": 300_000}
RET_WINDOWS = {"1m": 60_000, "5m": 300_000}
ATM_CHANGE_MS = 3_600_000
START_MS = 1764288000000             # 2025-11-28 00:00 UTC
END_MS = 1796792756069 + 1           # last Phase 2 trade (2026-12-09 05:05:56 UTC), exclusive
BARS_BEFORE_MS = 2 * 3_600_000       # forward needs futures trades up to 1 h old, returns 5 min
BARS_AFTER_MS = 600_000              # labels need perp up to t + 5 min

TRADES_SQL = """
SELECT t.trade_id, t.exchange_ts_ms AS t, t.price, t.amount, t.direction, t.index_price,
       i.instrument_name, i.option_type, i.strike, i.expiration_ts_ms AS expiry_ms,
       t.block_trade_id IS NOT NULL AS is_block, t.combo_id IS NOT NULL AS is_combo,
       t.liquidation IS NOT NULL AS is_liq
FROM trades t JOIN instruments i USING (instrument_id)
WHERE i.kind = 'option' AND i.base_currency = %(ccy)s
  AND t.exchange_ts_ms >= %(t0)s AND t.exchange_ts_ms < %(t1)s
"""
FEATURES = ["size_ratio", "side", "secs_since_last", "perp_ret_1m", "perp_ret_5m", "flow_imb_1m",
            "flow_imb_5m", "d_atm_iv_1h", "k", "T", "is_eth"]


def buckets(k: np.ndarray, T: np.ndarray) -> tuple[pd.Series, pd.Series]:
    """(k/sqrt(T) bucket, T-in-days bucket) labels as strings, edges as in Phase 2."""
    m = pd.cut(pd.Series(k / np.sqrt(T)), MONEYNESS_EDGES).astype(str)
    tb = pd.cut(pd.Series(T * 365), EXPIRY_EDGES_DAYS, right=False).astype(str)
    return m, tb


def is_otm(K: np.ndarray, F: np.ndarray, is_call: np.ndarray) -> np.ndarray:
    """Out of the money at forward F: call K >= F, put K < F (ATM, K = F, counts as an OTM call)."""
    K, F, is_call = np.asarray(K, float), np.asarray(F, float), np.asarray(is_call, bool)
    return np.where(is_call, K >= F, K < F)


def exclusion_reason(tr: pd.DataFrame) -> np.ndarray:
    """First failed on-book filter per trade: block, combo, liquidation, post_expiry; '' = on-book."""
    r = np.full(len(tr), "", dtype=object)
    for col, name in (("is_block", "block"), ("is_combo", "combo"), ("is_liq", "liquidation")):
        r[(r == "") & tr[col].to_numpy(bool)] = name
    r[(r == "") & (tr["t"] > tr["expiry_ms"]).to_numpy()] = "post_expiry"
    return r


def prepare(trades: pd.DataFrame, perp, futs) -> pd.DataFrame:
    """Per-trade quantities at t-: forward, k, T, IV, vega, perp returns, population filters.

    Input: on-book trades (exclusion_reason == ''). Adds F0, forward_method, basis_staleness_ms,
    perp0, perp_age_ms, T, K, is_call, k, otm, iv, vega_coin, perp_ret_1m/5m, side and
    drop_reason ('' = population row) in the order short_T, no_forward, basis_stale, iv_unsolved.
    """
    df = trades.copy()
    t = df["t"].to_numpy(np.int64)
    tm = t - 1                                                   # t-: strictly before the trade
    df["T"] = (df["expiry_ms"] - df["t"]) / MS_PER_YEAR
    df["K"] = df["strike"].astype(float)
    df["is_call"] = (df["option_type"] == "call").to_numpy()
    df["side"] = np.where(df["direction"] == "buy", 1, -1)
    fw = forward(tm, df["expiry_ms"].to_numpy(), df["index_price"].to_numpy(float), perp, futs)
    df["F0"], df["forward_method"] = fw["F"].to_numpy(), fw["method"].to_numpy()
    # t - t0 (the forward reports t- - t0); anchor-only rows use no future: treated as stale.
    df["basis_staleness_ms"] = np.where(fw["method"].isin(["anchor", "none"]), np.inf,
                                        fw["basis_age_ms"].to_numpy() + 1)
    df["perp0"], df["perp_age_ms"] = fw["perp"].to_numpy(), fw["perp_age_ms"].to_numpy() + 1
    df["k"] = np.log(df["K"] / df["F0"])
    df["otm"] = is_otm(df["K"], df["F0"], df["is_call"])
    for name, w in RET_WINDOWS.items():
        p_then, _ = asof(*perp, t - w)
        df[f"perp_ret_{name}"] = np.log(df["perp0"] / p_then)

    reason = np.full(len(df), "", dtype=object)
    reason[(df["T"] < MIN_T_DAYS / 365).to_numpy()] = "short_T"
    reason[(reason == "") & ~np.isfinite(df["F0"].to_numpy())] = "no_forward"
    reason[(reason == "") & (df["basis_staleness_ms"].to_numpy() > MAX_BASIS_STALENESS_MS)] = "basis_stale"
    cand = reason == ""
    iv = np.full(len(df), np.nan)
    if cand.any():
        c = df[cand]
        res = implied_vol_coin(c["price"].to_numpy(float), c["F0"].to_numpy(), c["K"].to_numpy(),
                               c["T"].to_numpy(), c["is_call"].to_numpy())
        iv[cand] = np.where(res.reason == "ok", res.sigma, np.nan)
    reason[cand & ~np.isfinite(iv)] = "iv_unsolved"
    df["iv"] = iv
    ok = reason == ""
    df["vega_coin"] = np.nan                                     # coin per contract per 1.00 vol
    if ok.any():
        o = df[ok]
        df.loc[ok, "vega_coin"] = black76.vega(o["F0"].to_numpy(), o["K"].to_numpy(), o["T"].to_numpy(),
                                               o["iv"].to_numpy()) / o["F0"].to_numpy()
    df["drop_reason"] = reason
    return df


def halt_mask(t: np.ndarray, n_ms: int, halts: pd.DataFrame) -> np.ndarray:
    """True where [t, t + n_ms] overlaps a halt window [start_ms, end_ms] (any currency)."""
    # Overlap iff some halt has start <= t + n and end >= t: among halts starting by t + n
    # (a prefix of the start-sorted list), the largest end must reach t.
    t = np.asarray(t, np.int64)
    if halts is None or not len(halts):
        return np.zeros(len(t), bool)
    o = np.argsort(halts["start_ms"].to_numpy(np.int64), kind="stable")
    s = halts["start_ms"].to_numpy(np.int64)[o]
    emax = np.maximum.accumulate(halts["end_ms"].to_numpy(np.int64)[o])
    i = np.searchsorted(s, t + n_ms, side="right") - 1
    return (i >= 0) & (emax[np.maximum(i, 0)] >= t)


def add_labels(df: pd.DataFrame, perp, halts: pd.DataFrame, data_end_ms: int,
               table: pd.DataFrame) -> pd.DataFrame:
    """Markouts, half-spread and toxic labels for population rows (drop_reason == '').

    Per horizon N: label_drop_N = 'halt' if [t, t+N] overlaps a halt, 'beyond_data' if
    t + N > data_end_ms (last perpetual bar loaded), else ''. Labels NaN where dropped.
    """
    df = df.copy()
    pop = (df["drop_reason"] == "").to_numpy()
    t = df["t"].to_numpy(np.int64)
    F0, K, iv = df["F0"].to_numpy(), df["K"].to_numpy(), df["iv"].to_numpy()
    T0, is_call, s = df["T"].to_numpy(), df["is_call"].to_numpy(), df["side"].to_numpy()
    v0 = np.full(len(df), np.nan)
    if pop.any():
        v0[pop] = black76.price(F0[pop], K[pop], T0[pop], iv[pop], is_call[pop]) / F0[pop]
    df["v0"] = v0
    m_b, t_b = buckets(df["k"].to_numpy(), np.where(pop, T0, np.nan))
    key = pd.DataFrame({"currency": df["currency"].to_numpy(), "m_bucket": m_b.to_numpy(),
                        "t_bucket": t_b.to_numpy()})
    hs = key.merge(table[["currency", "m_bucket", "t_bucket", "half_spread_vp", "source"]],
                   how="left", on=["currency", "m_bucket", "t_bucket"])
    df["half_spread_vp"] = np.where(pop, hs["half_spread_vp"].to_numpy(), np.nan)
    df["half_spread_source"] = np.where(pop, hs["source"].to_numpy(), None)
    df["half_spread_coin"] = df["half_spread_vp"] / 100 * df["vega_coin"]
    for name, n in HORIZONS.items():
        pN, pN_ts = asof(*perp, t + n)
        FN = F0 * pN / df["perp0"].to_numpy()
        TN = T0 - n / MS_PER_YEAR
        drop = np.full(len(df), "", dtype=object)
        drop[halt_mask(t, n, halts)] = "halt"
        drop[(drop == "") & (t + n > data_end_ms)] = "beyond_data"
        lab = pop & (drop == "") & np.isfinite(FN)
        vN = np.full(len(df), np.nan)
        if lab.any():
            vN[lab] = black76.price(FN[lab], K[lab], TN[lab], iv[lab], is_call[lab]) / FN[lab]
        mk = s * (vN - v0)
        df[f"F_{name}"] = np.where(lab, FN, np.nan)
        df[f"perp_age_end_{name}_ms"] = np.where(lab, t + n - pN_ts, np.nan)
        df[f"label_drop_{name}"] = np.where(pop, drop, None)
        df[f"markout_{name}"] = mk
        tox = np.where(lab, (mk > df["half_spread_coin"].to_numpy()).astype(float), np.nan)
        df[f"toxic_{name}"] = tox
    return df


def add_flow_features(base: pd.DataFrame, pool: pd.DataFrame | None) -> pd.DataFrame:
    """Features from the on-book trade stream of one currency, strictly before each trade.

    base: on-book trades with t, amount, side, instrument_name, k, T (any T; rows with NaN k
    are still flow but have no size bucket). pool: Phase 2 population (expiry_ms, t, k, T, iv)
    for the ATM fit. Adds size_ratio, secs_since_last, flow_imb_1m/5m, d_atm_iv_1h.
    """
    b = base.sort_values("t", kind="stable").copy()
    t = b["t"].to_numpy(np.int64)
    amt = b["amount"].to_numpy(float)
    sgn = b["side"].to_numpy(float)
    # Flow imbalance over [t - W, t): cumulative sums, left edge inclusive, t excluded.
    cs_a = np.concatenate([[0.0], np.cumsum(amt)])
    cs_s = np.concatenate([[0.0], np.cumsum(sgn * amt)])
    hi = np.searchsorted(t, t, side="left")
    for name, w in FLOW_WINDOWS.items():
        lo = np.searchsorted(t, t - w, side="left")
        vol = cs_a[hi] - cs_a[lo]
        b[f"flow_imb_{name}"] = np.where(vol > 0, (cs_s[hi] - cs_s[lo]) / np.where(vol > 0, vol, 1.0), 0.0)
    # Seconds since the last trade in the same instrument strictly before t.
    order = np.lexsort((t, b["instrument_name"].to_numpy()))
    inst_o, t_o = b["instrument_name"].to_numpy()[order], t[order]
    new_run = np.r_[True, (inst_o[1:] != inst_o[:-1]) | (t_o[1:] != t_o[:-1])]
    run_start = np.maximum.accumulate(np.where(new_run, np.arange(len(order)), 0))
    prev = run_start - 1
    valid = (prev >= 0) & (inst_o[np.maximum(prev, 0)] == inst_o)
    gap = np.where(valid, (t_o - t_o[np.maximum(prev, 0)]) / 1000.0, np.nan)
    secs = np.empty(len(b))
    secs[order] = gap
    b["secs_since_last"] = secs
    # Size relative to the trailing 7-day median in the same moneyness x expiry bucket, [t-7d, t).
    m_b, t_b = buckets(b["k"].to_numpy(), b["T"].to_numpy())
    b["_grp"] = (m_b + "|" + t_b).to_numpy()
    b["size_ratio"] = np.nan
    has_b = np.isfinite(b["k"].to_numpy()) & (b["T"].to_numpy() * 365 >= EXPIRY_EDGES_DAYS[0])
    idx_t = pd.to_datetime(b["t"], unit="ms")
    for g, sub in b[has_b].groupby("_grp", sort=False):
        s = pd.Series(sub["amount"].to_numpy(float), index=idx_t.loc[sub.index])
        med = s.rolling(pd.Timedelta(milliseconds=SIZE_WINDOW_MS), closed="left",
                        min_periods=SIZE_MIN_N).median().to_numpy()
        b.loc[sub.index, "size_ratio"] = sub["amount"].to_numpy(float) / med
    b = b.drop(columns="_grp")
    # Change in the expiry's trailing ATM IV over the last hour (Phase 2 ATM fit).
    b["d_atm_iv_1h"] = np.nan
    if pool is not None and len(pool):
        pool = pool.sort_values(["expiry_ms", "t"], kind="stable")
        pools = {e: g for e, g in pool.groupby("expiry_ms")}
        for e, sub in b.groupby("expiry_ms"):
            g = pools.get(e)
            if g is None:
                continue
            band = (g["k"].abs() / np.sqrt(g["T"]) <= vd.ATM_BAND).to_numpy()
            tp, xp, yp = g["t"].to_numpy(np.int64)[band], g["k"].to_numpy()[band], g["iv"].to_numpy()[band]
            tq = sub["t"].to_numpy(np.int64)
            now, _ = vd.trailing_fit(tq, tp, xp, yp, 0.0, vd.ATM_WINDOW_MS, vd.ATM_MIN_EACH_SIDE)
            then, _ = vd.trailing_fit(tq - ATM_CHANGE_MS, tp, xp, yp, 0.0, vd.ATM_WINDOW_MS,
                                      vd.ATM_MIN_EACH_SIDE)
            b.loc[sub.index, "d_atm_iv_1h"] = now - then
    return b


def load_table(path=None) -> pd.DataFrame:
    from src.db.connection import REPO_ROOT
    return pd.read_csv(path or REPO_ROOT / "results" / "phase3_halfspread_table.csv")


def load_halts(path=None) -> pd.DataFrame:
    """Halt windows (silent share >= 0.8) from no_trade_windows, both currencies, as ms."""
    from src.db.connection import REPO_ROOT
    w = pd.read_csv(path or REPO_ROOT / "data" / "phase3" / "no_trade_windows.csv")
    w = w[w["halt"]]
    # Explicit unit: pandas may parse to us or ns resolution, so never divide a raw int64.
    start = pd.to_datetime(w["start_utc"], utc=True).dt.as_unit("ms").astype("int64")
    return pd.DataFrame({"start_ms": start.to_numpy(np.int64),
                         "end_ms": (start + (w["minutes"] * 60_000).round().astype("int64")).to_numpy(np.int64)})


def build_in_memory(trades: pd.DataFrame, bars: pd.DataFrame, currency: str, table: pd.DataFrame,
                    halts: pd.DataFrame | None = None, pool: pd.DataFrame | None = None) -> pd.DataFrame:
    """Whole pipeline on in-memory inputs of one currency (used by tests and by build per chunk).

    pool None: the Phase 2 population built from the same inputs (vol_dataset.build_chunk).
    Returns every trade with exclusion/drop reasons, features and labels.
    """
    perp, futs = vd.split_bars(bars)
    tr = trades.copy()
    tr["currency"] = currency
    tr["excl_reason"] = exclusion_reason(tr)
    ob_raw = tr[tr["excl_reason"] == ""]
    onbook = prepare(ob_raw, perp, futs)
    if pool is None:                       # Phase 2 population from the same on-book trades
        p2 = vd.build_chunk(ob_raw.drop(columns=["is_block", "is_combo", "is_liq", "currency",
                                                 "excl_reason"]).assign(iv_pct=np.nan), bars)
        pool = p2[p2["drop_reason"] == ""][["expiry_ms", "t", "k", "T", "iv"]]
    feats = add_flow_features(onbook, pool)
    data_end = int(perp[0].max()) if len(perp[0]) else 0
    out = add_labels(feats, perp, halts, data_end, table)
    out["is_eth"] = float(currency == "ETH")
    excl = tr[tr["excl_reason"] != ""][["trade_id", "t", "excl_reason", "currency"]]
    return pd.concat([out.assign(excl_reason=""), excl], ignore_index=True)


def _query(sql: str, params: dict) -> pd.DataFrame:
    """One query on a fresh connection (a connection left idle during long processing was
    closed by the server once)."""
    from src.db.connection import connect
    with connect() as conn:
        cur = conn.execute(sql, params)
        return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])


def build(table: pd.DataFrame, halts: pd.DataFrame, chunk_days: int = 7) -> pd.DataFrame:
    """All trades in [START_MS, END_MS), both currencies. Per-trade quantities and labels per
    chunk (bars [c0 - 2 h, c1 + 10 min)); flow features once per currency over all on-book trades.
    Each currency's result is saved to data/phase3/build_<ccy>.parquet and reused on a rerun
    (resumable; delete the files to rebuild)."""
    from src.db.connection import REPO_ROOT
    pool_all = pd.read_parquet(REPO_ROOT / "data" / "phase2" / "vol_dataset.parquet",
                               columns=["currency", "expiry_ms", "t", "k", "T", "iv"])
    day = 86_400_000
    out = []
    for ccy in ("BTC", "ETH"):
        part_path = REPO_ROOT / "data" / "phase3" / f"build_{ccy}.parquet"
        if part_path.exists():
            out.append(pd.read_parquet(part_path))
            print(f"{ccy}: reused {part_path}", flush=True)
            continue
        trades = _query(TRADES_SQL, {"ccy": ccy, "t0": START_MS, "t1": END_MS})
        trades["currency"] = ccy
        trades["excl_reason"] = exclusion_reason(trades)
        onbook = trades[trades["excl_reason"] == ""]
        parts = []
        c0 = START_MS
        while c0 < END_MS:
            c1 = min(c0 + chunk_days * day, END_MS)
            sel = onbook[(onbook["t"] >= c0) & (onbook["t"] < c1)]
            if len(sel):
                bars = _query(vd.BARS_SQL, {"ccy": ccy, "t0": c0 - BARS_BEFORE_MS,
                                            "t1": c1 + BARS_AFTER_MS})
                perp, futs = vd.split_bars(bars)
                parts.append((prepare(sel, perp, futs).assign(_chunk=len(parts)), perp))
            print(f"{ccy} {dt.datetime.fromtimestamp(c0 / 1000, dt.timezone.utc):%Y-%m-%d}: "
                  f"{len(sel)} on-book trades", flush=True)
            c0 = c1
        prep = pd.concat([p for p, _ in parts], ignore_index=True)
        feats = add_flow_features(prep, pool_all[pool_all["currency"] == ccy])
        labelled = []
        for ci, g in feats.groupby("_chunk", sort=True):
            perp = parts[ci][1]
            labelled.append(add_labels(g, perp, halts, int(perp[0].max()), table))
        del parts, prep
        res = pd.concat(labelled, ignore_index=True).drop(columns="_chunk")
        res["is_eth"] = float(ccy == "ETH")
        excl = trades[trades["excl_reason"] != ""][["trade_id", "t", "excl_reason", "currency"]]
        keep = [c for c in OUT_COLS + ["drop_reason", "side"] if c in res.columns]
        part = pd.concat([res[list(dict.fromkeys(keep))].assign(excl_reason=""), excl],
                         ignore_index=True)
        part.to_parquet(part_path, index=False)
        out.append(part)
        del trades, onbook, feats, res
        print(f"{ccy}: {len(part)} trades, {int((part['excl_reason'] == '').sum())} on-book", flush=True)
    return pd.concat(out, ignore_index=True)


OUT_COLS = (["trade_id", "currency", "instrument_name", "t", "expiry_ms", "K", "is_call", "otm",
             "price", "amount", "F0", "forward_method", "basis_staleness_ms", "perp_age_ms", "iv",
             "v0", "vega_coin", "half_spread_vp", "half_spread_source", "half_spread_coin"]
            + [f"{p}_{n}" for n in HORIZONS for p in ("F", "markout", "toxic", "label_drop")]
            + [f"perp_age_end_{n}_ms" for n in HORIZONS] + FEATURES)


def waterfall(full: pd.DataFrame) -> pd.DataFrame:
    """Rows removed by each filter, in order, per currency; then per-horizon label drops."""
    rows = []
    for ccy, g in full.groupby("currency"):
        r = {"currency": ccy, "all_option_trades": len(g)}
        for name in ("block", "combo", "liquidation", "post_expiry"):
            r[name] = int((g["excl_reason"] == name).sum())
        ob = g[g["excl_reason"] == ""]
        for name in ("short_T", "no_forward", "basis_stale", "iv_unsolved"):
            r[name] = int((ob["drop_reason"] == name).sum())
        pop = ob[ob["drop_reason"] == ""]
        r["population"] = len(pop)
        for n in HORIZONS:
            r[f"halt_{n}"] = int((pop[f"label_drop_{n}"] == "halt").sum())
            r[f"beyond_data_{n}"] = int((pop[f"label_drop_{n}"] == "beyond_data").sum())
            r[f"labelled_{n}"] = int(pop[f"toxic_{n}"].notna().sum())
        rows.append(r)
    w = pd.DataFrame(rows).set_index("currency").T
    w["ALL"] = w.sum(axis=1)
    w["share_of_all_ALL"] = w["ALL"] / w.loc["all_option_trades", "ALL"]
    return w


def main() -> None:
    from src.db.connection import REPO_ROOT
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.parse_args()
    res = REPO_ROOT / "results"
    out_dir = REPO_ROOT / "data" / "phase3"
    out_dir.mkdir(parents=True, exist_ok=True)
    full = build(load_table(), load_halts())
    wf = waterfall(full)
    pop = full[(full["excl_reason"] == "") & (full["drop_reason"] == "")].copy()
    pop = pop[OUT_COLS].sort_values("t", kind="stable").reset_index(drop=True)
    # Population rows were concatenated with excluded rows (NaN), which made these object dtype.
    pop = pop.astype({"is_call": bool, "otm": bool})
    pop.to_parquet(out_dir / "toxic_dataset.parquet", index=False)
    wf.to_csv(res / "phase3_dataset_waterfall.csv", float_format="%.6g")
    # Staleness sensitivity: share of on-book T >= 1 day trades with a forward kept at each cutoff.
    ob = full[(full["excl_reason"] == "") & full["drop_reason"].isin(["", "basis_stale", "iv_unsolved"])]
    sens = pd.DataFrame([{"cutoff_s": c, **{ccy: float((g["basis_staleness_ms"] <= c * 1000).mean())
                                            for ccy, g in ob.groupby("currency")}}
                         for c in (60, 300, 600, 1800, 3600)])
    sens.to_csv(res / "phase3_staleness_sensitivity.csv", index=False, float_format="%.4f")
    rate, dist = [], []
    for n in HORIZONS:
        for ccy, g in [("ALL", pop)] + list(pop.groupby("currency")):
            lab = g[g[f"toxic_{n}"].notna()]
            mk = lab[f"markout_{n}"]
            rate.append({"horizon": n, "currency": ccy, "labelled": len(lab),
                         "otm_share": lab["otm"].mean(),
                         "toxic_rate": lab[f"toxic_{n}"].mean(),
                         "toxic_rate_otm": lab.loc[lab["otm"], f"toxic_{n}"].mean(),
                         "toxic_rate_itm": lab.loc[~lab["otm"], f"toxic_{n}"].mean(),
                         "markout_gt_0": (mk > 0).mean()})
            q = mk.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
            dist.append({"horizon": n, "currency": ccy, "n": len(mk), "mean": mk.mean(), "std": mk.std(),
                         **{f"p{int(k * 100)}": v for k, v in q.items()},
                         # Windows with no perpetual trade: F_N = F0, markout = theta only.
                         "no_perp_move_share": (lab[f"F_{n}"] == lab["F0"]).mean(),
                         "pos_share_moved": (mk[lab[f"F_{n}"] != lab["F0"]] > 0).mean(),
                         "pos_share_moved_buy": (mk[(lab[f"F_{n}"] != lab["F0"]) & (lab["side"] > 0)] > 0).mean(),
                         "pos_share_moved_sell": (mk[(lab[f"F_{n}"] != lab["F0"]) & (lab["side"] < 0)] > 0).mean(),
                         "mean_half_spread_coin": lab["half_spread_coin"].mean()})
    rate, dist = pd.DataFrame(rate), pd.DataFrame(dist)
    rate.to_csv(res / "phase3_toxic_rate.csv", index=False, float_format="%.5g")
    dist.to_csv(res / "phase3_markout_distribution.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 250)
    print(f"\nsaved {out_dir / 'toxic_dataset.parquet'}: {len(pop)} rows")
    print("\nWaterfall:\n" + wf.to_string())
    print("\nStaleness sensitivity (share kept):\n" + sens.to_string(index=False))
    print("\nToxic base rate:\n" + rate.round(4).to_string(index=False))
    print("\nMarkout distribution (coin per contract):\n" + dist.to_string(index=False))
    print("\nFeature missing shares:\n" + pop[FEATURES].isna().mean().round(4).to_string())


if __name__ == "__main__":
    main()
