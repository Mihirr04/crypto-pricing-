"""Phase 3 v1 modelling tables: OTM only, perp-trade filter on labels, order-level rows, splits.

Usage, from the repo root (reads data/phase3/toxic_dataset.parquet and build_<ccy>.parquet;
writes data/phase3/toxic_orders_otm.parquet, toxic_orders_itm.parquet, results/phase3_v1_*.csv):
    .venv\\Scripts\\python.exe -m src.features.toxic_orders

Decisions (2026-12-10, reasons in docs/phase3_dataset.md, "v1 modelling dataset"):
1. OTM only (call K >= F0, put K < F0, F0 at t-). ITM rows go to a separate table, unused for now.
   The vega x IV-spread threshold is unchanged.
2. Perp-trade filter, per horizon N: keep a label only if the perpetual traded in [t, t + N].
   tau_N = last perp trade at or before t + N (the price F_N uses); stored as
   perp_age_end_N_ms = t + N - tau_N, so the perp traded iff perp_age_end_N_ms <= N.
   Otherwise F_N = F0 and the markout is theta only (sells always gain, buys always lose).
3. Primary horizon 60 s; 10 s and 5 min are robustness checks.
4. Order-level rows: trades with the same (currency, instrument, t, taker side) are one order
   (Deribit's public trades carry no order id). amount A = sum a_i; per-contract markout
   = sum a_i m_i / A and half-spread = sum a_i h_i / A (fill-weighted); toxic = markout > half-spread.
   Features are identical across fills (all use data strictly before t; verified on the data)
   except size: size_ratio = A / median order amount over [t - 7 d, t), same currency x moneyness
   x expiry bucket, at least 20 orders (pool: every on-book order with T >= 1 day, as before).
5. Walk-forward monthly splits, expanding: test = calendar month m (UTC), train = orders with
   t < start(m) - SPLIT_GAP_MS. The gap equals the longest horizon (5 min), so every training
   label window ends before the first test trade. Groups are assigned by their earliest t.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd

from src.features.toxic_dataset import (EXPIRY_EDGES_DAYS, FEATURES, HORIZONS, SIZE_MIN_N, SIZE_WINDOW_MS,
                                        buckets, is_otm)

PRIMARY_HORIZON = "60s"
ROBUSTNESS_HORIZONS = ("10s", "5m")
SPLIT_GAP_MS = max(HORIZONS.values())         # 5 min: longest label window
GROUP_KEY = ["currency", "instrument_name", "t", "side"]
# Sweep: one aggressive action across strikes (and expiries): same currency, ms and taker side.
SWEEP_KEY = ["currency", "t", "side"]
ORDER_FEATURES = list(FEATURES)               # same names; size_ratio recomputed per order


def split_otm(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(OTM rows, ITM rows), classified at F0 (forward at t-) by is_otm. Every row lands in one."""
    m = is_otm(df["K"].to_numpy(), df["F0"].to_numpy(), df["is_call"].to_numpy())
    return df[m].copy(), df[~m].copy()


def perp_traded(df: pd.DataFrame, name: str) -> np.ndarray:
    """True where the perpetual traded in [t, t + N] (tau_N >= t). NaN ages (no label) -> False."""
    age = df[f"perp_age_end_{name}_ms"].to_numpy(float)
    return np.isfinite(age) & (age <= HORIZONS[name])


def apply_perp_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Per horizon: labelled rows whose window has no perp trade get label_drop_N = 'no_perp_trade'
    and NaN markout/toxic. Rows already without a label keep their reason."""
    df = df.copy()
    for name in HORIZONS:
        had = df[f"toxic_{name}"].notna().to_numpy()
        lose = had & ~perp_traded(df, name)
        df[f"label_drop_{name}"] = np.where(lose, "no_perp_trade", df[f"label_drop_{name}"].to_numpy(object))
        df.loc[lose, [f"markout_{name}", f"toxic_{name}"]] = np.nan
    return df


def group_ids(df: pd.DataFrame, level: str = "order") -> np.ndarray:
    """Integer group id per row: level 'order' groups by GROUP_KEY (one instrument), 'sweep' by
    SWEEP_KEY (all instruments of the currency hit in the same ms by the same taker side)."""
    key = {"order": GROUP_KEY, "sweep": SWEEP_KEY}[level]
    return df.groupby(key, sort=False).ngroup().to_numpy()


def trailing_median_ratio(t: np.ndarray, amount: np.ndarray, grp: np.ndarray) -> np.ndarray:
    """amount / median of amounts in the same grp with time in [t - 7 d, t), at least SIZE_MIN_N
    of them, else NaN. Rows at the same t do not see each other (closed='left')."""
    order = np.argsort(t, kind="stable")
    t_s, a_s, g_s = t[order], amount[order], grp[order]
    res = np.full(len(t), np.nan)
    for g in pd.unique(g_s):
        m = g_s == g
        s = pd.Series(a_s[m], index=pd.to_datetime(t_s[m], unit="ms"))
        med = s.rolling(pd.Timedelta(milliseconds=SIZE_WINDOW_MS), closed="left",
                        min_periods=SIZE_MIN_N).median().to_numpy()
        res[m] = a_s[m] / med
    out = np.empty(len(t))
    out[order] = res
    return out


def size_pool_orders(onbook: pd.DataFrame) -> pd.DataFrame:
    """Order-level size ratio for every on-book order with a bucket (finite k, T >= 1 day).

    onbook: trade rows with GROUP_KEY, amount, k, T. Returns GROUP_KEY + order_amount + size_ratio.
    """
    ob = onbook[np.isfinite(onbook["k"].to_numpy(float))
                & (onbook["T"].to_numpy(float) * 365 >= EXPIRY_EDGES_DAYS[0])]
    o = ob.groupby(GROUP_KEY, sort=False).agg(order_amount=("amount", "sum"), k=("k", "first"),
                                              T=("T", "first")).reset_index()
    m_b, t_b = buckets(o["k"].to_numpy(), o["T"].to_numpy())
    grp = (o["currency"] + "|" + m_b.to_numpy() + "|" + t_b.to_numpy()).to_numpy()
    o["size_ratio"] = trailing_median_ratio(o["t"].to_numpy(np.int64), o["order_amount"].to_numpy(float), grp)
    return o[GROUP_KEY + ["order_amount", "size_ratio"]]


def to_orders(df: pd.DataFrame, size: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per order (GROUP_KEY). Fill-weighted markout and half-spread, label recomputed.

    size: output of size_pool_orders; None recomputes it from df alone (tests)."""
    d = df.copy()
    a = d["amount"].to_numpy(float)
    d["_w_price"] = d["price"] * a
    d["_w_hs"] = d["half_spread_coin"] * a
    d["_w_iv"] = d["iv"] * a
    d["_w_vega"] = d["vega_coin"] * a
    for name in HORIZONS:
        d[f"_w_mk_{name}"] = d[f"markout_{name}"] * a
    first_cols = ["trade_id", "expiry_ms", "K", "is_call", "otm", "F0", "forward_method",
                  "basis_staleness_ms", "perp_age_ms", "vega_coin", "half_spread_vp",
                  "half_spread_source", "is_eth"] + [c for c in ORDER_FEATURES if c not in ("size_ratio", "side")]
    first_cols += [f"label_drop_{n}" for n in HORIZONS] + [f"F_{n}" for n in HORIZONS]
    first_cols += [f"perp_age_end_{n}_ms" for n in HORIZONS]
    agg = {c: (c, "first") for c in first_cols if c in d.columns}
    agg.update(amount=("amount", "sum"), n_fills=("amount", "size"), _w_price=("_w_price", "sum"),
               _w_hs=("_w_hs", "sum"), _w_iv=("_w_iv", "sum"), _w_vega=("_w_vega", "sum"))
    for name in HORIZONS:
        agg[f"_w_mk_{name}"] = (f"_w_mk_{name}", "sum")
        agg[f"_n_lab_{name}"] = (f"markout_{name}", "count")
    o = d.groupby(GROUP_KEY, sort=False).agg(**agg).reset_index().rename(columns={"trade_id": "first_trade_id"})
    A = o["amount"].to_numpy(float)
    o["price"] = o.pop("_w_price") / A                       # VWAP, coin per contract
    o["half_spread_coin"] = o.pop("_w_hs") / A
    o["iv"] = o.pop("_w_iv") / A
    # Fill-weighted vega: a per-fold half-spread h_vp gives h_vp / 100 * vega_coin_w, which equals
    # the fill-weighted trade-level half-spread because h_vp is the same for every fill.
    o["vega_coin_w"] = o.pop("_w_vega") / A
    for name in HORIZONS:
        lab = o.pop(f"_n_lab_{name}").to_numpy() > 0           # label availability depends on t only
        mk = np.where(lab, o.pop(f"_w_mk_{name}").to_numpy() / A, np.nan)
        o[f"markout_{name}"] = mk
        o[f"toxic_{name}"] = np.where(lab, (mk > o["half_spread_coin"].to_numpy()).astype(float), np.nan)
    if size is None:
        size = size_pool_orders(df)
    o = o.merge(size[GROUP_KEY + ["size_ratio"]], how="left", on=GROUP_KEY)
    return o.sort_values("t", kind="stable").reset_index(drop=True)


def walk_forward_splits(t_ms: np.ndarray, groups: np.ndarray | None = None,
                        gap_ms: int = SPLIT_GAP_MS) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """(month 'YYYY-MM', train mask, test mask) for every month after the first, expanding train.

    Each group is placed by its earliest t, so all its rows fall on the same side of every split:
    test = group time in month m, train = group time < start(m) - gap_ms. Rows in the gap
    [start(m) - gap_ms, start(m)) are in neither set for month m.
    """
    t = np.asarray(t_ms, np.int64)
    if groups is not None:
        gt = pd.Series(t).groupby(np.asarray(groups)).transform("min").to_numpy(np.int64)
    else:
        gt = t
    month = pd.to_datetime(gt, unit="ms", utc=True).strftime("%Y-%m").to_numpy()
    for m in sorted(set(month))[1:]:
        start = int(pd.Timestamp(m + "-01", tz="UTC").timestamp() * 1000)
        yield m, gt < start - gap_ms, month == m


def base_rates(df: pd.DataFrame, stage: str) -> list[dict]:
    """Labelled rows and toxic share per horizon and currency (plus ALL)."""
    rows = []
    for name in HORIZONS:
        for ccy, g in [("ALL", df)] + list(df.groupby("currency")):
            lab = g[f"toxic_{name}"].notna()
            rows.append({"stage": stage, "horizon": name, "currency": ccy, "rows": len(g),
                         "labelled": int(lab.sum()), "toxic_rate": g.loc[lab, f"toxic_{name}"].mean(),
                         "mean_markout": g.loc[lab, f"markout_{name}"].mean()})
    return rows


def main() -> None:
    from src.db.connection import REPO_ROOT
    d3 = REPO_ROOT / "data" / "phase3"
    res = REPO_ROOT / "results"
    pop = pd.read_parquet(d3 / "toxic_dataset.parquet")
    rates = base_rates(pop, "0_population_all")

    otm, itm = split_otm(pop)
    rates += base_rates(otm, "1_otm")
    rates += base_rates(itm, "1_itm_unused")

    otm_f = apply_perp_filter(otm)
    itm_f = apply_perp_filter(itm)
    rates += base_rates(otm_f, "2_otm_perp_traded")
    perp_loss = []
    for name in HORIZONS:
        for ccy, g in [("ALL", otm)] + list(otm.groupby("currency")):
            had = g[f"toxic_{name}"].notna()
            lost = (had & ~perp_traded(g, name)).sum()
            perp_loss.append({"horizon": name, "currency": ccy, "labelled_before": int(had.sum()),
                              "lost_no_perp_trade": int(lost), "lost_share": lost / had.sum(),
                              "toxic_rate_of_lost": g.loc[had & ~perp_traded(g, name), f"toxic_{name}"].mean()})

    cols = GROUP_KEY + ["amount", "k", "T"]
    onbook = pd.concat([pd.read_parquet(d3 / f"build_{c}.parquet", columns=cols + ["excl_reason"])
                        for c in ("BTC", "ETH")], ignore_index=True)
    onbook = onbook[onbook["excl_reason"] == ""].drop(columns="excl_reason")
    size = size_pool_orders(onbook)
    del onbook
    o_otm, o_itm = to_orders(otm_f, size), to_orders(itm_f, size)
    rates += base_rates(o_otm, "3_otm_orders")
    o_otm.to_parquet(d3 / "toxic_orders_otm.parquet", index=False)
    o_itm.to_parquet(d3 / "toxic_orders_itm.parquet", index=False)

    ess = []
    for ccy, g in [("ALL", o_otm)] + list(o_otm.groupby("currency")):
        r = {"currency": ccy, "otm_trades": int((otm["currency"] == ccy).sum() if ccy != "ALL" else len(otm)),
             "otm_orders": len(g), "multi_fill_orders": int((g["n_fills"] > 1).sum()),
             "max_fills": int(g["n_fills"].max())}
        for name in HORIZONS:
            lab = g[f"toxic_{name}"].notna()
            r[f"orders_labelled_{name}"] = int(lab.sum())
            # Distinct non-overlapping N-windows that contain a labelled order: orders in one such
            # window share most of their perpetual path, so this bounds the independent outcomes.
            r[f"distinct_windows_{name}"] = int(pd.Series(g.loc[lab, "t"] // HORIZONS[name]).nunique())
        ess.append(r)
    ess = pd.DataFrame(ess)
    sw = group_ids(o_otm, "sweep")
    per_sweep = np.bincount(sw)
    sweep_report = pd.DataFrame([{
        "otm_orders": len(o_otm), "sweeps": len(per_sweep), "orders_merged": len(o_otm) - len(per_sweep),
        "sweeps_with_2plus_orders": int((per_sweep > 1).sum()),
        "orders_in_multi_order_sweeps": int((per_sweep[sw] > 1).sum()),
        "max_orders_per_sweep": int(per_sweep.max())}])
    sweep_report.to_csv(res / "phase3_v1_sweeps.csv", index=False)
    print("\nSweep grouping (OTM orders):\n" + sweep_report.to_string(index=False))

    gid = np.arange(len(o_otm))                      # order rows are already one per group
    splits = []
    for m, tr, te in walk_forward_splits(o_otm["t"].to_numpy(np.int64), gid):
        r = {"test_month": m, "train_orders": int(tr.sum()), "test_orders": int(te.sum()),
             "train_last_t_utc": pd.to_datetime(o_otm.loc[tr, "t"].max(), unit="ms", utc=True) if tr.any() else None,
             "test_first_t_utc": pd.to_datetime(o_otm.loc[te, "t"].min(), unit="ms", utc=True)}
        for name in HORIZONS:
            r[f"train_labelled_{name}"] = int(o_otm.loc[tr, f"toxic_{name}"].notna().sum())
            r[f"test_labelled_{name}"] = int(o_otm.loc[te, f"toxic_{name}"].notna().sum())
            r[f"test_toxic_rate_{name}"] = o_otm.loc[te, f"toxic_{name}"].mean()
        splits.append(r)
    splits = pd.DataFrame(splits)

    rates = pd.DataFrame(rates)
    perp_loss = pd.DataFrame(perp_loss)
    rates.to_csv(res / "phase3_v1_base_rates.csv", index=False, float_format="%.6g")
    perp_loss.to_csv(res / "phase3_v1_perp_filter.csv", index=False, float_format="%.6g")
    ess.to_csv(res / "phase3_v1_sample_size.csv", index=False)
    splits.to_csv(res / "phase3_v1_splits.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(f"OTM orders: {len(o_otm)}, ITM orders (unused): {len(o_itm)}")
    print("\nBase rates:\n" + rates.round(5).to_string(index=False))
    print("\nPerp-trade filter (OTM trades):\n" + perp_loss.round(5).to_string(index=False))
    print("\nSample size:\n" + ess.to_string(index=False))
    print("\nSplits:\n" + splits.to_string(index=False, float_format="%.4f"))
    print("\nOTM order feature missing shares:\n" + o_otm[ORDER_FEATURES].isna().mean().round(4).to_string())


if __name__ == "__main__":
    main()
