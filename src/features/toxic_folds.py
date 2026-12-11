"""Phase 3 fold structure, final holdout and per-fold half-spread tables (labels per fold).

Usage, from the repo root (reads data/phase3/toxic_orders_otm.parquet, toxic_dataset.parquet and
the trades' mark prices; writes results/phase3_folds.csv, results/phase3_halfspread_folds.csv):
    .venv\\Scripts\\python.exe -m src.features.toxic_folds

Fixed 2026-12-10, before any per-fold label was computed (reasons: docs/phase3_dataset.md,
"Per-fold labels, holdout and folds"):
- Final holdout: calendar month HOLDOUT_MONTH (the last full month of data). It is in no fold, no
  table, no threshold and no feature choice, and is evaluated once, after the model is final.
  Data after it (2026-12-01 to 2026-12-09) is unused.
- Folds: expanding monthly walk-forward. Test = calendar month m; cutoff c = start(m) - 5 min
  (longest label horizon); train = orders with t < c. A fold needs at least MIN_TRAIN_DAYS of
  data before c, otherwise it is dropped.
- Half-spread per fold, from trades only (no quote history exists before 2026-11-28):
  effective half-spread h = s * (price - mark) / vega_coin * 100 (vol points), s = +1 taker buy,
  mark = Deribit mark price at the trade (a mid proxy: median (mark - mid) / half-spread = 0.00 to
  0.02 on the live quotes). Table = median h per currency x k/sqrt(T) bucket x T bucket over the
  OTM population trades with t in [c - HS_WINDOW_MS, c). A cell needs HS_MIN_N trades, else the
  currency x T-bucket median (HS_MIN_N trades), else no threshold.
- Labels of fold f (train and test rows alike), fourth round (break-even): threshold =
  max(h_f / 100 * vega_coin_w - maker fee, tick), maker fee = min(0.0003, 0.125 * price), tick
  0.0001 or 0.0005 coin from a price of 0.005; toxic_N = markout_N > threshold. Markouts are
  unchanged. The third-round rule (threshold = h_f / 100 * vega_coin_w, medians required > 0) is
  kept as rule 'effective' for comparison.
- A fold is unusable if fewer than MIN_LABEL_COVERAGE of its labelled test orders get a threshold.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features import toxic_dataset as td
from src.features.toxic_orders import SPLIT_GAP_MS
from src.models.evaluation import EXPIRY_EDGES_DAYS, MONEYNESS_EDGES

DAY_MS = 86_400_000
HOLDOUT_MONTH = "2026-11"
MIN_TRAIN_DAYS = 30
HS_WINDOW_MS = 30 * DAY_MS
HS_MIN_N = 200
MIN_LABEL_COVERAGE = 0.99
DATA_START_MS = td.START_MS
PRIMARY = "60s"
# Deribit options fees and ticks (docs/phase3_dataset.md, "Fee-inclusive break-even threshold").
MAKER_FEE_COIN = 0.0003       # Standard tier: 3 bps of the underlying per contract (official schedule)
FEE_CAP_SHARE = 0.125         # Standard tier: fee per contract <= 12.5% of the option price
STANDARD = (MAKER_FEE_COIN, FEE_CAP_SHARE)
VIP1 = (0.00025, 0.1042)      # sensitivity only: VIP1 maker about 2.5 bps, cap about 10.42%
TICK_SMALL, TICK_LARGE, TICK_STEP_PRICE = 0.0001, 0.0005, 0.005   # coin; larger tick from 0.005
RULES = ("breakeven", "effective")  # current rule; third-round rule (effective spread, no fees)

M_LABELS = [str(i) for i in pd.IntervalIndex.from_breaks(MONEYNESS_EDGES, closed="right")]
T_LABELS = [str(i) for i in pd.IntervalIndex.from_breaks(EXPIRY_EDGES_DAYS, closed="left")]


def month_start_ms(m: str) -> int:
    return int(pd.Timestamp(m + "-01", tz="UTC").timestamp() * 1000)


def next_month(m: str) -> str:
    return (pd.Period(m, "M") + 1).strftime("%Y-%m")


@dataclass(frozen=True)
class Fold:
    name: str            # test month 'YYYY-MM'
    role: str            # 'fold', 'holdout', 'dropped_short_train', 'unused_after_holdout'
    test_start: int      # ms, inclusive
    test_end: int        # ms, exclusive
    cutoff: int          # test_start - SPLIT_GAP_MS: train rows and table trades have t < cutoff
    train_days: float    # data available before the cutoff, days

    def train_mask(self, t: np.ndarray, groups: np.ndarray | None = None) -> np.ndarray:
        """Rows whose group time is in [DATA_START_MS, cutoff). groups: see group_time."""
        gt = group_time(t, groups)
        return (gt >= DATA_START_MS) & (gt < self.cutoff)

    def test_mask(self, t: np.ndarray, groups: np.ndarray | None = None) -> np.ndarray:
        gt = group_time(t, groups)
        return (gt >= self.test_start) & (gt < self.test_end)


def group_time(t: np.ndarray, groups: np.ndarray | None = None) -> np.ndarray:
    """Earliest t of each row's group (the row's own t if groups is None). Placing every row by
    its group time keeps a group on one side of every boundary. Use group_ids(df, 'order') or
    group_ids(df, 'sweep') from toxic_orders for the grouping level."""
    t = np.asarray(t, np.int64)
    if groups is None:
        return t
    return pd.Series(t).groupby(np.asarray(groups)).transform("min").to_numpy(np.int64)


def fold_plan(t_ms: np.ndarray, holdout: str = HOLDOUT_MONTH, data_start: int = DATA_START_MS,
              min_train_days: float = MIN_TRAIN_DAYS) -> list[Fold]:
    """One Fold per calendar month present in t_ms, with its role. Walk-forward folds are the
    months before the holdout with at least min_train_days of data before their cutoff."""
    months = sorted(set(pd.to_datetime(np.asarray(t_ms, np.int64), unit="ms", utc=True).strftime("%Y-%m")))
    out = []
    for m in months:
        start, end = month_start_ms(m), month_start_ms(next_month(m))
        cutoff = start - SPLIT_GAP_MS
        days = max(cutoff - data_start, 0) / DAY_MS
        if m > holdout:
            role = "unused_after_holdout"
        elif m == holdout:
            role = "holdout"
        elif days < min_train_days:
            role = "dropped_short_train"
        else:
            role = "fold"
        out.append(Fold(m, role, start, end, cutoff, days))
    return out


def walk_forward_folds(plan: list[Fold]) -> list[Fold]:
    return [f for f in plan if f.role == "fold"]


def holdout_fold(plan: list[Fold]) -> Fold:
    return next(f for f in plan if f.role == "holdout")


def effective_half_spread_vp(price, mark, side, vega_coin) -> np.ndarray:
    """s * (price - mark) / vega_coin * 100: what the taker paid over the mid proxy, vol points."""
    return (np.asarray(side, float) * (np.asarray(price, float) - np.asarray(mark, float))
            / np.asarray(vega_coin, float) * 100)


def cell_keys(k: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m, tb = td.buckets(np.asarray(k, float), np.asarray(T, float))
    return m.to_numpy(), tb.to_numpy()


def halfspread_table(trades: pd.DataFrame, cutoff_ms: int, window_ms: int = HS_WINDOW_MS,
                     min_n: int = HS_MIN_N, require_positive: bool = False) -> pd.DataFrame:
    """Per-fold table from trades with t in [cutoff - window, cutoff) only.

    trades: currency, t, k, T, h_vp (effective half-spread, vol points). Returns one row per
    currency x m_bucket x t_bucket (full grid) with h_vp (NaN = no threshold), n_cell, source.
    require_positive: the third-round rule (a median must also be > 0). The break-even rule drops
    it, because the tick floor already keeps the threshold positive.
    """
    t = trades["t"].to_numpy(np.int64)
    w = trades[(t >= cutoff_ms - window_ms) & (t < cutoff_ms)]
    mb, tb = cell_keys(w["k"].to_numpy(), w["T"].to_numpy())
    w = pd.DataFrame({"currency": w["currency"].to_numpy(), "m_bucket": mb, "t_bucket": tb,
                      "h": w["h_vp"].to_numpy(float)})
    cell = w.groupby(["currency", "m_bucket", "t_bucket"])["h"].agg(["median", "size"])
    exp = w.groupby(["currency", "t_bucket"])["h"].agg(["median", "size"])
    rows = []
    for ccy in ("BTC", "ETH"):
        for m in M_LABELS:
            for e in T_LABELS:
                c_med, c_n = cell["median"].get((ccy, m, e), np.nan), int(cell["size"].get((ccy, m, e), 0))
                e_med, e_n = exp["median"].get((ccy, e), np.nan), int(exp["size"].get((ccy, e), 0))
                pos = (lambda v: v > 0) if require_positive else (lambda v: np.isfinite(v))
                if c_n >= min_n and pos(c_med):
                    h, src = c_med, "cell"
                elif e_n >= min_n and pos(e_med):
                    h, src = e_med, "expiry_fallback"
                else:
                    h, src = np.nan, "none"
                rows.append({"currency": ccy, "m_bucket": m, "t_bucket": e, "h_vp": h,
                             "n_cell": c_n, "source": src})
    tab = pd.DataFrame(rows)
    tab["cutoff_ms"] = cutoff_ms
    tab["window_start_ms"] = cutoff_ms - window_ms
    return tab


def maker_fee_coin(price, tier: tuple[float, float] = STANDARD) -> np.ndarray:
    """Maker fee per contract, coin: min(rate, cap x option price). Standard: min(0.0003, 0.125 p)."""
    rate, cap = tier
    return np.minimum(rate, cap * np.asarray(price, float))


def tick_coin(price) -> np.ndarray:
    """Price tick at this option price, coin: 0.0001, or 0.0005 from a price of 0.005."""
    return np.where(np.asarray(price, float) >= TICK_STEP_PRICE, TICK_LARGE, TICK_SMALL)


def breakeven_threshold(h_vp, vega_coin, price, tier: tuple[float, float] = STANDARD) -> np.ndarray:
    """Maker's break-even markout, coin per contract: max(h / 100 * vega - fee, tick).
    NaN where h is NaN (no table value)."""
    H = np.asarray(h_vp, float) / 100 * np.asarray(vega_coin, float)
    thr = np.maximum(H - maker_fee_coin(price, tier), tick_coin(price))
    return np.where(np.isfinite(H), thr, np.nan)


def lookup_h(orders: pd.DataFrame, table: pd.DataFrame) -> np.ndarray:
    mb, tb = cell_keys(orders["k"].to_numpy(), orders["T"].to_numpy())
    key = pd.DataFrame({"currency": orders["currency"].to_numpy(), "m_bucket": mb, "t_bucket": tb})
    return key.merge(table[["currency", "m_bucket", "t_bucket", "h_vp"]], how="left",
                     on=["currency", "m_bucket", "t_bucket"])["h_vp"].to_numpy(float)


def fold_labels(orders: pd.DataFrame, table: pd.DataFrame, rule: str = "breakeven",
                scale: float = 1.0, tier: tuple[float, float] = STANDARD) -> pd.DataFrame:
    """Threshold (coin and vol points) and toxic_N for every order under one fold's table.

    rule 'breakeven' (current): threshold = max(h / 100 * vega_coin_w - maker fee, tick), fee and
    tick at the order's VWAP. rule 'effective' (third round): threshold = h / 100 * vega_coin_w.
    scale multiplies the final threshold (sensitivity checks only). NaN where the table has no
    value or the markout is not labelled.
    """
    h = lookup_h(orders, table)
    vega = orders["vega_coin_w"].to_numpy(float)
    if rule == "breakeven":
        thr = breakeven_threshold(h, vega, orders["price"].to_numpy(float), tier)
    elif rule == "effective":
        thr = h / 100 * vega
    else:
        raise ValueError(rule)
    thr = thr * scale
    out = pd.DataFrame({"h_vp": h, "threshold_coin": thr, "threshold_vp": thr / vega * 100},
                       index=orders.index)
    if rule == "breakeven":
        H = h / 100 * vega
        out["floor_binds"] = np.where(np.isfinite(H), (H - maker_fee_coin(orders["price"], tier) <=
                                                       tick_coin(orders["price"])).astype(float), np.nan)
    for name in td.HORIZONS:
        mk = orders[f"markout_{name}"].to_numpy(float)
        ok = np.isfinite(mk) & np.isfinite(thr)
        out[f"toxic_{name}"] = np.where(ok, (mk > thr).astype(float), np.nan)
    return out


def load_trades_for_tables() -> pd.DataFrame:
    """OTM population trades with their effective half-spread (mark price cached in
    data/phase3/trade_mark_price.parquet, queried from the database if missing)."""
    from src.db.connection import REPO_ROOT
    d3 = REPO_ROOT / "data" / "phase3"
    cols = ["trade_id", "currency", "t", "k", "T", "otm", "side", "price", "vega_coin"]
    tr = pd.read_parquet(d3 / "toxic_dataset.parquet", columns=cols)
    tr = tr[tr["otm"]]
    path = d3 / "trade_mark_price.parquet"
    if not path.exists():
        m = td._query("SELECT trade_id, mark_price FROM trades WHERE exchange_ts_ms >= %(t0)s",
                      {"t0": td.START_MS})
        m["mark_price"] = m["mark_price"].astype(float)
        m.to_parquet(path, index=False)
    m = pd.read_parquet(path)
    tr = tr.merge(m, on="trade_id", how="left")
    tr["h_vp"] = effective_half_spread_vp(tr["price"], tr["mark_price"], tr["side"], tr["vega_coin"])
    return tr


def fold_report(orders: pd.DataFrame, trades: pd.DataFrame, plan: list[Fold]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per month, all tables). Per walk-forward fold: sizes, threshold coverage and
    usability under the break-even rule, and test-month toxic rates under the third-round
    ('effective') and current ('breakeven') rules. The holdout gets its table and size only."""
    t = orders["t"].to_numpy(np.int64)
    tables, rows = [], []
    for f in plan:
        r = {"month": f.name, "role": f.role, "train_days": round(f.train_days, 2),
             "cutoff_utc": pd.to_datetime(f.cutoff, unit="ms", utc=True)}
        if f.role in ("fold", "holdout"):
            tab = halfspread_table(trades, f.cutoff)
            tables.append(tab.assign(month=f.name, role=f.role, rule="breakeven"))
            r["table_cells_own"] = int((tab["source"] == "cell").sum())
            r["table_cells_fallback"] = int((tab["source"] == "expiry_fallback").sum())
            r["table_cells_none"] = int((tab["source"] == "none").sum())
        if f.role == "fold":
            tab_old = halfspread_table(trades, f.cutoff, require_positive=True)
            tables.append(tab_old.assign(month=f.name, role=f.role, rule="effective"))
            tr, te = f.train_mask(t), f.test_mask(t)
            new = fold_labels(orders, tab, "breakeven")
            old = fold_labels(orders, tab_old, "effective")
            test_lab = te & orders[f"markout_{PRIMARY}"].notna().to_numpy()
            cov = np.isfinite(new["threshold_coin"].to_numpy()[test_lab]).mean()
            cov_old = np.isfinite(old["threshold_coin"].to_numpy()[test_lab]).mean()
            r.update(train_orders=int(tr.sum()), test_orders=int(te.sum()),
                     train_labelled_60s=int(new.loc[tr, f"toxic_{PRIMARY}"].notna().sum()),
                     test_labelled_60s=int(new.loc[te, f"toxic_{PRIMARY}"].notna().sum()),
                     coverage=cov, usable=bool(cov >= MIN_LABEL_COVERAGE),
                     reason="" if cov >= MIN_LABEL_COVERAGE else f"threshold for only {cov:.1%} of test orders",
                     coverage_old=cov_old, usable_old=bool(cov_old >= MIN_LABEL_COVERAGE))
            for name in td.HORIZONS:
                r[f"toxic_{name}_old"] = old.loc[te, f"toxic_{name}"].mean()
                r[f"toxic_{name}_new"] = new.loc[te, f"toxic_{name}"].mean()
                r[f"train_toxic_{name}_new"] = new.loc[tr, f"toxic_{name}"].mean()
            for ccy in ("BTC", "ETH"):
                c = (orders["currency"] == ccy).to_numpy()
                r[f"toxic_60s_new_{ccy}"] = new.loc[te & c, "toxic_60s"].mean()
            r["threshold_vp_old_mean"] = np.nanmean(old.loc[te, "threshold_vp"])
            r["threshold_vp_new_mean"] = np.nanmean(new.loc[te, "threshold_vp"])
            r["threshold_vp_new_median"] = np.nanmedian(new.loc[te, "threshold_vp"])
            r["floor_binds_share"] = np.nanmean(new.loc[te, "floor_binds"])
        elif f.role == "holdout":
            # Sizes only: no label rate or other statistic of the holdout is computed here.
            r.update(test_orders=int(f.test_mask(t).sum()), usable=None, reason="final holdout, evaluated once")
        elif f.role == "dropped_short_train":
            r.update(usable=False, reason=f"only {f.train_days:.1f} days of data before the cutoff (< {MIN_TRAIN_DAYS})")
        else:
            r.update(usable=False, reason="after the holdout: unused")
        rows.append(r)
    folds = pd.DataFrame(rows)
    counts = ["table_cells_own", "table_cells_fallback", "table_cells_none", "train_orders",
              "test_orders", "train_labelled_60s", "test_labelled_60s"]
    folds[counts] = folds[counts].apply(pd.to_numeric).astype("Int64")   # NaN rows made them float
    return folds, pd.concat(tables, ignore_index=True)


INNER_VAL_SHARE = 0.2


def inner_split(t: np.ndarray, train: np.ndarray, cutoff_ms: int, val_share: float = INNER_VAL_SHARE,
                gap_ms: int = SPLIT_GAP_MS) -> tuple[np.ndarray, np.ndarray]:
    """Time-based validation split inside one fold's training set, for tuning only.

    Training period [t0, c), t0 = first training order, c = fold cutoff. Validation = training
    orders with t in [v, c), v = c - val_share (c - t0) (the last 20% of the period). Inner train
    = training orders with t < v - gap_ms, so no inner-train label window (horizon <= 5 min)
    reaches into validation. Validation ends before c, so it never touches the test month.
    """
    t = np.asarray(t, np.int64)
    t0 = int(t[train].min())
    v = int(cutoff_ms - val_share * (cutoff_ms - t0))
    val = train & (t >= v) & (t < cutoff_ms)
    inner = train & (t < v - gap_ms)
    return inner, val


def usable_folds(folds: pd.DataFrame, plan: list[Fold]) -> list[Fold]:
    ok = set(folds.loc[(folds["role"] == "fold") & (folds["usable"] == True), "month"])  # noqa: E712
    return [f for f in walk_forward_folds(plan) if f.name in ok]


def main() -> None:
    from src.db.connection import REPO_ROOT
    res = REPO_ROOT / "results"
    orders = pd.read_parquet(REPO_ROOT / "data" / "phase3" / "toxic_orders_otm.parquet")
    trades = load_trades_for_tables()
    plan = fold_plan(orders["t"].to_numpy(np.int64))
    folds, tables = fold_report(orders, trades, plan)
    tables.to_csv(res / "phase3_halfspread_folds.csv", index=False, float_format="%.5g")
    folds.to_csv(res / "phase3_folds.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    print(folds.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
