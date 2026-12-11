"""Phase 3 final round: LightGBM regression of the maker's 60 s P&L per order (Huber loss).

Usage, from the repo root (writes data/phase3/pnl_preds/<fold>.parquet, results/phase3_pnl_*.csv):
    .venv\\Scripts\\python.exe -m src.models.toxic_pnl

Target, coin per order (scripts/toxic_economics.py): y = a (e - fee - m), a = contracts,
e = fill-weighted s (price - mark) (mark as the mid proxy, which understates the maker's edge:
761-trade evidence, tentative), fee = Standard tier min(0.0003, 0.125 price) per contract,
m = 60 s markout. Rows: the same labelled orders as the classifiers (60 s label defined in the
fold's table), same folds, same inner split (last 20% of the training period, 5 min gap).

Features: the classifier's 16 (toxic_baselines.SIGNED_FEATURES) plus ln(amount) and the fill
price (VWAP, coin). Both are known at the fill, and P&L scales with them; the classifiers do not
need them because their label is per contract.

Loss: Huber, L(r) = r^2 / 2 for |r| <= delta, delta (|r| - delta / 2) beyond. delta = 90th
percentile of |y| on the inner training rows: quadratic for typical orders, linear for the
largest (the top 1% of orders by |P&L| carry a third of it). Tuning: the classifier's grid
(learning rate {0.05, 0.1} x depth {4, 6} x min child samples {200, 2000}, up to 1000 trees, early
stopping after 100 rounds), selected on validation Huber loss (lower is better), refitted on the
whole training set with the best number of trees.

Use: skip the orders with the lowest predicted P&L in USD (prediction x F0, both known at t);
BTC and ETH coin are not comparable, so the ranking is in USD.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.features import toxic_folds as tf
from src.models import toxic_baselines as tb
from src.models import toxic_gbm as tg

PNL_FEATURES = tb.SIGNED_FEATURES + ["log_amount", "price"]
HUBER_QUANTILE = 0.9


def pnl_frame(orders: pd.DataFrame, features: list[str] = PNL_FEATURES) -> pd.DataFrame:
    f = tb.feature_frame(orders, tb.SIGNED_FEATURES).reset_index(drop=True)
    f["log_amount"] = np.log(orders["amount"].to_numpy(float))
    f["price"] = orders["price"].to_numpy(float)
    return f[features]


def huber_task(y_inner: np.ndarray) -> dict:
    delta = float(np.quantile(np.abs(y_inner), HUBER_QUANTILE))
    return {"objective": "huber", "alpha": delta, "metric": "huber"}


def fit_pnl(orders: pd.DataFrame, y: np.ndarray, train: np.ndarray, cutoff_ms: int, log=print,
            features: list[str] = PNL_FEATURES):
    """(booster on all training rows, tuning table, delta). y: target for every row of orders."""
    t = orders["t"].to_numpy(np.int64)
    inner, val = tf.inner_split(t, train, cutoff_ms)
    X = pnl_frame(orders[train], features)
    task = huber_task(y[inner])
    booster, tuning = tg.tune_and_fit(X, y[train], inner[train], val[train], log, task=task, higher_better=False)
    return booster, tuning, task["alpha"]


def main() -> None:
    from scripts.toxic_economics import order_edge, maker_pnl
    from src.db.connection import REPO_ROOT
    res = REPO_ROOT / "results"
    out_dir = REPO_ROOT / "data" / "phase3" / "pnl_preds"
    out_dir.mkdir(parents=True, exist_ok=True)
    hs = tf.month_start_ms(tf.HOLDOUT_MONTH)
    orders = pd.read_parquet(REPO_ROOT / "data" / "phase3" / "toxic_orders_otm.parquet")
    orders = orders[orders["t"] < hs].reset_index(drop=True)           # never read the holdout
    trades = tf.load_trades_for_tables()
    trades = trades[trades["t"] < hs]
    y_pnl = maker_pnl(orders["amount"], order_edge(orders), orders["price"], orders["markout_60s"])
    t = orders["t"].to_numpy(np.int64)
    plan = tf.fold_plan(t)
    tunings, gains = [], []
    for f in tf.usable_folds(pd.read_csv(res / "phase3_folds.csv"), plan):
        t0 = time.time()
        lab = np.isfinite(tf.fold_labels(orders, tf.halfspread_table(trades, f.cutoff))["toxic_60s"].to_numpy()) & np.isfinite(y_pnl)
        tr, te = f.train_mask(t) & lab, f.test_mask(t) & lab
        assert t[tr].max() < f.cutoff and t[te].max() < f.test_end <= hs
        booster, tuning, delta = fit_pnl(orders, y_pnl, tr, f.cutoff)
        pred = booster.predict(pnl_frame(orders[te]))
        pd.DataFrame({"row": np.flatnonzero(te), "fold": f.name, "y_pnl_coin": y_pnl[te], "pred_pnl_coin": pred,
                      "pred_pnl_usd": pred * orders.loc[te, "F0"].to_numpy()}).to_parquet(out_dir / f"{f.name}.parquet")
        g = booster.feature_importance("gain")
        gains.append({"fold": f.name, "huber_delta": delta, **dict(zip(PNL_FEATURES, g / g.sum()))})
        tunings.append(tuning.assign(fold=f.name, huber_delta=delta))
        print(f"{f.name}: delta {delta:.3g}, corr(pred, y) {np.corrcoef(pred, y_pnl[te])[0, 1]:.3f}, "
              f"{time.time() - t0:.0f} s", flush=True)
    pd.concat(tunings).to_csv(res / "phase3_pnl_tuning.csv", index=False, float_format="%.6g")
    gain = pd.DataFrame(gains)
    gain.to_csv(res / "phase3_pnl_gain_by_fold.csv", index=False, float_format="%.6g")
    print(gain[PNL_FEATURES].mean().sort_values(ascending=False).round(4).to_string())


if __name__ == "__main__":
    main()
