"""Share of test orders whose break-even H - fee is above the tick (the floor does not bind),
by currency x T bucket and by currency x moneyness bucket, usable folds, 60 s labelled orders.

    .venv\\Scripts\\python.exe -m scripts.floor_share
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.db.connection import REPO_ROOT
from src.features import toxic_folds as tf


def main() -> None:
    res = REPO_ROOT / "results"
    orders = pd.read_parquet(REPO_ROOT / "data" / "phase3" / "toxic_orders_otm.parquet")
    orders = orders[orders["t"] < tf.month_start_ms(tf.HOLDOUT_MONTH)].reset_index(drop=True)
    trades = tf.load_trades_for_tables()
    trades = trades[trades["t"] < tf.month_start_ms(tf.HOLDOUT_MONTH)]
    plan = tf.fold_plan(orders["t"].to_numpy(np.int64))
    folds = pd.read_csv(res / "phase3_folds.csv")
    t = orders["t"].to_numpy(np.int64)
    parts = []
    for f in tf.usable_folds(folds, plan):
        te = f.test_mask(t) & orders["markout_60s"].notna().to_numpy()
        o = orders[te]
        lab = tf.fold_labels(o, tf.halfspread_table(trades, f.cutoff))
        H = lab["h_vp"].to_numpy() / 100 * o["vega_coin_w"].to_numpy()
        fee, tick = tf.maker_fee_coin(o["price"]), tf.tick_coin(o["price"])
        mb, tb_ = tf.cell_keys(o["k"].to_numpy(), o["T"].to_numpy())
        parts.append(pd.DataFrame({"fold": f.name, "currency": o["currency"].to_numpy(), "t_bucket": tb_,
                                   "m_bucket": mb, "above_tick": (H - fee > tick).astype(float),
                                   "H_vp": lab["h_vp"].to_numpy(), "fee_vp": fee / o["vega_coin_w"].to_numpy() * 100,
                                   "tick_vp": tick / o["vega_coin_w"].to_numpy() * 100,
                                   "fee_over_H": fee / H}))
        print(f.name, flush=True)
    d = pd.concat(parts, ignore_index=True)
    agg = dict(orders=("above_tick", "size"), share_above_tick=("above_tick", "mean"),
               median_H_vp=("H_vp", "median"), median_fee_vp=("fee_vp", "median"),
               median_tick_vp=("tick_vp", "median"), median_fee_over_H=("fee_over_H", "median"))
    by_t = d.groupby(["currency", "t_bucket"], observed=True).agg(**agg)
    by_m = d.groupby(["currency", "m_bucket"], observed=True).agg(**agg)
    tot = d.groupby("currency").agg(**agg)
    by_t.to_csv(res / "phase3_floor_share_by_tenor.csv", float_format="%.6g")
    by_m.to_csv(res / "phase3_floor_share_by_moneyness.csv", float_format="%.6g")
    pd.set_option("display.width", 200)
    print(tot.round(4).to_string()); print(by_t.round(4).to_string()); print(by_m.round(4).to_string())


if __name__ == "__main__":
    main()
