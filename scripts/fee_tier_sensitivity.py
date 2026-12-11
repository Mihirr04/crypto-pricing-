"""Fee-tier sensitivity: 60 s toxic base rate and skip economics at VIP1 fees (reporting only;
the main label stays on the Standard tier).

    .venv\\Scripts\\python.exe -m scripts.fee_tier_sensitivity
(run after src.models.toxic_gbm and src.models.toxic_pnl)

Standard: maker fee min(0.0003, 0.125 x price) per contract. VIP1: min(0.00025, 0.1042 x price)
(about 2.5 bps, cap about 10.42%). Labels: the break-even threshold max(H - fee, tick) at each
tier, per fold, usable folds, test months. Economics: the skip table of scripts/toxic_economics.py
with fees at VIP1. The models are the ones trained on Standard labels and Standard P&L (not
refitted): the question is how the measured value of the same rankings changes with the fee.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scripts import toxic_economics as te
from src.db.connection import REPO_ROOT
from src.features import toxic_folds as tf

TIERS = {"standard": tf.STANDARD, "vip1": tf.VIP1}


def main() -> None:
    res = REPO_ROOT / "results"
    orders = pd.read_parquet(REPO_ROOT / "data" / "phase3" / "toxic_orders_otm.parquet")
    orders = orders[orders["t"] < tf.month_start_ms(tf.HOLDOUT_MONTH)].reset_index(drop=True)
    trades = tf.load_trades_for_tables()
    trades = trades[trades["t"] < tf.month_start_ms(tf.HOLDOUT_MONTH)]
    t = orders["t"].to_numpy(np.int64)
    plan = tf.fold_plan(t)
    rows = []
    for f in tf.usable_folds(pd.read_csv(res / "phase3_folds.csv"), plan):
        te_mask = f.test_mask(t)
        o = orders[te_mask]
        tab = tf.halfspread_table(trades, f.cutoff)
        for name, tier in TIERS.items():
            lab = tf.fold_labels(o, tab, tier=tier)
            rows.append({"fold": f.name, "tier": name, "labelled": int(lab["toxic_60s"].notna().sum()),
                         "toxic": float(lab["toxic_60s"].sum()), "rate": lab["toxic_60s"].mean(),
                         "floor_binds": np.nanmean(lab["floor_binds"])})
        print(f.name, flush=True)
    rates = pd.DataFrame(rows)
    piv = rates.pivot(index="fold", columns="tier", values=["rate", "floor_binds"])
    pooled_rate = rates.groupby("tier").apply(lambda g: g["toxic"].sum() / g["labelled"].sum(), include_groups=False)
    # Economics at each tier with the same (Standard-trained) scores.
    preds = te.load_fold_predictions()
    risk = te.risk_columns(preds)
    edge = te.order_edge(orders)
    econ = []
    for name, tier in TIERS.items():
        df = pd.concat([preds.reset_index(drop=True),
                        te.pnl_components(orders, preds["row"].to_numpy(), edge, tier).reset_index(drop=True)], axis=1)
        p = te.pooled(te.skip_table(df, risk))
        econ.append(p.assign(tier=name).reset_index())
        tot = df.groupby("currency")[["ae", "afee", "am", "pnl"]].sum().assign(tier=name)
        econ_tot = tot if name == "standard" else pd.concat([econ_tot, tot])
    econ = pd.concat(econ, ignore_index=True)
    rates.to_csv(res / "phase3_fee_tier_rates.csv", index=False, float_format="%.6g")
    econ.to_csv(res / "phase3_fee_tier_economics.csv", index=False, float_format="%.6g")
    econ_tot.to_csv(res / "phase3_fee_tier_totals.csv", float_format="%.6g")
    pd.set_option("display.width", 250)
    print(piv.round(4).to_string())
    print("pooled 60 s rate:", pooled_rate.round(4).to_dict())
    print(econ_tot.round(2).to_string())
    print(econ[["tier", "model", "q", "usd_total", "usd_change", "usd_beyond_random", "usd_markout_avoided_beyond",
                "usd_edge_kept_beyond", "usd_fee_saved_beyond"]].round(0).to_string(index=False))


if __name__ == "__main__":
    main()
