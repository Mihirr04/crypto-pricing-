"""Simple economic check of the toxic-flow scores (reporting only).

    .venv\\Scripts\\python.exe -m scripts.toxic_economics
(needs data/phase3/gbm_preds/*.parquet from src.models.toxic_gbm and data/phase3/pnl_preds/*.parquet
from src.models.toxic_pnl)

Maker P&L of one order i, coin (a_i contracts):
    pnl_i = a_i (e_i - fee_i - m_i)
- e_i: the maker's edge against the mid proxy, fill-weighted s (price - mark) over the order's
  fills, mark = Deribit mark price at each fill, s = +1 taker buy (the maker sold).
- fee_i: maker fee per contract, min(rate, cap x price_i); Standard tier min(0.0003, 0.125 p).
- m_i: 60 s markout, s (V_60 - V_0) at the trade's IV (the taker's gain from the trade price).
So pnl_i is the maker's mark-to-market against mid 60 s later, holding the vol gap between the
trade and mark constant. Each fold: skip the ceil(q n) orders with the highest risk score
(q = 10%, 20%; ties broken at random, fixed seed). Risk score: the classifier's probability, or
minus the P&L regression's prediction in USD. Change = -sum pnl over the skipped orders, split into
markout avoided (sum a m), edge kept (-sum a e) and fee saved (sum a fee). A random skip of q is
the reference: expected change q x (each component's total), sign as above; "beyond random" =
change minus that.

Assumptions (stated, not tested): the maker would have filled every order and skipping one
changes nothing else (no queue position, no adverse selection on the remaining quotes, no
inventory or hedging cost, no change in other traders' behaviour); the P&L is a 60 s
mark-to-market, not a realized P&L; mark is the mid proxy. On traded instruments mark sits toward
the side the taker hits (761 December trades, tentative), so e_i understates the edge against mid.
Coin P&L is reported per currency (BTC and ETH coin do not add); USD totals use F0 per order.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.db.connection import REPO_ROOT
from src.features import toxic_folds as tf
from src.features.toxic_orders import GROUP_KEY
from src.models import toxic_eval as ev

QS = (0.1, 0.2)


def order_edge(orders: pd.DataFrame) -> np.ndarray:
    """Fill-weighted s (price - mark) per order, coin per contract."""
    tr = pd.read_parquet(REPO_ROOT / "data" / "phase3" / "toxic_dataset.parquet",
                         columns=["trade_id", "currency", "instrument_name", "t", "side", "price", "amount"])
    mk = pd.read_parquet(REPO_ROOT / "data" / "phase3" / "trade_mark_price.parquet", columns=["trade_id", "mark_price"])
    tr = tr.merge(mk, on="trade_id")
    tr["_w"] = tr["amount"] * tr["side"] * (tr["price"] - tr["mark_price"])
    g = tr.groupby(GROUP_KEY, sort=False).agg(_w=("_w", "sum"), _a=("amount", "sum")).reset_index()
    g["edge"] = g["_w"] / g["_a"]
    return orders[GROUP_KEY].merge(g[GROUP_KEY + ["edge"]], how="left", on=GROUP_KEY)["edge"].to_numpy()


def maker_pnl(amount, edge, price, markout, tier=tf.STANDARD) -> np.ndarray:
    """a (e - fee - m), coin; fee = min(rate, cap x price) per contract."""
    return np.asarray(amount, float) * (np.asarray(edge, float) - tf.maker_fee_coin(price, tier) - np.asarray(markout, float))


def pnl_components(orders: pd.DataFrame, rows: np.ndarray, edge: np.ndarray, tier=tf.STANDARD) -> pd.DataFrame:
    """Per order (rows of orders): coin and USD amounts of edge, fee, markout and P&L."""
    o = orders.loc[rows]
    a, F = o["amount"].to_numpy(float), o["F0"].to_numpy(float)
    c = pd.DataFrame({"ae": a * edge[rows], "afee": a * tf.maker_fee_coin(o["price"], tier),
                      "am": a * o["markout_60s"].to_numpy(float)})
    c["pnl"] = c["ae"] - c["afee"] - c["am"]
    for k in ("ae", "afee", "am", "pnl"):
        c[f"{k}_usd"] = c[k] * F
    return c.fillna(0.0)


def skip_table(df: pd.DataFrame, risk: dict[str, str], qs=QS, by: str = "fold") -> pd.DataFrame:
    """df: one row per order with by, currency, y, the P&L components and the risk columns.
    risk: model name -> column, higher = skip first."""
    rows = []
    for key, g in df.groupby(by):
        n = len(g)
        tot = {k: g[f"{k}_usd"].sum() for k in ("ae", "afee", "am", "pnl")}
        for m, col in risk.items():
            for q in qs:
                skip = ev.top_fraction_flags(g[col].to_numpy(), q).astype(bool)
                s = {k: g[f"{k}_usd"].to_numpy()[skip].sum() for k in ("ae", "afee", "am", "pnl")}
                r = {by: key, "model": m, "q": q, "n": n, "toxic_share_skipped": g["y"].to_numpy()[skip].mean(),
                     "usd_total": tot["pnl"], "usd_change": -s["pnl"], "usd_change_random": -q * tot["pnl"],
                     "usd_markout_avoided_beyond": s["am"] - q * tot["am"],
                     "usd_edge_kept_beyond": -(s["ae"] - q * tot["ae"]),
                     "usd_fee_saved_beyond": s["afee"] - q * tot["afee"]}
                r["usd_beyond_random"] = r["usd_change"] - r["usd_change_random"]
                for ccy in ("BTC", "ETH"):
                    c = (g["currency"] == ccy).to_numpy()
                    tc = g["pnl"].to_numpy()[c].sum()
                    ch = -g["pnl"].to_numpy()[c & skip].sum()
                    r.update({f"{ccy}_n": int(c.sum()), f"{ccy}_total_coin": tc, f"{ccy}_change_coin": ch,
                              f"{ccy}_beyond_random_coin": ch + q * tc,
                              f"{ccy}_change_per_1000": ch / max(c.sum(), 1) * 1000,
                              f"{ccy}_beyond_random_per_1000": (ch + q * tc) / max(c.sum(), 1) * 1000})
                rows.append(r)
    return pd.DataFrame(rows)


def pooled(table: pd.DataFrame) -> pd.DataFrame:
    s = [c for c in table.columns if c.startswith("usd_") or c.endswith(("_coin", "_n"))]
    p = table.groupby(["model", "q"])[s].sum()
    for ccy in ("BTC", "ETH"):
        p[f"{ccy}_change_per_1000"] = p[f"{ccy}_change_coin"] / p[f"{ccy}_n"] * 1000
        p[f"{ccy}_beyond_random_per_1000"] = p[f"{ccy}_beyond_random_coin"] / p[f"{ccy}_n"] * 1000
    return p


def load_fold_predictions() -> pd.DataFrame:
    d = REPO_ROOT / "data" / "phase3"
    g = pd.concat([pd.read_parquet(p) for p in sorted((d / "gbm_preds").glob("*.parquet"))], ignore_index=True)
    pnl_dir = d / "pnl_preds"
    if pnl_dir.exists() and any(pnl_dir.glob("*.parquet")):
        p = pd.concat([pd.read_parquet(f) for f in sorted(pnl_dir.glob("*.parquet"))], ignore_index=True)
        g = g.merge(p[["row", "pred_pnl_usd"]], on="row", how="left")
    return g


def risk_columns(preds: pd.DataFrame) -> dict[str, str]:
    r = {"lr_signed": "score_lr_signed", "gbm": "score_gbm"}
    if "pred_pnl_usd" in preds:
        preds["risk_gbm_pnl"] = -preds["pred_pnl_usd"]
        r["gbm_pnl"] = "risk_gbm_pnl"
    return r


def main() -> None:
    res = REPO_ROOT / "results"
    orders = pd.read_parquet(REPO_ROOT / "data" / "phase3" / "toxic_orders_otm.parquet")
    orders = orders[orders["t"] < tf.month_start_ms(tf.HOLDOUT_MONTH)].reset_index(drop=True)
    preds = load_fold_predictions()
    risk = risk_columns(preds)
    edge = order_edge(orders)
    df = pd.concat([preds.reset_index(drop=True), pnl_components(orders, preds["row"].to_numpy(), edge).reset_index(drop=True)], axis=1)
    dec = df.groupby("currency")[["ae", "afee", "am", "pnl"]].sum()
    table = skip_table(df, risk)
    pool = pooled(table)
    dec.to_csv(res / "phase3_economics_decomposition.csv", float_format="%.6g")
    table.to_csv(res / "phase3_economics_by_fold.csv", index=False, float_format="%.6g")
    pool.to_csv(res / "phase3_economics_pooled.csv", float_format="%.6g")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print("Totals over all test orders (coin):\n" + dec.round(2).to_string())
    cols = ["fold", "model", "q", "usd_change", "usd_beyond_random", "usd_markout_avoided_beyond",
            "usd_edge_kept_beyond", "usd_fee_saved_beyond", "BTC_beyond_random_per_1000", "ETH_beyond_random_per_1000"]
    print(table[cols].round(3).to_string(index=False))
    print("\nPooled:\n" + pool[["usd_change", "usd_beyond_random", "usd_markout_avoided_beyond", "usd_edge_kept_beyond",
                                "usd_fee_saved_beyond", "BTC_beyond_random_per_1000", "ETH_beyond_random_per_1000"]].round(3).to_string())


if __name__ == "__main__":
    main()
