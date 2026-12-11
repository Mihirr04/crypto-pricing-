"""Simple economic check of the toxic-flow scores (fifth round, reporting only).

    .venv\\Scripts\\python.exe -m scripts.toxic_economics
(needs data/phase3/gbm_preds/*.parquet from src.models.toxic_gbm)

Maker P&L of one test order i, coin (a_i contracts):
    pnl_i = a_i (e_i - fee_i - m_i)
- e_i: the maker's edge against the mid proxy, fill-weighted s (price - mark) over the order's
  fills, mark = Deribit mark price at each fill, s = +1 taker buy (the maker sold).
- fee_i: maker fee per contract, min(0.0003, 0.125 price_i) (the label's fee rule).
- m_i: 60 s markout, s (V_60 - V_0) at the trade's IV (the taker's gain from the trade price).
So pnl_i is the maker's mark-to-market against mid 60 s later, holding the vol gap between the
trade and mark constant. Each fold: total over test orders vs skipping the ceil(q n) orders the
model scores highest (q = 10%, 20%; ties broken at random, fixed seed). Change = -sum of pnl over
the skipped orders, split into the markout avoided (sum a m over skipped) and the edge net of fees
given up (-sum a (e - fee) over skipped). A random skip of q is the reference: expected change
-q x total; "beyond random" = change - (-q x total) is what the model's ranking adds.

Assumptions (stated, not tested): the maker would have filled every order and skipping one
changes nothing else (no queue position, no adverse selection on the remaining quotes, no
inventory or hedging cost, no change in other traders' behaviour); the P&L is a 60 s
mark-to-market, not a realized P&L; mark is the mid proxy (on traded instruments mark sits
toward the side the taker hits, so e_i understates the edge against mid, docs/phase3_dataset.md).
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
MODELS = ("lr_signed", "gbm")


def order_edge(orders: pd.DataFrame) -> np.ndarray:
    """Fill-weighted s (price - mark) per order, coin per contract."""
    tr = pd.read_parquet(REPO_ROOT / "data" / "phase3" / "toxic_dataset.parquet",
                         columns=["trade_id", "currency", "instrument_name", "t", "side", "price", "amount"])
    mk = pd.read_parquet(REPO_ROOT / "data" / "phase3" / "trade_mark_price.parquet", columns=["trade_id", "mark_price"])
    tr = tr.merge(mk, on="trade_id")
    tr["_w"] = tr["amount"] * tr["side"] * (tr["price"] - tr["mark_price"])
    g = tr.groupby(GROUP_KEY, sort=False).agg(_w=("_w", "sum"), _a=("amount", "sum")).reset_index()
    g["edge"] = g["_w"] / g["_a"]
    e = orders[GROUP_KEY].merge(g[GROUP_KEY + ["edge"]], how="left", on=GROUP_KEY)["edge"].to_numpy()
    return e


def maker_pnl(amount, edge, price, markout) -> np.ndarray:
    """a (e - fee - m), coin; fee = min(0.0003, 0.125 price) per contract."""
    return np.asarray(amount, float) * (np.asarray(edge, float) - tf.maker_fee_coin(price) - np.asarray(markout, float))


def main() -> None:
    res = REPO_ROOT / "results"
    orders = pd.read_parquet(REPO_ROOT / "data" / "phase3" / "toxic_orders_otm.parquet")
    orders = orders[orders["t"] < tf.month_start_ms(tf.HOLDOUT_MONTH)].reset_index(drop=True)
    preds = pd.concat([pd.read_parquet(p) for p in sorted((REPO_ROOT / "data" / "phase3" / "gbm_preds").glob("*.parquet"))],
                      ignore_index=True)
    edge = order_edge(orders)
    o = orders.loc[preds["row"]]
    preds["pnl"] = maker_pnl(o["amount"], edge[preds["row"]], o["price"], o["markout_60s"])
    preds["usd"] = preds["pnl"] * o["F0"].to_numpy()
    preds["mk_coin"] = (o["amount"] * o["markout_60s"]).to_numpy()
    preds["mk_usd"] = preds["mk_coin"] * o["F0"].to_numpy()
    print(f"orders without an edge (no mark): {np.isnan(preds['pnl']).sum()} of {len(preds)}")
    preds["pnl"] = preds["pnl"].fillna(0.0)
    preds["usd"] = preds["usd"].fillna(0.0)
    rows = []
    for fold, g in preds.groupby("fold"):
        for m in MODELS:
            for q in QS:
                skip = ev.top_fraction_flags(g[f"score_{m}"].to_numpy(), q).astype(bool)
                r = {"fold": fold, "model": m, "q": q, "n": len(g), "n_skipped": int(skip.sum()),
                     "toxic_share_skipped": g["y"].to_numpy()[skip].mean(), "toxic_share_all": g["y"].mean(),
                     "usd_total": g["usd"].sum(), "usd_change": -g["usd"].to_numpy()[skip].sum(),
                     "usd_change_random": -q * g["usd"].sum(),
                     "usd_markout_avoided": g["mk_usd"].to_numpy()[skip].sum(),
                     "usd_markout_avoided_random": q * g["mk_usd"].sum()}
                r["usd_beyond_random"] = r["usd_change"] - r["usd_change_random"]
                for ccy in ("BTC", "ETH"):
                    c = (g["currency"] == ccy).to_numpy()
                    tot = g["pnl"].to_numpy()[c].sum()
                    ch = -g["pnl"].to_numpy()[c & skip].sum()
                    mk = g["mk_coin"].to_numpy()
                    r.update({f"{ccy}_markout_avoided_coin": mk[c & skip].sum(),
                              f"{ccy}_markout_avoided_random_coin": q * mk[c].sum(),
                              f"{ccy}_change_beyond_random_coin": ch + q * tot})
                    r.update({f"{ccy}_n": int(c.sum()), f"{ccy}_total_coin": tot, f"{ccy}_change_coin": ch,
                              f"{ccy}_total_per_1000": tot / c.sum() * 1000, f"{ccy}_change_per_1000": ch / c.sum() * 1000,
                              f"{ccy}_change_random_coin": -q * tot})
                rows.append(r)
    out = pd.DataFrame(rows)
    # Decomposition of the change, all orders: sum a e, sum a fee, sum a m per currency.
    dec = preds.assign(a=o["amount"].to_numpy(), ae=o["amount"].to_numpy() * edge[preds["row"]],
                       afee=o["amount"].to_numpy() * tf.maker_fee_coin(o["price"]),
                       am=preds["mk_coin"]).groupby("currency")[["a", "ae", "afee", "am", "pnl"]].sum()
    dec.to_csv(res / "phase3_economics_decomposition.csv", float_format="%.6g")
    print("Totals over all test orders (coin):\n" + dec.round(2).to_string())
    pooled = out.groupby(["model", "q"])[[c for c in out.columns if c.endswith(("_coin", "_n")) or c.startswith("usd_")]].sum()
    for ccy in ("BTC", "ETH"):
        pooled[f"{ccy}_total_per_1000"] = pooled[f"{ccy}_total_coin"] / pooled[f"{ccy}_n"] * 1000
        pooled[f"{ccy}_change_per_1000"] = pooled[f"{ccy}_change_coin"] / pooled[f"{ccy}_n"] * 1000
    out.to_csv(res / "phase3_economics_by_fold.csv", index=False, float_format="%.6g")
    pooled.to_csv(res / "phase3_economics_pooled.csv", float_format="%.6g")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    cols = ["fold", "model", "q", "toxic_share_skipped", "BTC_total_coin", "BTC_change_coin", "BTC_change_per_1000",
            "BTC_change_beyond_random_coin", "ETH_total_coin", "ETH_change_coin", "ETH_change_per_1000",
            "ETH_change_beyond_random_coin", "usd_change", "usd_beyond_random", "usd_markout_avoided",
            "usd_markout_avoided_random"]
    print(out[cols].round(4).to_string(index=False))
    print("\nPooled over folds:\n" + pooled.round(4).to_string())


if __name__ == "__main__":
    main()
