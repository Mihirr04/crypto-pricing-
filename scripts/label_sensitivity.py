"""Sensitivity of the 60 s toxic label (reporting only: nothing here changes the label).

    .venv\\Scripts\\python.exe -m scripts.label_sensitivity

1. Threshold scale: every usable fold's test labels with the break-even threshold multiplied by
   0.5, 1, 1.5, 2. Pooled rate (usable test orders) and fold-to-fold spread.
2. Mark vs quoted mid, on 2026-12-01 to 2026-12-09 (after the holdout; the November holdout is
   not read: tables use December trades only). For OTM population trades with a quote snapshot of
   the same instrument at most 5 min before t:
   - mid IV: Black-76 IV of the snapshot mid (bid + ask) / 2 at the snapshot's underlying price
     and time to expiry; V_mid = B76(F0, K, T, mid IV) / F0 at the trade's own F0 and T
     (reprices the stale snapshot to the trade's forward).
   - snapshot mark: same with the snapshot's mark price (same staleness as mid: isolates mark vs mid).
   - trade mark: Deribit mark at the trade (what the production label uses).
   h = s (price - reference) / vega_coin * 100 per trade; one table per variant from these trades
   (same cell rules); December OTM orders labelled with each table (break-even rule).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.db.connection import REPO_ROOT
from src.features import toxic_dataset as td
from src.features import toxic_folds as tf
from src.features.forward import MS_PER_YEAR
from src.pricing import black76
from src.pricing.implied_vol import implied_vol_coin

SCALES = (0.5, 1.0, 1.5, 2.0)
DEC_START = 1796083200000          # 2026-12-01 00:00 UTC
MAX_SNAPSHOT_AGE_MS = 300_000


def scale_sensitivity(orders, trades, plan, folds) -> pd.DataFrame:
    rows = []
    t = orders["t"].to_numpy(np.int64)
    for f in tf.usable_folds(folds, plan):
        tab = tf.halfspread_table(trades, f.cutoff)
        te = f.test_mask(t)
        sub = orders[te]
        for sc in SCALES:
            lab = tf.fold_labels(sub, tab, "breakeven", scale=sc)["toxic_60s"]
            rows.append({"fold": f.name, "scale": sc, "labelled": int(lab.notna().sum()),
                         "toxic": float(lab.sum()), "rate": lab.mean()})
    r = pd.DataFrame(rows)
    pooled = r.groupby("scale").apply(lambda g: g["toxic"].sum() / g["labelled"].sum(), include_groups=False)
    spread = r.groupby("scale")["rate"].agg(["mean", "std", "min", "max"])
    out = spread.assign(pooled=pooled, max_over_min=spread["max"] / spread["min"])
    return r, out


def dec_trades_with_snapshots() -> pd.DataFrame:
    tr = tf.load_trades_for_tables()
    tr = tr[tr["t"] >= DEC_START].copy()
    meta = pd.read_parquet(REPO_ROOT / "data" / "phase3" / "toxic_dataset.parquet",
                           columns=["trade_id", "instrument_name", "K", "is_call", "F0", "expiry_ms"])
    tr = tr.merge(meta, on="trade_id")
    q = td._query("""SELECT i.instrument_name, q.exchange_ts_ms AS qt, q.bid_price::float AS bid,
                            q.ask_price::float AS ask, q.mark_price::float AS qmark,
                            q.underlying_price::float AS q_f
                     FROM option_quotes q JOIN instruments i USING (instrument_id)
                     WHERE i.kind = 'option' AND q.exchange_ts_ms >= %(t0)s - 300000""", {"t0": DEC_START})
    q = q[(q["bid"] > 0) & (q["ask"] > q["bid"])].sort_values("qt")
    tr = tr.sort_values("t")
    m = pd.merge_asof(tr, q, left_on="t", right_on="qt", by="instrument_name", direction="backward",
                      tolerance=MAX_SNAPSHOT_AGE_MS).dropna(subset=["qt"])
    Tq = (m["expiry_ms"] - m["qt"]) / MS_PER_YEAR
    Tt = (m["expiry_ms"] - m["t"]) / MS_PER_YEAR
    for name, px in (("mid", (m["bid"] + m["ask"]) / 2), ("qmark", m["qmark"])):
        iv = implied_vol_coin(px.to_numpy(), m["q_f"].to_numpy(), m["K"].to_numpy(), Tq.to_numpy(),
                              m["is_call"].to_numpy(bool))
        sig = np.where(iv.reason == "ok", iv.sigma, np.nan)
        ref = black76.price(m["F0"].to_numpy(), m["K"].to_numpy(), Tt.to_numpy(), sig,
                            m["is_call"].to_numpy(bool)) / m["F0"].to_numpy()
        m[f"h_{name}"] = tf.effective_half_spread_vp(m["price"], ref, m["side"], m["vega_coin"])
    m["h_trademark"] = m["h_vp"]
    return m.dropna(subset=["h_mid", "h_qmark"])


def mark_vs_mid(orders: pd.DataFrame) -> pd.DataFrame:
    m = dec_trades_with_snapshots()
    dec = orders[orders["t"] >= DEC_START]
    cutoff = int(m["t"].max()) + 1
    rows = []
    for name in ("trademark", "qmark", "mid"):
        tab = tf.halfspread_table(m.assign(h_vp=m[f"h_{name}"]), cutoff, window_ms=cutoff - DEC_START)
        lab = tf.fold_labels(dec, tab, "breakeven")
        rows.append({"reference": name, "trades": len(m), "median_h_vp": m[f"h_{name}"].median(),
                     "dec_orders_labelled_60s": int(lab["toxic_60s"].notna().sum()),
                     "toxic_60s": lab["toxic_60s"].mean(), "floor_binds": np.nanmean(lab["floor_binds"]),
                     "mean_threshold_vp": np.nanmean(lab["threshold_vp"])})
        eff = tf.fold_labels(dec, tf.halfspread_table(m.assign(h_vp=m[f"h_{name}"]), cutoff,
                                                      window_ms=cutoff - DEC_START, require_positive=True),
                             "effective")
        rows[-1]["toxic_60s_effective_rule"] = eff["toxic_60s"].mean()
    return pd.DataFrame(rows)


def main() -> None:
    res = REPO_ROOT / "results"
    orders = pd.read_parquet(REPO_ROOT / "data" / "phase3" / "toxic_orders_otm.parquet")
    folds = pd.read_csv(res / "phase3_folds.csv")
    trades = tf.load_trades_for_tables()
    plan = tf.fold_plan(orders["t"].to_numpy(np.int64))
    per_fold, summary = scale_sensitivity(orders, trades, plan, folds)
    mm = mark_vs_mid(orders)
    per_fold.to_csv(res / "phase3_label_scale_by_fold.csv", index=False, float_format="%.6g")
    summary.to_csv(res / "phase3_label_scale_summary.csv", float_format="%.6g")
    mm.to_csv(res / "phase3_label_mark_vs_mid.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 200)
    print("Threshold scale (usable folds, 60 s):\n" + summary.round(4).to_string())
    print("\nPer fold:\n" + per_fold.pivot(index="fold", columns="scale", values="rate").round(4).to_string())
    print("\nMark vs mid, 2026-12-01 to 12-09:\n" + mm.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
