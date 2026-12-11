"""Phase 4 overlay scores: Phase 3 models refitted without order-specific inputs (quote time).

Usage, from the repo root (writes data/phase4/quote_time_preds/<fold>.parquet and
results/phase4_quote_time_*.csv):
    .venv\\Scripts\\python.exe -u -m src.models.toxic_quote_time          # refit, all folds
    .venv\\Scripts\\python.exe -m src.models.toxic_quote_time compare     # gap vs size-aware

Why (docs/phase4_design.md, decision 2 (a)): a passive quote is posted before the order
arrives and Deribit has no last look, so a score used to widen or skip a quote must not use
anything learned from the order itself. Dropped: size_ratio (order size / median size), and for
the P&L model ln(amount) and the fill price (VWAP). Kept: side (the ask is only hit by buyers, so
the side is known for each quote) and every market-state input, all measured strictly before t.

Everything else is the frozen Phase 3 procedure: same orders, folds (2026-01 to 2026-10), labels
(60 s break-even rule from each fold's own half-spread table), signed logistic regression,
LightGBM classifier tuned on the inner split, Huber P&L regression with the same target
a (e - fee - m) (it still scales with the order's size; without the size input the model
predicts the expected P&L of an order arriving in that market state).
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from src.db.connection import REPO_ROOT
from src.features import toxic_folds as tf
from src.models import toxic_baselines as tb
from src.models import toxic_eval as ev
from src.models import toxic_gbm as tg
from src.models import toxic_pnl as tp

ORDER_SPECIFIC = ["size_ratio", "log_amount", "price"]
QT_FEATURES = [c for c in tb.SIGNED_FEATURES if c not in ORDER_SPECIFIC]
QT_PNL_FEATURES = [c for c in tp.PNL_FEATURES if c not in ORDER_SPECIFIC]
OUT = REPO_ROOT / "data" / "phase4" / "quote_time_preds"


def load_orders() -> pd.DataFrame:
    """Phase 3 orders before the holdout month, row index = the `row` of the Phase 3 predictions."""
    o = pd.read_parquet(REPO_ROOT / "data" / "phase3" / "toxic_orders_otm.parquet")
    return o[o["t"] < tf.month_start_ms(tf.HOLDOUT_MONTH)].reset_index(drop=True)


def run_fold(f, orders, trades, y_pnl, log=print) -> None:
    t = orders["t"].to_numpy(np.int64)
    y_all = tf.fold_labels(orders, tf.halfspread_table(trades, f.cutoff))["toxic_60s"].to_numpy()
    lab = np.isfinite(y_all)
    tr, te = f.train_mask(t) & lab, f.test_mask(t) & lab
    assert t[tr].max() < f.cutoff and t[te].max() < f.test_end <= tf.month_start_ms(tf.HOLDOUT_MONTH)
    ytr = y_all[tr]
    Xtr, prep = tb.design(orders[tr], features=QT_FEATURES)
    Xte, _ = tb.design(orders[te], prep, features=QT_FEATURES)
    score_lr = tb.predict_logistic(tb.fit_logistic(Xtr, ytr), Xte)
    inner, val = tf.inner_split(t, tr, f.cutoff)
    Ftr = tb.feature_frame(orders[tr], QT_FEATURES).reset_index(drop=True)
    Fte = tb.feature_frame(orders[te], QT_FEATURES).reset_index(drop=True)
    booster, _ = tg.tune_and_fit(Ftr, ytr, inner[tr], val[tr], log)
    score_gbm = booster.predict(Fte)
    lab_p = tr & np.isfinite(y_pnl)
    pbooster, _, _ = tp.fit_pnl(orders, y_pnl, lab_p, f.cutoff, log, features=QT_PNL_FEATURES)
    pred_pnl = pbooster.predict(tp.pnl_frame(orders[te], QT_PNL_FEATURES))
    pd.DataFrame({"row": np.flatnonzero(te), "fold": f.name, "t": t[te],
                  "currency": orders.loc[te, "currency"].to_numpy(), "y": y_all[te],
                  "score_lr_signed_qt": score_lr, "score_gbm_qt": score_gbm,
                  "pred_pnl_usd_qt": pred_pnl * orders.loc[te, "F0"].to_numpy(),
                  "train_end_ms": int(t[tr].max())}).to_parquet(OUT / f"{f.name}.parquet")


def refit() -> None:
    from scripts.toxic_economics import order_edge, maker_pnl
    OUT.mkdir(parents=True, exist_ok=True)
    orders = load_orders()
    trades = tf.load_trades_for_tables()
    trades = trades[trades["t"] < tf.month_start_ms(tf.HOLDOUT_MONTH)]
    y_pnl = maker_pnl(orders["amount"], order_edge(orders), orders["price"], orders["markout_60s"])
    plan = tf.fold_plan(orders["t"].to_numpy(np.int64))
    for f in tf.usable_folds(pd.read_csv(REPO_ROOT / "results" / "phase3_folds.csv"), plan):
        if (OUT / f"{f.name}.parquet").exists():
            continue
        t0 = time.time()
        run_fold(f, orders, trades, y_pnl, log=lambda *a, **k: None)
        print(f"{f.name}: done in {time.time() - t0:.0f} s", flush=True)


def compare() -> tuple[pd.DataFrame, pd.DataFrame]:
    """PR-AUC and 10% / 20% skip economics, size-aware (Phase 3 saved) vs quote-time, same orders."""
    from scripts import toxic_economics as te
    orders = load_orders()
    aware = te.load_fold_predictions()
    qt = pd.concat([pd.read_parquet(p) for p in sorted(OUT.glob("*.parquet"))], ignore_index=True)
    df = aware.merge(qt[["row", "score_lr_signed_qt", "score_gbm_qt", "pred_pnl_usd_qt"]], on="row", how="inner")
    assert len(df) == len(aware) == len(qt)
    cl = ev.clusters(df["t"].to_numpy())
    rows = []
    for name, col in (("lr_signed", "score_lr_signed"), ("lr_signed_qt", "score_lr_signed_qt"),
                      ("gbm", "score_gbm"), ("gbm_qt", "score_gbm_qt")):
        y, s = df["y"].to_numpy(), df[col].to_numpy()
        rows.append({"model": name, "pooled_pr_auc": ev.average_precision(y, s), "se": ev.bootstrap_ap_se(y, s, cl),
                     "mean_fold_pr_auc": df.groupby("fold").apply(lambda g: ev.average_precision(g["y"].to_numpy(), g[col].to_numpy())).mean(),
                     "base_rate": y.mean()})
    ap = pd.DataFrame(rows)
    for a, b in (("gbm", "gbm_qt"), ("lr_signed", "lr_signed_qt")):
        d, se = ev.bootstrap_ap_diff(df["y"].to_numpy(), df[f"score_{a}"].to_numpy(), df[f"score_{b}"].to_numpy(), cl)
        ap.loc[ap["model"] == b, ["diff_vs_size_aware", "diff_se"]] = [-d, se]
    risk = te.risk_columns(df)
    df["risk_gbm_pnl_qt"] = -df["pred_pnl_usd_qt"]
    risk.update({"lr_signed_qt": "score_lr_signed_qt", "gbm_qt": "score_gbm_qt", "gbm_pnl_qt": "risk_gbm_pnl_qt"})
    edge = te.order_edge(orders)
    comp = te.pnl_components(orders, df["row"].to_numpy(), edge).reset_index(drop=True)
    econ = te.pooled(te.skip_table(pd.concat([df.reset_index(drop=True), comp], axis=1), risk)).reset_index()
    ap.to_csv(REPO_ROOT / "results" / "phase4_quote_time_pr_auc.csv", index=False, float_format="%.6g")
    econ.to_csv(REPO_ROOT / "results" / "phase4_quote_time_skip.csv", index=False, float_format="%.6g")
    return ap, econ


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        pd.set_option("display.width", 250)
        a, e = compare()
        print(a.round(4).to_string(index=False))
        print(e[["model", "q", "usd_change", "usd_beyond_random", "usd_markout_avoided_beyond",
                 "usd_edge_kept_beyond", "usd_fee_saved_beyond"]].round(0).to_string(index=False))
    else:
        refit()
