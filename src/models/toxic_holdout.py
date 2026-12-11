"""Phase 3 final holdout: November 2026, evaluated once with frozen procedures.

Usage, from the repo root (refuses to run twice; writes results/phase3_holdout_*.csv):
    .venv\\Scripts\\python.exe -m src.models.toxic_holdout

Frozen before November was read (committed before the run; docs/phase3_dataset.md, "Holdout"):
- Fold: test = 2026-11-01 to 2026-12-01 (UTC), cutoff = test start - 5 min, train = all labelled
  OTM orders with t < cutoff (2026-01 to 2026-10 plus the earlier data the folds used).
- Label: the Standard-tier break-even rule, threshold max(H - fee, tick), H from the half-spread
  table built from OTM trades in [cutoff - 30 d, cutoff) (toxic_folds.halfspread_table).
- Models, each with the procedure used on the walk-forward folds, refitted once on the whole
  training set (hyperparameters re-selected by the same inner split, last 20% of the training
  period with a 5 min gap, same grid):
  lr_signed (toxic_baselines, signed features), gbm (toxic_gbm classifier), gbm_pnl
  (toxic_pnl Huber regression of a (e - fee - m)).
- Metrics: PR-AUC with cluster-bootstrap SE, precision, recall and lift at the top 10% and 20%,
  paired PR-AUC differences, Brier score and ECE (10 bins), skip economics (top 10% and 20% by
  risk score, change beyond a random skip, its markout, edge and fee parts).
- Data after 2026-12-01 is not read.
Nothing is changed after the results are seen.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from scripts import toxic_economics as te
from src.features import toxic_folds as tf
from src.models import toxic_baselines as tb
from src.models import toxic_eval as ev
from src.models import toxic_gbm as tg
from src.models import toxic_pnl as tp

DONE_FILE = "phase3_holdout_RUN.txt"


def main() -> int:
    from src.db.connection import REPO_ROOT
    res = REPO_ROOT / "results"
    if (res / DONE_FILE).exists() and "--force" not in sys.argv:
        print(f"Holdout already evaluated ({res / DONE_FILE}). It is run once; not rerunning.")
        return 1
    orders = pd.read_parquet(REPO_ROOT / "data" / "phase3" / "toxic_orders_otm.parquet")
    plan = tf.fold_plan(orders["t"].to_numpy(np.int64))
    h = tf.holdout_fold(plan)
    orders = orders[orders["t"] < h.test_end].reset_index(drop=True)         # nothing after November
    trades = tf.load_trades_for_tables()
    trades = trades[trades["t"] < h.cutoff]                                  # table: before the cutoff
    t = orders["t"].to_numpy(np.int64)
    edge = te.order_edge(orders)
    y_pnl = te.maker_pnl(orders["amount"], edge, orders["price"], orders["markout_60s"])
    tab = tf.halfspread_table(trades, h.cutoff)
    y_all = tf.fold_labels(orders, tab)["toxic_60s"].to_numpy()
    lab = np.isfinite(y_all) & np.isfinite(y_pnl)
    tr, hold = h.train_mask(t) & lab, h.test_mask(t) & lab
    assert t[tr].max() < h.cutoff and t[hold].min() >= h.test_start and t[hold].max() < h.test_end
    cov = np.isfinite(y_all[h.test_mask(t) & orders["markout_60s"].notna().to_numpy()]).mean()
    print(f"train {tr.sum():,} (rate {y_all[tr].mean():.4f}), holdout {hold.sum():,}, threshold coverage {cov:.4f}", flush=True)
    # Frozen models.
    Xtr, prep = tb.design(orders[tr], features=tb.SIGNED_FEATURES)
    beta = tb.fit_logistic(Xtr, y_all[tr])
    s_lr = tb.predict_logistic(beta, tb.design(orders[hold], prep, features=tb.SIGNED_FEATURES)[0])
    inner, val = tf.inner_split(t, tr, h.cutoff)
    Ftr = tb.feature_frame(orders[tr], tb.SIGNED_FEATURES).reset_index(drop=True)
    clf, tune_clf = tg.tune_and_fit(Ftr, y_all[tr], inner[tr], val[tr])
    s_gbm = clf.predict(tb.feature_frame(orders[hold], tb.SIGNED_FEATURES).reset_index(drop=True))
    reg, tune_reg, delta = tp.fit_pnl(orders, y_pnl, tr, h.cutoff)
    pred_coin = reg.predict(tp.pnl_frame(orders[hold]))
    pred = pd.DataFrame({"row": np.flatnonzero(hold), "fold": h.name, "t": t[hold],
                         "currency": orders.loc[hold, "currency"].to_numpy(), "y": y_all[hold],
                         "score_lr_signed": s_lr, "score_gbm": s_gbm, "pred_pnl_coin": pred_coin,
                         "pred_pnl_usd": pred_coin * orders.loc[hold, "F0"].to_numpy(),
                         "y_pnl_coin": y_pnl[hold]})
    pred.to_parquet(REPO_ROOT / "data" / "phase3" / "holdout_preds.parquet")
    # Metrics.
    metrics = pd.concat([ev.evaluate(pred, "y", f"score_{m}", thresholds=()).assign(model=m)
                         for m in ("lr_signed", "gbm")], ignore_index=True)
    metrics = metrics[metrics["fold"] != "pooled"]
    cl = ev.clusters(pred["t"].to_numpy())
    d, se = ev.bootstrap_ap_diff(pred["y"].to_numpy(), pred["score_gbm"].to_numpy(), pred["score_lr_signed"].to_numpy(), cl)
    comp = pd.DataFrame([{"comparison": "gbm - lr_signed", "d_pr_auc": d, "se": se, "z": d / se}])
    cal, rel = [], []
    for m in ("lr_signed", "gbm"):
        c, r = tg.calibration(pred["y"].to_numpy(), pred[f"score_{m}"].to_numpy())
        cal.append({"model": m, **c})
        rel.append(r.assign(model=m))
    cal, rel = pd.DataFrame(cal), pd.concat(rel, ignore_index=True)
    risk = te.risk_columns(pred)
    df = pd.concat([pred.reset_index(drop=True), te.pnl_components(orders, pred["row"].to_numpy(), edge).reset_index(drop=True)], axis=1)
    econ = te.skip_table(df, risk)
    dec = df.groupby("currency")[["ae", "afee", "am", "pnl"]].sum()
    tuning = pd.concat([tune_clf.assign(model="gbm"), tune_reg.assign(model="gbm_pnl", huber_delta=delta)])
    for name, x in (("metrics", metrics), ("comparison", comp), ("calibration", cal), ("reliability", rel),
                    ("economics", econ), ("decomposition", dec), ("tuning", tuning)):
        x.to_csv(res / f"phase3_holdout_{name}.csv", index=name == "decomposition", float_format="%.6g")
    (res / DONE_FILE).write_text(f"November holdout evaluated once at {pd.Timestamp.now(tz='UTC')}\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    cols = ["model", "n", "base_rate", "pr_auc", "pr_auc_se", "precision@top10", "recall@top10", "lift@top10",
            "lift@top10_se", "precision@top20", "recall@top20", "lift@top20", "lift@top20_se"]
    print(metrics[cols].round(4).to_string(index=False))
    print(comp.round(4).to_string(index=False))
    print(cal.round(5).to_string(index=False))
    print(dec.round(2).to_string())
    print(econ[["model", "q", "usd_total", "usd_change", "usd_beyond_random", "usd_markout_avoided_beyond",
                "usd_edge_kept_beyond", "usd_fee_saved_beyond", "BTC_beyond_random_per_1000",
                "ETH_beyond_random_per_1000"]].round(3).to_string(index=False))
    print(tuning.round(5).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
