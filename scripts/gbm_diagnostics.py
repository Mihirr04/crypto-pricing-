"""Does LightGBM's gain over logistic regression come from the label's tick geometry? (reporting only)

    .venv\\Scripts\\python.exe -m scripts.gbm_diagnostics
(needs data/phase3/gbm_preds/*.parquet from src.models.toxic_gbm)

The 60 s label is in practice markout > tick(price) (docs/phase3_dataset.md, fifth round). The
tick in vol points, tick / vega_coin_w x 100, varies widely with k, T and price, so a model can
predict the label partly from where one tick is small relative to typical markouts, without any
information about the trader. Two checks:
1. lr_thr: the signed logistic regression plus log(threshold_vp) and 1[price < 0.005] (both known
   to the maker at the fill: its own quote price and the option's vega). If most of the GBM - LR
   gap closes, the GBM gain is mostly label geometry.
2. AP of lr_signed and gbm within quintiles of threshold_vp (per fold, then pooled over folds by
   averaging): the gain that remains when the threshold is held roughly fixed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.db.connection import REPO_ROOT
from src.features import toxic_folds as tf
from src.models import toxic_baselines as tb
from src.models import toxic_eval as ev


def threshold_features(o: pd.DataFrame) -> np.ndarray:
    tick = tf.tick_coin(o["price"])
    thr_vp = tick / o["vega_coin_w"].to_numpy(float) * 100
    return np.column_stack([np.log(thr_vp), (o["price"].to_numpy(float) < tf.TICK_STEP_PRICE).astype(float)])


def main() -> None:
    res = REPO_ROOT / "results"
    orders = pd.read_parquet(REPO_ROOT / "data" / "phase3" / "toxic_orders_otm.parquet")
    orders = orders[orders["t"] < tf.month_start_ms(tf.HOLDOUT_MONTH)].reset_index(drop=True)
    trades = tf.load_trades_for_tables()
    trades = trades[trades["t"] < tf.month_start_ms(tf.HOLDOUT_MONTH)]
    preds = {p.stem: pd.read_parquet(p) for p in sorted((REPO_ROOT / "data" / "phase3" / "gbm_preds").glob("*.parquet"))}
    plan = tf.fold_plan(orders["t"].to_numpy(np.int64))
    t = orders["t"].to_numpy(np.int64)
    rows, strata = [], []
    for f in tf.usable_folds(pd.read_csv(res / "phase3_folds.csv"), plan):
        y_all = tf.fold_labels(orders, tf.halfspread_table(trades, f.cutoff))["toxic_60s"].to_numpy()
        lab = np.isfinite(y_all)
        tr, te = f.train_mask(t) & lab, f.test_mask(t) & lab
        Xtr, prep = tb.design(orders[tr], features=tb.SIGNED_FEATURES)
        Xte, _ = tb.design(orders[te], prep, features=tb.SIGNED_FEATURES)
        Ztr, Zte = threshold_features(orders[tr]), threshold_features(orders[te])
        mu, sd = Ztr.mean(axis=0), Ztr.std(axis=0)
        beta = tb.fit_logistic(np.column_stack([Xtr, (Ztr - mu) / sd]), y_all[tr])
        p = preds[f.name]
        assert (p["row"].to_numpy() == np.flatnonzero(te)).all()
        p = p.assign(score_lr_thr=tb.predict_logistic(beta, np.column_stack([Xte, (Zte - mu) / sd])),
                     thr_vp=np.exp(Zte[:, 0]))
        cl = ev.clusters(p["t"].to_numpy())
        r = {"fold": f.name, "coef_log_thr_vp": beta[-2], "coef_price_lt_0005": beta[-1]}
        for m in ("lr_signed", "lr_thr", "gbm"):
            r[f"ap_{m}"] = ev.average_precision(p["y"], p[f"score_{m}"])
        for a, b in (("lr_thr", "lr_signed"), ("gbm", "lr_thr")):
            d, se = ev.bootstrap_ap_diff(p["y"].to_numpy(), p[f"score_{a}"].to_numpy(), p[f"score_{b}"].to_numpy(), cl)
            r[f"d_{a}_vs_{b}"], r[f"z_{a}_vs_{b}"] = d, d / se
        r["gap_closed_share"] = (r["ap_lr_thr"] - r["ap_lr_signed"]) / (r["ap_gbm"] - r["ap_lr_signed"])
        rows.append(r)
        q = pd.qcut(p["thr_vp"], 5, labels=False)
        for k in range(5):
            g = p[q == k]
            strata.append({"fold": f.name, "quintile": k + 1, "thr_vp_median": g["thr_vp"].median(),
                           "base_rate": g["y"].mean(), "ap_lr_signed": ev.average_precision(g["y"], g["score_lr_signed"]),
                           "ap_lr_thr": ev.average_precision(g["y"], g["score_lr_thr"]),
                           "ap_gbm": ev.average_precision(g["y"], g["score_gbm"])})
        print(f.name, flush=True)
    out, st = pd.DataFrame(rows), pd.DataFrame(strata)
    st_mean = st.groupby("quintile").mean(numeric_only=True)
    st_mean["gbm_over_lr_signed"] = st_mean["ap_gbm"] / st_mean["ap_lr_signed"]
    out.to_csv(res / "phase3_gbm_threshold_check.csv", index=False, float_format="%.6g")
    st.to_csv(res / "phase3_gbm_threshold_strata.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 220)
    print(out.round(4).to_string(index=False))
    print("\nWithin threshold quintiles (mean over folds):\n" + st_mean.round(4).to_string())


if __name__ == "__main__":
    main()
