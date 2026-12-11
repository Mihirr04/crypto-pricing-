"""Phase 3 fifth round: logistic regression with signed features, and LightGBM, on the 60 s label.

Usage, from the repo root (writes results/phase3_gbm_*.csv and data/phase3/gbm_preds/<fold>.parquet):
    .venv\\Scripts\\python.exe -m src.models.toxic_gbm

Protocol (as src/models/toxic_baselines.py): usable walk-forward folds, labels from each fold's
own table (break-even rule), train = labelled orders with t < cutoff, test = labelled orders in
the test month. Rows from the November holdout on are dropped before anything else.

Models per fold:
- lr: logistic regression on MODEL_FEATURES (the fourth-round model, refitted here).
- lr_signed: the same plus perp_ret_1m/5m and flow_imb_5m signed by d = side x sign(delta).
- gbm: LightGBM on the lr_signed features (log transforms are irrelevant to trees; NaNs are
  left to LightGBM). Tuning uses only an inner time split of the training set
  (toxic_folds.inner_split: last 20% of the training period, 5 min gap):
  grid learning_rate {0.05, 0.1} x max_depth {4, 6} x min_child_samples {200, 2000},
  num_leaves = min(2^depth - 1, 63), up to 1000 trees, early stopping after 100 rounds without
  a gain in validation average precision. The config with the best validation AP is refitted
  on the whole training set with its best number of trees.
Calibration: Brier score, and ECE over 10 equal-count score bins. Importance: LightGBM gain
(share of the fold total), and permutation importance = AP drop on the test month when one
column is shuffled (300,000-row subsample, one shuffle, fixed seed).
"""
from __future__ import annotations

import itertools
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features import toxic_folds as tf
from src.models import toxic_baselines as tb
from src.models import toxic_eval as ev

HORIZON = "60s"
GRID = {"learning_rate": (0.05, 0.1), "max_depth": (4, 6), "min_child_samples": (200, 2000)}
MAX_TREES, PATIENCE = 1000, 100
N_PERM = 300_000
N_THREADS = 16
SEED = 0
CAL_BINS = 10


CLASSIFIER = {"objective": "binary", "metric": "average_precision"}


def lgb_params(learning_rate: float, max_depth: int, min_child_samples: int, task: dict | None = None) -> dict:
    """task: objective and metric (default the classifier), plus any objective parameters."""
    return {**(task or CLASSIFIER), "learning_rate": learning_rate, "max_depth": max_depth,
            "num_leaves": min(2 ** max_depth - 1, 63), "min_child_samples": min_child_samples,
            "verbose": -1, "num_threads": N_THREADS, "seed": SEED, "deterministic": True,
            "force_row_wise": True}


def tune_and_fit(X: pd.DataFrame, y: np.ndarray, inner: np.ndarray, val: np.ndarray, log=print,
                 task: dict | None = None, higher_better: bool = True):
    """(final booster on all of X, tuning table). inner/val are boolean masks over X's rows. The
    config with the best validation metric (task's metric; higher or lower is better) wins."""
    task = task or CLASSIFIER
    rows, best = [], None
    dtr = lgb.Dataset(X[inner], y[inner], free_raw_data=False)
    dva = lgb.Dataset(X[val], y[val], reference=dtr, free_raw_data=False)
    for lr, depth, mcs in itertools.product(*GRID.values()):
        p = lgb_params(lr, depth, mcs, task)
        t0 = time.time()
        b = lgb.train(p, dtr, MAX_TREES, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
        score = b.best_score["valid_0"][task["metric"]]
        rows.append({"learning_rate": lr, "max_depth": depth, "min_child_samples": mcs,
                     "best_iter": b.best_iteration, "val_metric": score, "secs": round(time.time() - t0, 1)})
        better = best is None or (score > best[0] if higher_better else score < best[0])
        if better:
            best = (score, p, b.best_iteration)
    _, p, n_iter = best
    log(f"  best {dict((k, p[k]) for k in GRID)} trees {n_iter} val {task['metric']} {best[0]:.6g}")
    final = lgb.train(p, lgb.Dataset(X, y), n_iter)
    return final, pd.DataFrame(rows)


def calibration(y: np.ndarray, p: np.ndarray, bins: int = CAL_BINS) -> tuple[dict, pd.DataFrame]:
    """Brier score, ECE and the reliability table over equal-count bins of p."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    rel = pd.DataFrame({"bin": b, "p": p, "y": y}).groupby("bin").agg(n=("y", "size"), mean_p=("p", "mean"),
                                                                      mean_y=("y", "mean")).reset_index()
    ece = float((rel["n"] / len(y) * (rel["mean_p"] - rel["mean_y"]).abs()).sum())
    return {"brier": float(np.mean((p - y) ** 2)), "ece": ece, "mean_p": float(p.mean()),
            "mean_y": float(y.mean())}, rel


def permutation_importance(booster, X: pd.DataFrame, y: np.ndarray, n: int = N_PERM, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(n, len(X)), replace=False)
    Xs, ys = X.iloc[idx].reset_index(drop=True), y[idx]
    base = ev.average_precision(ys, booster.predict(Xs))
    out = {}
    for c in X.columns:
        Xp = Xs.copy()
        Xp[c] = rng.permutation(Xp[c].to_numpy())
        out[c] = base - ev.average_precision(ys, booster.predict(Xp))
    return out


def run_fold(f, orders, trades, out_dir, log=print) -> dict:
    t = orders["t"].to_numpy(np.int64)
    y_all = tf.fold_labels(orders, tf.halfspread_table(trades, f.cutoff))[f"toxic_{HORIZON}"].to_numpy()
    lab = np.isfinite(y_all)
    tr, te = f.train_mask(t) & lab, f.test_mask(t) & lab
    assert t[tr].max() < f.cutoff and t[te].max() < f.test_end <= tf.month_start_ms(tf.HOLDOUT_MONTH)
    ytr, yte = y_all[tr], y_all[te]
    res = {"fold": f.name}
    # Logistic regressions.
    scores, coefs = {}, {}
    for name, feats in (("lr", tb.MODEL_FEATURES), ("lr_signed", tb.SIGNED_FEATURES)):
        Xtr, prep = tb.design(orders[tr], features=feats)
        Xte, _ = tb.design(orders[te], prep, features=feats)
        beta = tb.fit_logistic(Xtr, ytr)
        scores[name] = tb.predict_logistic(beta, Xte)
        coefs[name] = {"fold": f.name, "model": name, "intercept": beta[0], **dict(zip(feats, beta[1:]))}
    # LightGBM, tuned on the inner split of the training rows only.
    Ftr = tb.feature_frame(orders[tr], tb.SIGNED_FEATURES).reset_index(drop=True)
    Fte = tb.feature_frame(orders[te], tb.SIGNED_FEATURES).reset_index(drop=True)
    inner, val = tf.inner_split(t, tr, f.cutoff)
    assert not (inner & val).any() and t[val].max() < f.cutoff
    booster, tuning = tune_and_fit(Ftr, ytr, inner[tr], val[tr], log)
    scores["gbm"] = booster.predict(Fte)
    gain = booster.feature_importance("gain")
    perm = permutation_importance(booster, Fte, yte)
    pred = pd.DataFrame({"row": np.flatnonzero(te), "fold": f.name, "t": t[te],
                         "currency": orders.loc[te, "currency"].to_numpy(), "y": yte,
                         **{f"score_{k}": v for k, v in scores.items()}})
    pred.to_parquet(out_dir / f"{f.name}.parquet")
    res.update(n_train=int(tr.sum()), n_inner=int(inner.sum()), n_val=int(val.sum()), n_test=int(te.sum()),
               tuning=tuning.assign(fold=f.name), coefs=list(coefs.values()),
               gain={"fold": f.name, **dict(zip(tb.SIGNED_FEATURES, gain / gain.sum()))},
               perm={"fold": f.name, **perm})
    return res


def main() -> None:
    from src.db.connection import REPO_ROOT
    res_dir = REPO_ROOT / "results"
    out_dir = REPO_ROOT / "data" / "phase3" / "gbm_preds"
    out_dir.mkdir(parents=True, exist_ok=True)
    holdout_start = tf.month_start_ms(tf.HOLDOUT_MONTH)
    orders = pd.read_parquet(REPO_ROOT / "data" / "phase3" / "toxic_orders_otm.parquet")
    orders = orders[orders["t"] < holdout_start].reset_index(drop=True)   # never read the holdout
    trades = tf.load_trades_for_tables()
    trades = trades[trades["t"] < holdout_start]
    folds_report = pd.read_csv(res_dir / "phase3_folds.csv")
    plan = tf.fold_plan(orders["t"].to_numpy(np.int64))
    outs = []
    for f in tf.usable_folds(folds_report, plan):
        t0 = time.time()
        print(f"{f.name}: start", flush=True)
        outs.append(run_fold(f, orders, trades, out_dir))
        print(f"{f.name}: done in {time.time() - t0:.0f} s", flush=True)
    preds = pd.concat([pd.read_parquet(out_dir / f"{o['fold']}.parquet") for o in outs], ignore_index=True)
    sizes = pd.DataFrame([{k: o[k] for k in ("fold", "n_train", "n_inner", "n_val", "n_test")} for o in outs])
    tuning = pd.concat([o["tuning"] for o in outs], ignore_index=True)
    coefs = pd.DataFrame([c for o in outs for c in o["coefs"]])
    gain = pd.DataFrame([o["gain"] for o in outs])
    perm = pd.DataFrame([o["perm"] for o in outs])
    # Metrics, paired comparisons, calibration.
    models = ("lr", "lr_signed", "gbm")
    metrics = pd.concat([ev.evaluate(preds, "y", f"score_{m}", thresholds=()).assign(model=m) for m in models],
                        ignore_index=True)
    comp, cal, rel = [], [], []
    for fold, g in list(preds.groupby("fold")) + [("pooled", preds)]:
        cl = ev.clusters(g["t"].to_numpy())
        for a, b in (("lr_signed", "lr"), ("gbm", "lr_signed"), ("gbm", "lr")):
            d, se = ev.bootstrap_ap_diff(g["y"].to_numpy(), g[f"score_{a}"].to_numpy(), g[f"score_{b}"].to_numpy(), cl)
            comp.append({"fold": fold, "comparison": f"{a} - {b}", "d_pr_auc": d, "se": se, "z": d / se})
        for m in models:
            c, r = calibration(g["y"].to_numpy(), g[f"score_{m}"].to_numpy())
            cal.append({"fold": fold, "model": m, **c})
            rel.append(r.assign(fold=fold, model=m))
    comp, cal, rel = pd.DataFrame(comp), pd.DataFrame(cal), pd.concat(rel, ignore_index=True)
    imp = pd.DataFrame({"gain_mean": gain[tb.SIGNED_FEATURES].mean(), "perm_ap_drop_mean": perm[tb.SIGNED_FEATURES].mean(),
                        "perm_ap_drop_min": perm[tb.SIGNED_FEATURES].min(), "perm_ap_drop_max": perm[tb.SIGNED_FEATURES].max()})
    sig = coefs[coefs["model"] == "lr_signed"][tb.SIGNED_FEATURES]
    coef_sum = pd.DataFrame({"mean": sig.mean(), "min": sig.min(), "max": sig.max(),
                             "same_sign_all_folds": np.sign(sig).nunique() == 1})
    coef_sum = coef_sum.reindex(coef_sum["mean"].abs().sort_values(ascending=False).index)
    for name, df in (("sizes", sizes), ("tuning", tuning), ("lr_coefs_by_fold", coefs), ("lr_signed_coefs_summary", coef_sum),
                     ("metrics", metrics), ("comparisons", comp), ("calibration", cal), ("reliability", rel),
                     ("importance", imp), ("gain_by_fold", gain), ("perm_by_fold", perm)):
        df.to_csv(res_dir / f"phase3_gbm_{name}.csv", index=name in ("lr_signed_coefs_summary", "importance"),
                  float_format="%.6g")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    cols = ["model", "fold", "n", "base_rate", "pr_auc", "pr_auc_se", "precision@top10", "recall@top10",
            "lift@top10", "lift@top10_se", "precision@top20", "recall@top20", "lift@top20", "lift@top20_se"]
    print(metrics[cols].round(4).to_string(index=False))
    print("\n" + comp.round(4).to_string(index=False))
    print("\n" + cal.round(5).to_string(index=False))
    print("\n" + coef_sum.head(10).round(4).to_string())
    print("\n" + imp.sort_values("gain_mean", ascending=False).round(5).to_string())
    print("\n" + tuning.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
