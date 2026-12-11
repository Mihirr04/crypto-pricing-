"""Phase 3 baselines for the 60 s toxic label: training base rate, and logistic regression.

Usage, from the repo root (writes results/phase3_baselines_*.csv):
    .venv\\Scripts\\python.exe -m src.models.toxic_baselines

Protocol: usable walk-forward folds only (src/features/toxic_folds.py), labels from each fold's
own table (break-even rule), train = labelled orders with t < cutoff, test = labelled orders in
the test month. The November holdout is never read: every row used has t < its fold's test end,
and the last fold ends 2026-10-31.

Inputs (fixed before fitting, docs/phase3_dataset.md "Baselines"):
- the step 1 features plus d_atm_missing = 1[d_atm_iv_1h is NaN], with d_atm_iv_1h set to 0
  where missing (approved: keep with a missing indicator);
- size_ratio -> ln(size_ratio), secs_since_last -> ln(1 + secs): heavy-tailed, so raw values
  would let outliers dominate the standardized inputs;
- any other NaN takes the training median of its (transformed) feature: size_ratio 0.04%,
  secs_since_last 0.5% (no earlier trade in the instrument), perp_ret_5m 30 orders (the first
  minutes of the data, no perpetual price 5 min earlier);
- every input standardized with the training mean and standard deviation.

Logistic regression: p = sigmoid(b0 + x'b), maximum likelihood by Newton-Raphson with a
negligible ridge lambda = 1 on b (not b0) for numerical safety: gradient X'(y - p) - lambda b,
Hessian X'WX + lambda I, W = diag(p (1 - p)); stop when max |step| < 1e-8 (at most 50 steps).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features import toxic_folds as tf
from src.features.toxic_dataset import FEATURES
from src.models import toxic_eval as ev

HORIZON = "60s"
MISSING_INDICATOR = "d_atm_missing"
MODEL_FEATURES = FEATURES + [MISSING_INDICATOR]
LOG_FEATURES = {"size_ratio": np.log, "secs_since_last": np.log1p}
RIDGE = 1.0
DATM_COLS = ["d_atm_iv_1h", MISSING_INDICATOR]   # dropped together in the ablation
# Signed by the taker's direction d = side x sign(delta) (fifth round). Unsigned versions are kept.
SIGNED_SOURCES = ["perp_ret_1m", "perp_ret_5m", "flow_imb_5m"]
SIGNED = [f"{c}_signed" for c in SIGNED_SOURCES]
SIGNED_FEATURES = MODEL_FEATURES + SIGNED


def taker_direction(side, is_call) -> np.ndarray:
    """d = side x sign(delta): +1 if the taker gains when the underlying rises (call buy, put
    sell), -1 if they gain when it falls (put buy, call sell). side = +1 taker buy, -1 sell."""
    return np.asarray(side, float) * np.where(np.asarray(is_call, bool), 1.0, -1.0)


def add_signed_features(df: pd.DataFrame) -> pd.DataFrame:
    """x_signed = d x x for perp_ret_1m, perp_ret_5m, flow_imb_5m. For a return, x_signed > 0
    means the taker trades with the recent move (bets on continuation). For flow_imb_5m (net
    option buying, calls and puts together) it means the taker's direction agrees with the sign
    of recent net option buying, scaled by d."""
    out = df.copy()
    d = taker_direction(out["side"], out["is_call"])
    for c in SIGNED_SOURCES:
        out[f"{c}_signed"] = d * out[c].astype(float)
    return out


def add_missing_indicator(df: pd.DataFrame) -> pd.DataFrame:
    """d_atm_missing = 1 where d_atm_iv_1h is NaN, and d_atm_iv_1h := 0 there (no change).
    Uses only the row's own feature, which is computed from data before t."""
    out = df.copy()
    miss = out["d_atm_iv_1h"].isna()
    out[MISSING_INDICATOR] = miss.astype(float)
    out["d_atm_iv_1h"] = out["d_atm_iv_1h"].fillna(0.0)
    return out


@dataclass
class Prep:
    """Training-set statistics for the feature transform."""
    medians: dict
    mean: np.ndarray
    std: np.ndarray


def feature_frame(df: pd.DataFrame, features: list[str] = MODEL_FEATURES) -> pd.DataFrame:
    """Model inputs before imputation and scaling: missing indicator, signed features, logs.
    NaNs other than d_atm_iv_1h remain (trees use them; design() imputes for the LR)."""
    d = add_missing_indicator(df[FEATURES + ["is_call"]])
    d = add_signed_features(d)
    for c, f in LOG_FEATURES.items():
        d[c] = f(d[c].astype(float))
    return d[features]


def design(df: pd.DataFrame, prep: Prep | None = None,
           features: list[str] = MODEL_FEATURES) -> tuple[np.ndarray, Prep]:
    """Standardized design matrix (no intercept column) and the stats it used. prep None: fit the
    stats on df (training rows); otherwise apply the given training stats."""
    d = feature_frame(df, features)
    impute = [c for c in features if c not in DATM_COLS]       # d_atm has its indicator
    if prep is None:
        med = {c: float(d[c].median()) for c in impute}
    else:
        med = prep.medians
    for c in impute:
        d[c] = d[c].fillna(med[c])
    X = d[features].to_numpy(float)
    if prep is None:
        mu, sd = X.mean(axis=0), X.std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        prep = Prep(med, mu, sd)
    return (X - prep.mean) / prep.std, prep


def fit_logistic(X: np.ndarray, y: np.ndarray, ridge: float = RIDGE, tol: float = 1e-8,
                 max_iter: int = 50) -> np.ndarray:
    """[b0, b...] by Newton-Raphson (see module docstring)."""
    Z = np.column_stack([np.ones(len(X)), X])
    beta = np.zeros(Z.shape[1])
    beta[0] = np.log(y.mean() / (1 - y.mean()))
    pen = np.full(Z.shape[1], ridge)
    pen[0] = 0.0
    for _ in range(max_iter):
        p = 1 / (1 + np.exp(-(Z @ beta)))
        g = Z.T @ (y - p) - pen * beta
        H = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(pen)
        step = np.linalg.solve(H, g)
        beta += step
        if np.max(np.abs(step)) < tol:
            return beta
    raise RuntimeError("logistic regression did not converge")


def predict_logistic(beta: np.ndarray, X: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(beta[0] + X @ beta[1:])))


def run(orders: pd.DataFrame, trades: pd.DataFrame, folds_report: pd.DataFrame,
        log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(test predictions with fold, t, y, score_base, score_lr; coefficients per fold)."""
    plan = tf.fold_plan(orders["t"].to_numpy(np.int64))
    t = orders["t"].to_numpy(np.int64)
    preds, coefs = [], []
    for f in tf.usable_folds(folds_report, plan):
        y_all = tf.fold_labels(orders, tf.halfspread_table(trades, f.cutoff))[f"toxic_{HORIZON}"].to_numpy()
        lab = np.isfinite(y_all)
        tr, te = f.train_mask(t) & lab, f.test_mask(t) & lab
        assert t[tr].max() < f.cutoff and t[te].max() < f.test_end <= tf.month_start_ms(tf.HOLDOUT_MONTH)
        Xtr, prep = design(orders[tr])
        Xte, _ = design(orders[te], prep)
        beta = fit_logistic(Xtr, y_all[tr])
        keep = [j for j, c in enumerate(MODEL_FEATURES) if c not in DATM_COLS]
        beta_nd = fit_logistic(Xtr[:, keep], y_all[tr])
        base = y_all[tr].mean()
        preds.append(pd.DataFrame({"fold": f.name, "t": t[te], "currency": orders.loc[te, "currency"].to_numpy(),
                                   "y": y_all[te], "score_base": base, "score_lr": predict_logistic(beta, Xte),
                                   "score_lr_no_datm": predict_logistic(beta_nd, Xte[:, keep])}))
        coefs.append({"fold": f.name, "n_train": int(tr.sum()), "train_rate": base, "intercept": beta[0],
                      **dict(zip(MODEL_FEATURES, beta[1:]))})
        log(f"{f.name}: train {tr.sum():,} (rate {base:.4f}), test {te.sum():,}")
    return pd.concat(preds, ignore_index=True), pd.DataFrame(coefs)


def main() -> None:
    from src.db.connection import REPO_ROOT
    res = REPO_ROOT / "results"
    orders = pd.read_parquet(REPO_ROOT / "data" / "phase3" / "toxic_orders_otm.parquet")
    orders = orders[orders["t"] < tf.month_start_ms(tf.HOLDOUT_MONTH)].reset_index(drop=True)  # never read it
    trades = tf.load_trades_for_tables()
    trades = trades[trades["t"] < tf.month_start_ms(tf.HOLDOUT_MONTH)]
    folds_report = pd.read_csv(res / "phase3_folds.csv")
    preds, coefs = run(orders, trades, folds_report)
    preds.to_parquet(REPO_ROOT / "data" / "phase3" / "baseline_test_preds.parquet")
    comp = []
    for fold, g in list(preds.groupby("fold")) + [("pooled", preds)]:
        cl = ev.clusters(g["t"].to_numpy())
        for a, b in (("score_lr", "score_base"), ("score_lr", "score_lr_no_datm")):
            d, se = ev.bootstrap_ap_diff(g["y"].to_numpy(), g[a].to_numpy(), g[b].to_numpy(), cl)
            comp.append({"fold": fold, "comparison": f"{a[6:]} - {b[6:]}", "d_pr_auc": d, "se": se, "z": d / se})
    comp = pd.DataFrame(comp)
    comp.to_csv(res / "phase3_baselines_comparisons.csv", index=False, float_format="%.6g")
    out = []
    for name in ("score_base", "score_lr", "score_lr_no_datm"):
        e = ev.evaluate(preds, "y", name, thresholds=(), top_fractions=(0.1, 0.2))
        out.append(e.assign(model=name.replace("score_", "")))
    metrics = pd.concat(out, ignore_index=True)
    feats = coefs[MODEL_FEATURES]
    summary = pd.DataFrame({"mean": feats.mean(), "min": feats.min(), "max": feats.max(),
                            "same_sign_all_folds": (np.sign(feats).nunique() == 1),
                            "last_fold": feats.iloc[-1]})
    summary = summary.reindex(summary["mean"].abs().sort_values(ascending=False).index)
    metrics.to_csv(res / "phase3_baselines_metrics.csv", index=False, float_format="%.6g")
    coefs.to_csv(res / "phase3_baselines_coefs_by_fold.csv", index=False, float_format="%.6g")
    summary.to_csv(res / "phase3_baselines_coefs_summary.csv", float_format="%.6g")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    cols = ["model", "fold", "n", "base_rate", "pr_auc", "pr_auc_se", "pr_auc_lift",
            "precision@top10", "precision@top10_se", "recall@top10", "lift@top10", "lift@top10_se",
            "precision@top20", "recall@top20", "lift@top20", "lift@top20_se"]
    print(metrics[cols].round(4).to_string(index=False))
    print("\nPaired PR-AUC differences:\n" + comp.round(4).to_string(index=False))
    print("\nLogistic regression coefficients (standardized inputs), by |mean| across folds:\n"
          + summary.head(10).round(4).to_string())


if __name__ == "__main__":
    main()
