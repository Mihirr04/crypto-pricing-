"""Why is d_atm_iv_1h missing? Diagnosis on pre-holdout OTM orders only (the holdout must not
inform feature choices). Writes results/phase3_datm_missing_*.csv.

    .venv\\Scripts\\python.exe -m scripts.datm_missing

d_atm_iv_1h = ATM(t) - ATM(t - 1 h); ATM(x) = OLS of IV on k over the expiry's Phase 2 population
trades in [x - 1 h, x) with |k|/sqrt(T) <= 0.5, valid only with >= 2 trades on each side of k = 0
(src/features/vol_dataset.py). For each order the script recounts, at x = t and x = t - 1 h, the
band trades on each side, and classifies the first failing reason:
  no_pool_expiry   the expiry has no Phase 2 population trade at all
  young_expiry     the expiry's first pool trade is less than 2 h before t (fit at t - 1 h impossible)
  empty_hour       no band trade at all in the hour (at t or at t - 1 h)
  one_sided        band trades exist but fewer than 2 on one side of k = 0
  degenerate       counts suffice but the fit is singular (all trades at one k)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.db.connection import REPO_ROOT
from src.features import toxic_folds as tf
from src.features import vol_dataset as vd

H = 3_600_000


def side_counts(tq: np.ndarray, tp_lo: np.ndarray, tp_hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Band trades with k < 0 and k >= 0 in [x - 1 h, x) for each query x (pools sorted)."""
    c = lambda tp: np.searchsorted(tp, tq, "left") - np.searchsorted(tp, tq - vd.ATM_WINDOW_MS, "left")
    return c(tp_lo), c(tp_hi)


def classify(o: pd.DataFrame, pool: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (ccy, e), g in o.groupby(["currency", "expiry_ms"]):
        p = pool[(pool["currency"] == ccy) & (pool["expiry_ms"] == e)]
        t = g["t"].to_numpy(np.int64)
        r = pd.DataFrame({"idx": g.index, "reason": ""})
        if not len(p):
            r["reason"] = "no_pool_expiry"
            r["first_pool_age_h"] = np.nan
            for x in ("now", "then"):
                r[f"lo_{x}"] = r[f"hi_{x}"] = 0
            out.append(r)
            continue
        band = (p["k"].abs() / np.sqrt(p["T"]) <= vd.ATM_BAND).to_numpy()
        tp = p["t"].to_numpy(np.int64)
        lo, hi = np.sort(tp[band & (p["k"] < 0).to_numpy()]), np.sort(tp[band & (p["k"] >= 0).to_numpy()])
        r["first_pool_age_h"] = (t - tp.min()) / H
        r["lo_now"], r["hi_now"] = side_counts(t, lo, hi)
        r["lo_then"], r["hi_then"] = side_counts(t - H, lo, hi)
        out.append(r)
    r = pd.concat(out).set_index("idx").loc[o.index]
    miss = o["d_atm_iv_1h"].isna().to_numpy()
    reason = np.full(len(o), "", dtype=object)
    m = 2  # vd.ATM_MIN_EACH_SIDE
    reason[miss & r["reason"].eq("no_pool_expiry").to_numpy()] = "no_pool_expiry"
    young = miss & (reason == "") & (r["first_pool_age_h"].to_numpy() < 2)
    reason[young] = "young_expiry"
    tot_now = (r["lo_now"] + r["hi_now"]).to_numpy()
    tot_then = (r["lo_then"] + r["hi_then"]).to_numpy()
    reason[miss & (reason == "") & ((tot_now == 0) | (tot_then == 0))] = "empty_hour"
    short = (np.minimum(r["lo_now"], r["hi_now"]) < m) | (np.minimum(r["lo_then"], r["hi_then"]) < m)
    reason[miss & (reason == "") & short.to_numpy()] = "one_sided"
    reason[miss & (reason == "")] = "degenerate"
    r["miss_reason"] = reason
    r["now_ok"] = (np.minimum(r["lo_now"], r["hi_now"]) >= m).to_numpy()
    r["then_ok"] = (np.minimum(r["lo_then"], r["hi_then"]) >= m).to_numpy()
    return r


def main() -> None:
    res = REPO_ROOT / "results"
    o = pd.read_parquet(REPO_ROOT / "data" / "phase3" / "toxic_orders_otm.parquet")
    plan = tf.fold_plan(o["t"].to_numpy(np.int64))
    ho = tf.holdout_fold(plan)
    o = o[o["t"] < ho.cutoff].reset_index(drop=True)            # pre-holdout only
    pool = pd.read_parquet(REPO_ROOT / "data" / "phase2" / "vol_dataset.parquet",
                           columns=["currency", "expiry_ms", "t", "k", "T", "iv"])
    pool = pool[pool["t"] < ho.cutoff]
    r = classify(o, pool)
    o = o.join(r[["miss_reason", "first_pool_age_h", "now_ok", "then_ok", "lo_now", "hi_now"]])
    o["missing"] = o["d_atm_iv_1h"].isna()
    mb, tb = tf.cell_keys(o["k"].to_numpy(), o["T"].to_numpy())
    o["t_bucket"] = tb
    o["hour_utc"] = pd.to_datetime(o["t"], unit="ms", utc=True).dt.hour
    o["month"] = pd.to_datetime(o["t"], unit="ms", utc=True).dt.strftime("%Y-%m")
    o["day"] = pd.to_datetime(o["t"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")

    # Fold labels (60 s) for test rows of usable folds: the labels the model will use.
    trades = tf.load_trades_for_tables()
    o["toxic_fold_60s"] = np.nan
    for f in tf.walk_forward_folds(plan):
        te = f.test_mask(o["t"].to_numpy(np.int64))
        tab = tf.halfspread_table(trades, f.cutoff)
        lab = tf.fold_labels(o.loc[te], tab)
        if np.isfinite(lab["half_spread_coin"].to_numpy()[o.loc[te, "markout_60s"].notna().to_numpy()]).mean() < tf.MIN_LABEL_COVERAGE:
            continue                                               # unusable fold
        o.loc[te, "toxic_fold_60s"] = lab["toxic_60s"].to_numpy()

    reasons = o.loc[o["missing"], "miss_reason"].value_counts(normalize=True).rename("share_of_missing")
    reasons = pd.concat([reasons, o.loc[o["missing"], "miss_reason"].value_counts().rename("orders")], axis=1)
    by = lambda col: o.groupby(["currency", col])["missing"].agg(["mean", "size"]).rename(columns={"mean": "missing_share"})
    tables = {"by_tbucket": by("t_bucket"), "by_month": by("month"), "by_hour": by("hour_utc")}
    daily = o.groupby("day")["missing"].mean()
    age = pd.cut(o["first_pool_age_h"], [-np.inf, 2, 24, 24 * 7, np.inf]).astype(str).rename("expiry_age_h")
    tables["by_expiry_age"] = o.groupby(["currency", age], observed=True)["missing"].agg(["mean", "size"])
    lab = o[o["toxic_fold_60s"].notna()]
    tox = lab.groupby("missing")["toxic_fold_60s"].agg(["mean", "size"]).rename(columns={"mean": "toxic_rate_60s"})
    tox_strat = lab.groupby(["currency", "t_bucket", "missing"])["toxic_fold_60s"].mean().unstack("missing")
    tox_strat.columns = ["toxic_present", "toxic_missing"]
    tox_strat["diff_missing_minus_present"] = tox_strat["toxic_missing"] - tox_strat["toxic_present"]
    tox_strat["n"] = lab.groupby(["currency", "t_bucket"]).size()
    tox_strat["missing_share"] = lab.groupby(["currency", "t_bucket"])["missing"].mean()
    # Reweight the missing rows to the present rows' cell mix (currency x t_bucket) for one number.
    w = tox_strat["n"] * (1 - tox_strat["missing_share"])
    adj = np.average(tox_strat["diff_missing_minus_present"].fillna(0), weights=w)

    reasons.to_csv(res / "phase3_datm_missing_reasons.csv")
    pd.concat(tables, names=["table"]).to_csv(res / "phase3_datm_missing_breakdown.csv")
    tox.to_csv(res / "phase3_datm_missing_toxic.csv")
    tox_strat.to_csv(res / "phase3_datm_missing_toxic_by_cell.csv")
    pd.set_option("display.width", 200)
    print(f"pre-holdout OTM orders: {len(o)}, missing share {o['missing'].mean():.4f}")
    print("\nReasons:\n" + reasons.to_string())
    print("\nFit at t ok / at t-1h ok among missing:\n" + o[o["missing"]].groupby(["now_ok", "then_ok"]).size().to_string())
    for k, v in tables.items():
        print(f"\n{k}:\n" + v.round(4).to_string())
    print(f"\ndays with 100% missing: {(daily == 1).sum()} of {len(daily)}; daily missing p5/p50/p95: "
          f"{daily.quantile([.05, .5, .95]).round(3).tolist()}")
    print("\nToxic 60 s (fold labels, usable test folds):\n" + tox.to_string())
    print("\nBy currency x T bucket:\n" + tox_strat.round(4).to_string())
    print(f"\nCell-mix adjusted difference (missing - present): {adj:.4f}")


if __name__ == "__main__":
    main()
