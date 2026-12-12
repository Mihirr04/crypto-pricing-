"""Phase 2 models vs Deribit's strictly-prior mark IV as predictors of trade IV (evaluation only).

    .venv\\Scripts\\python.exe -m scripts.phase2_vs_mark

Rows: the Phase 2 step 3 test rows (13 monthly walk-forward test months, 2025-12 to 2026-12-09,
the 2,551,029 common rows where every Phase 2 model has a prediction), restricted to trades that
also have a Deribit mark of the same (currency, expiry, strike) strictly before the trade and at
most 1 hour old. No model is refitted: predictions are the saved step 3 units.

Predictors of the trade's IV y (our Black-76 IV from the trade price, decimal):
- trailing_smile: Phase 2 trailing smile (the step 2 bar);
- smile_mlp: mean of the 3 seed predictions (side-specific: the MLP sees the taker direction);
- smile_mlp_guard: the same with the smile where the Phase 2 guard fires (guard designed after
  seeing December 2026, so its numbers are not out of sample);
- mark_prior: Deribit mark IV of the latest same-strike trade with t' < t, t - t' <= 1 h
  (src.mm.data.prior_mark, the Phase 4 mark strategy's fair value), at the trade's own F and T.
Reference, not a predictor: mark_at_t, the mark IV in the trade's own record (known at t, not
before it). It shows how much of the mark's error is staleness and how much is the spread
between where trades print and the mark.

Error e = prediction - y in vol points. MAE, median |e|, bias, coin MAE (Black-76 at the
predicted IV vs the trade price). Paired gain of model m over mark_prior: d_i = |e_mark| - |e_m|
(positive = model better), mean with a standard error clustered by UTC day (trades on the same
day share market moves, so they are not independent).
Writes results/phase2_vs_mark_{overall,by_month,by_moneyness,by_currency,by_age,by_side}.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.mm_iter2 import mark_iv_table
from src.db.connection import REPO_ROOT
from src.mm import data as md
from src.models import evaluation as ev
from src.models import step3 as s3
from src.models import vol_models as vm
from src.pricing.implied_vol import implied_vol_coin

RES = REPO_ROOT / "results"
PREDICTORS = ("trailing_smile", "smile_mlp", "smile_mlp_guard", "mark_prior")
AGE_EDGES_MIN = [0, 1, 5, 15, 60.001]


def load() -> pd.DataFrame:
    """Phase 2 test rows with every predictor, original parquet row order."""
    cols = ev.EVAL_COLS + ["expiry_ms", "direction_sign"]
    df = pd.read_parquet(s3.DATA, columns=list(dict.fromkeys(cols)))
    cache = s3.load_cache(next(s3.STEP3_DIR.glob("cache_*")))
    fs = s3.folds(cache["t"])
    run_dir = s3.STEP3_DIR / "runs" / s3.run_key(s3.DATA, None)
    abl_dir = s3.STEP3_DIR / "runs" / s3.run_key(s3.DATA, None, vm.ablation_signature())
    dirs = {m.name: run_dir for m in vm.all_models()}
    dirs.update({m.name: abl_dir for m in vm.ablation_models()})
    preds = s3.assemble(cache, fs, dirs)
    mlp = [n for n in dirs if n.startswith("smile_mlp_s")]
    gp, _ = s3.guarded(cache, fs, preds, mlp)
    preds.update(gp)
    # Phase 2 common rows: test month, target and every Phase 2 model present.
    order = np.asarray(cache["order"])
    test = np.zeros(len(df), bool)
    month = np.full(len(df), "", object)
    for f in fs:
        test[order[f.lo:f.hi]] = True
        month[order[f.lo:f.hi]] = f.month
    common = test & np.isfinite(df["iv"].to_numpy()) & np.isfinite(df["baseline_atm_iv"].to_numpy()) \
        & np.isfinite(df["smile_iv"].to_numpy())
    for p in preds.values():
        common &= np.isfinite(p)
    print(f"Phase 2 common test rows: {common.sum():,}")
    df["month"] = month
    df["smile_mlp"] = np.mean([preds[n] for n in mlp], axis=0)
    df["smile_mlp_guard"] = np.mean([gp[n] for n in gp], axis=0)
    df["trailing_smile"] = df["smile_iv"]
    df = df[common].reset_index(drop=True)
    # Mark at t: the trade's own Deribit mark price, solved with the trade's F, K, T (as mark_iv_table).
    mk = pd.read_parquet(REPO_ROOT / "data" / "phase3" / "trade_mark_price.parquet")
    mp = df[["trade_id"]].merge(mk, on="trade_id", how="left")["mark_price"].to_numpy(float)
    ok = np.isfinite(mp)
    df["mark_at_t"] = np.nan
    res = implied_vol_coin(mp[ok], df["F"].to_numpy()[ok], df["K"].to_numpy()[ok], df["T"].to_numpy()[ok],
                           df["is_call"].to_numpy()[ok])
    df.loc[ok, "mark_at_t"] = np.asarray(res.sigma, float)
    pm = md.prior_mark(df, mark_iv_table())
    df["mark_prior"] = pm["mark_iv_prior"].to_numpy()
    df["mark_age_min"] = np.where(pm["mark_t_prior"] >= 0, (df["t"] - pm["mark_t_prior"]) / 60_000, np.nan)
    return df


def clustered_mean_se(d: np.ndarray, day: np.ndarray) -> tuple[float, float]:
    """Mean of d and its SE clustered by day: Var = G / (G - 1) sum_g (S_g - mean n_g)^2 / N^2."""
    n, mu = len(d), float(d.mean())
    g = pd.DataFrame({"r": d - mu, "day": day}).groupby("day")["r"].sum().to_numpy()
    G = len(g)
    return mu, float(np.sqrt(G / (G - 1) * np.sum(g ** 2)) / n) if G > 1 else np.nan


def table(df: pd.DataFrame, by: str | None) -> pd.DataFrame:
    names = PREDICTORS + ("mark_at_t",)
    err = {n: (df[n].to_numpy() - df["iv"].to_numpy()) * 100 for n in names}
    coin = {n: np.abs(ev.price_errors(df, df[n].to_numpy())[0]) for n in names}
    day = (df["t"].to_numpy() // md.DAY_MS)
    keys = df[by].astype(str).to_numpy() if by else np.full(len(df), "all", object)
    rows = []
    for key in pd.unique(keys):
        s = keys == key
        r = {by or "group": key, "n": int(s.sum())}
        for n in names:
            e = err[n][s]
            r[f"mae_{n}"], r[f"medae_{n}"] = np.abs(e).mean(), np.median(np.abs(e))
            r[f"bias_{n}"], r[f"mae_coin_{n}"] = e.mean(), coin[n][s].mean()
        for n in ("trailing_smile", "smile_mlp", "smile_mlp_guard"):
            mu, se = clustered_mean_se(np.abs(err["mark_prior"][s]) - np.abs(err[n][s]), day[s])
            r[f"gain_{n}_vs_mark"], r[f"se_{n}_vs_mark"] = mu, se
        rows.append(r)
    out = pd.DataFrame(rows)
    return out.sort_values(by) if by else out


def main() -> None:
    df = load()
    has = np.isfinite(df["mark_prior"].to_numpy()) & np.isfinite(df["mark_at_t"].to_numpy())
    cov = df.assign(has=has).groupby("currency")["has"].agg(["size", "mean"])
    print("share of Phase 2 test rows with a prior mark (<= 1 h) and a mark at t:\n", cov.round(3))
    d = df[has].reset_index(drop=True)
    d["m_bucket"] = pd.cut(d["k"] / np.sqrt(d["T"]), ev.MONEYNESS_EDGES).astype(str)
    d["age_bucket"] = pd.cut(d["mark_age_min"], AGE_EDGES_MIN, right=False).astype(str)
    d["side"] = np.where(d["direction_sign"] > 0, "taker buy", "taker sell")
    for by, name in ((None, "overall"), ("month", "by_month"), ("m_bucket", "by_moneyness"),
                     ("currency", "by_currency"), ("age_bucket", "by_age"), ("side", "by_side")):
        t = table(d, by)
        t.to_csv(RES / f"phase2_vs_mark_{name}.csv", index=False, float_format="%.6g")
        show = [c for c in t.columns if c.startswith(("mae_", "medae_", "gain_", "se_")) and "coin" not in c
                and "guard" not in c] + ["n"]
        print(f"\n== {name} ==")
        print(t[[t.columns[0]] + show].round(3).to_string(index=False))
    print(f"\nmark age (min): median {d['mark_age_min'].median():.2f}, p90 {d['mark_age_min'].quantile(0.9):.1f}")


if __name__ == "__main__":
    main()
