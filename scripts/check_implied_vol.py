"""Validate implied_vol_coin against Deribit's mark_iv on a day of option_quotes.

For every quote: solve sigma from mark_price (coin) with F = underlying_price, then compare with
mark_iv_pct. Since mark_price is Deribit's Black-76 price at mark_iv (verified 2026-12-08), the
difference measures our solver plus the known residual between mark_price and our pricer
(docs/data_notes.md, "Inverse option conversion"), not a model disagreement.

Usage, from the repo root:
    .venv\\Scripts\\python.exe -m scripts.check_implied_vol [--date 2026-12-09] [--no-save]

Assumptions: T ACT/365 from exchange_ts_ms to expiry; r_coin = 0 (Deribit interest_rate is 0.0);
|delta| is our forward delta at Deribit's mark_iv, r = 0. Error = ours - mark_iv, in vol points.
Writes results/implied_vol_check_<date>.csv unless --no-save. Read-only on the database.
"""
import argparse
import datetime as dt

import numpy as np
import pandas as pd

from scripts.check_inverse_conversion import MS_PER_YEAR, load
from src.db.connection import REPO_ROOT
from src.pricing import black76
from src.pricing.implied_vol import implied_vol_coin

DELTA_BUCKETS = [0.0, 0.05, 0.25, 0.75, 0.95, 1.0]


def run(day: dt.date) -> pd.DataFrame:
    df = load(day)
    df = df[df["mark_price"].notna() & df["mark_iv_pct"].notna()
            & df["underlying_price"].notna()].copy()
    df["T"] = (df["expiration_ts_ms"] - df["exchange_ts_ms"]) / MS_PER_YEAR
    is_call = (df["option_type"] == "call").to_numpy()
    F, K, T = df["underlying_price"].to_numpy(), df["strike"].to_numpy(), df["T"].to_numpy()

    res = implied_vol_coin(df["mark_price"].to_numpy(), F, K, T, is_call)
    df["iv"], df["reason"], df["method"], df["iters"] = res.sigma, res.reason, res.method, res.iterations
    df["err_vp"] = (df["iv"] - df["mark_iv_pct"] / 100.0) * 100.0
    df["abs_delta"] = np.abs(black76.delta(F, K, np.maximum(T, 0.0), df["mark_iv_pct"] / 100.0, is_call))
    df["delta_bucket"] = pd.cut(df["abs_delta"], DELTA_BUCKETS, include_lowest=True)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    def stats(g: pd.DataFrame, ccy: str, bucket: str) -> dict:
        ok = g[g["reason"] == "ok"]
        e = ok["err_vp"].abs()
        return {"ccy": ccy, "abs_delta": bucket, "n": len(g), "n_ok": len(ok),
                "med_abs_err_vp": e.median(), "p99_abs_err_vp": e.quantile(0.99),
                "max_abs_err_vp": e.max(), "med_signed_err_vp": ok["err_vp"].median(),
                "share_bisection": (ok["method"] == "bisection").mean(),
                "med_iters": ok["iters"].median()}

    rows = []
    for ccy, g in [("ALL", df)] + list(df.groupby("base_currency")):
        rows.append(stats(g, ccy, "all"))
        for b, gb in g.groupby("delta_bucket", observed=True):
            rows.append(stats(gb, ccy, f"{b.left:.2f}-{b.right:.2f}"))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--date", type=dt.date.fromisoformat,
                    default=dt.datetime.now(dt.timezone.utc).date(), help="UTC date, default today")
    ap.add_argument("--no-save", action="store_true", help="do not write the CSV to results/")
    args = ap.parse_args()

    df = run(args.date)
    print(f"{args.date} UTC: {len(df)} option quotes with mark_price and mark_iv")
    print("reason counts:", df["reason"].value_counts().to_dict())
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda x: f"{x:.3g}")
    table = summarize(df)
    print(table.to_string(index=False))

    worst = df[df["reason"] == "ok"].assign(a=lambda d: d["err_vp"].abs()).nlargest(5, "a")
    print("\nlargest errors:")
    print(worst[["instrument_name", "T", "mark_price", "mark_iv_pct", "iv", "err_vp",
                 "abs_delta"]].to_string(index=False))
    bad = df[df["reason"] != "ok"]
    if len(bad):
        print("\nnot ok, examples:")
        print(bad[["instrument_name", "T", "mark_price", "mark_iv_pct", "abs_delta",
                   "reason"]].head(8).to_string(index=False))

    if not args.no_save:
        out = REPO_ROOT / "results" / f"implied_vol_check_{args.date}.csv"
        table.to_csv(out, index=False, float_format="%.6g")
        print(f"\nsaved {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
