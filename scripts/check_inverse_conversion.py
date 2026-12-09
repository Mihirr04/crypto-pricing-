"""Test which USD-to-coin divisor reproduces Deribit's option mark_price.

Deribit options are inverse: quoted and settled in the coin. Hypothesis to test:
    mark_price [coin] = Black76_USD(F, K, T, mark_iv) / divisor
with F = underlying_price (the forward for that expiry). Two candidate divisors:
    (a) underlying_price  (the forward F)
    (b) index_price       (spot index)
For each quote today (UTC) we price at Deribit's own mark_iv, divide by each candidate, and compare
with mark_price. The divisor with near-zero error is Deribit's convention.

Result (2026-12-08, accepted): the divisor is underlying_price. This is also the arbitrage-free coin
price when the coin's own rate is ~0: V_coin = e^(-r_coin T) * B76_undiscounted(F) / F
(derivation in docs/data_notes.md, "Inverse option conversion").

Usage, from the repo root:
    .venv\\Scripts\\python.exe -m scripts.check_inverse_conversion [--date 2026-12-08] [--no-save]

Writes the summary table to results/inverse_conversion_<date>.csv unless --no-save.

Assumptions:
- T = (expiration_ts_ms - exchange_ts_ms) / (365 * 86400 * 1000), ACT/365, observation time is
  Deribit's exchange timestamp for the row.
- r = the row's interest_rate (Deribit's rate in its IV calc; 0.0 in all data seen so far),
  NULL treated as 0.
- sigma = mark_iv_pct / 100.
- Rows with mark_price <= 0, NULL mark_iv or NULL underlying_price are dropped and counted.

Error metrics, per currency and divisor:
- abs error in coin: |model_coin - mark_price|. Since one contract is 1 coin, 1e-4 coin = 1 bp of
  underlying notional.
- bps of mark: |model_coin - mark_price| / mark_price * 1e4. Explodes for far-OTM options with tiny
  marks, so medians are reported, plus the same for marks >= 0.001 coin.
Read-only on the database.
"""
import argparse
import datetime as dt

import numpy as np
import pandas as pd

from src.db.connection import REPO_ROOT, connect
from src.pricing import black76

MS_PER_YEAR = 365 * 86400 * 1000  # ACT/365
MIN_MARK_FOR_FILTERED = 0.001     # coin; subset that excludes near-zero far-OTM marks

QUERY = """
SELECT i.base_currency, i.instrument_name, i.option_type, i.strike, i.expiration_ts_ms,
       q.exchange_ts_ms, q.mark_price, q.mark_iv_pct, q.underlying_price, q.underlying_index,
       q.index_price, q.interest_rate
FROM option_quotes q
JOIN instruments i USING (instrument_id)
WHERE q.recv_ts_ms >= %(t0)s AND q.recv_ts_ms < %(t1)s
"""


def load(day: dt.date) -> pd.DataFrame:
    t0 = int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc).timestamp() * 1000)
    t1 = t0 + 86400 * 1000
    with connect() as conn, conn.cursor() as cur:
        cur.execute(QUERY, {"t0": t0, "t1": t1})
        cols = [d.name for d in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)


def add_model_prices(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["T"] = (df["expiration_ts_ms"] - df["exchange_ts_ms"]) / MS_PER_YEAR
    df["sigma"] = df["mark_iv_pct"] / 100.0
    df["r"] = df["interest_rate"].fillna(0.0)
    df["usd"] = black76.price(df["underlying_price"].to_numpy(), df["strike"].to_numpy(),
                              df["T"].to_numpy(), df["sigma"].to_numpy(),
                              (df["option_type"] == "call").to_numpy(), df["r"].to_numpy())
    for name, col in (("fwd", "underlying_price"), ("index", "index_price")):
        model = df["usd"] / df[col]
        df[f"err_coin_{name}"] = (model - df["mark_price"]).abs()
        df[f"err_bps_{name}"] = df[f"err_coin_{name}"] / df["mark_price"] * 1e4
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ccy, g in df.groupby("base_currency"):
        big = g[g["mark_price"] >= MIN_MARK_FOR_FILTERED]
        for name, label in (("fwd", "underlying_price"), ("index", "index_price")):
            rows.append({
                "ccy": ccy, "divisor": label, "n": len(g),
                "med_err_coin": g[f"err_coin_{name}"].median(),
                "p99_err_coin": g[f"err_coin_{name}"].quantile(0.99),
                "med_err_bps_of_mark": g[f"err_bps_{name}"].median(),
                f"n_mark>={MIN_MARK_FOR_FILTERED}": len(big),
                "med_err_bps_of_mark_filtered": big[f"err_bps_{name}"].median(),
            })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--date", type=dt.date.fromisoformat,
                    default=dt.datetime.now(dt.timezone.utc).date(), help="UTC date, default today")
    ap.add_argument("--no-save", action="store_true", help="do not write the CSV to results/")
    args = ap.parse_args()

    raw = load(args.date)
    print(f"{args.date} UTC: {len(raw)} option quote rows")
    bad = (raw["mark_price"].isna() | (raw["mark_price"] <= 0) | raw["mark_iv_pct"].isna()
           | raw["underlying_price"].isna() | raw["index_price"].isna())
    print(f"dropped {int(bad.sum())} rows with mark_price <= 0 or missing mark_iv / prices")
    print("interest_rate values:", sorted(raw["interest_rate"].dropna().unique().tolist()))
    df = add_model_prices(raw[~bad])

    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda x: f"{x:.3g}")
    table = summarize(df)
    print(table.to_string(index=False))
    if not args.no_save:
        out = REPO_ROOT / "results" / f"inverse_conversion_{args.date}.csv"
        table.to_csv(out, index=False, float_format="%.6g")
        print(f"saved {out.relative_to(REPO_ROOT)}")

    # Sanity context: how far apart are the two divisors?
    gap_bps = (df["underlying_price"] / df["index_price"] - 1) * 1e4
    print(f"\nF / index - 1 in bps: median {gap_bps.median():.1f}, "
          f"min {gap_bps.min():.1f}, max {gap_bps.max():.1f}")


if __name__ == "__main__":
    main()
