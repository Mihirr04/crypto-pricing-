"""Option quote cleaning: one snapshot (collector run) of option_quotes -> clean OTM table with IVs.

Usage, from the repo root (prints the filter waterfall per currency, saves it to results/):
    .venv\\Scripts\\python.exe -m src.clean.filters [--date 2026-12-09] [--no-save]

Thresholds are fixed in the config block below, chosen before running on data; each one is
recorded with its reason in docs/data_notes.md ("Quote cleaning filters").

Units: bid/ask/mid in coin per contract (Deribit quote); F, K in USD; T in years ACT/365;
IVs decimal. Greeks are Black-76 USD Greeks of the USD price F * V_coin (forward delta, gamma per
USD, vega per vol point, theta per calendar day). Assumption: r_coin = 0, so the coin price is
undiscounted Black-76 / F (verified conversion, docs/data_notes.md).
"""
from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
import pandas as pd

from src.pricing import black76
from src.pricing.implied_vol import implied_vol_coin

# ---- Config: fixed before looking at the data. Reasons in docs/data_notes.md. ----
MAX_REL_SPREAD = 0.5          # (ask - bid) / mid; 0.5 means bid >= 0.6 * ask
MIN_T_DAYS = 1.0              # calendar days to expiry, ACT/365
MONEYNESS_BAND = 1.5          # max |ln(K/F)|, or max |ln(K/F)| / sqrt(T) if scaled
MONEYNESS_SCALE_SQRT_T = True # scale the band by sqrt(T in years)
PARITY_TOL_MULT = 1.0         # max |(C-P) - D(F-K)| as a multiple of (spread_C + spread_P) / 2
R_COIN = 0.0                  # coin interest rate; Deribit's interest_rate is 0.0
MS_PER_YEAR = 365 * 86400 * 1000

FILTER_ORDER = ["quotes_valid", "min_expiry", "otm", "moneyness", "rel_spread", "parity", "iv_ok"]

QUERY = """
SELECT q.run_id, i.base_currency AS currency, i.instrument_name, i.option_type, i.strike,
       i.expiration_ts_ms, q.exchange_ts_ms, q.bid_price, q.ask_price, q.mark_price, q.mark_iv_pct,
       q.underlying_price, q.underlying_index, q.index_price
FROM option_quotes q
JOIN instruments i USING (instrument_id)
JOIN collector_runs r USING (run_id)
WHERE r.status = 'ok' AND q.recv_ts_ms >= %(t0)s AND q.recv_ts_ms < %(t1)s
"""


def load_day(day: dt.date) -> pd.DataFrame:
    """All option_quotes rows from ok runs received on a UTC day (many snapshots)."""
    from src.db.connection import connect
    t0 = int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc).timestamp() * 1000)
    with connect() as conn, conn.cursor() as cur:
        cur.execute(QUERY, {"t0": t0, "t1": t0 + 86400 * 1000})
        return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])


def add_basics(df: pd.DataFrame) -> pd.DataFrame:
    """Add F, K, T (years), is_call, mid and log-moneyness k = ln(K/F)."""
    df = df.copy()
    df["F"] = df["underlying_price"].astype(float)
    df["K"] = df["strike"].astype(float)
    df["T"] = (df["expiration_ts_ms"] - df["exchange_ts_ms"]) / MS_PER_YEAR
    df["is_call"] = df["option_type"] == "call"
    df["mid"] = 0.5 * (df["bid_price"] + df["ask_price"])
    df["log_moneyness"] = np.log(df["K"] / df["F"])
    return df


# ---- Filters: each returns a boolean Series, True = row passes. ----

def f_quotes_valid(df: pd.DataFrame) -> pd.Series:
    """Two-sided market: bid and ask present, bid > 0, bid < ask (a crossed or locked book is stale)."""
    bid, ask = df["bid_price"], df["ask_price"]
    return (bid.notna() & ask.notna() & (bid > 0) & (bid < ask)).fillna(False)


def f_min_expiry(df: pd.DataFrame, min_days: float = MIN_T_DAYS) -> pd.Series:
    """T >= min_days / 365."""
    return df["T"] >= min_days / 365.0


def f_otm(df: pd.DataFrame) -> pd.Series:
    """OTM side only: puts with K < F, calls with K >= F (ATM goes to the call)."""
    return np.where(df["is_call"], df["K"] >= df["F"], df["K"] < df["F"])


def f_moneyness(df: pd.DataFrame, band: float = MONEYNESS_BAND,
                scale_sqrt_t: bool = MONEYNESS_SCALE_SQRT_T) -> pd.Series:
    """|ln(K/F)| <= band, or |ln(K/F)| / sqrt(T) <= band if scaled.

    Math: scaled moneyness ln(K/F) / sqrt(T) is the number of standard deviations to the strike
    per unit of vol, so one band works across expiries (sd of ln F_T is sigma sqrt T).
    """
    k = df["log_moneyness"].abs()
    if scale_sqrt_t:
        k = k / np.sqrt(df["T"].clip(lower=1e-12))
    return k <= band


def f_rel_spread(df: pd.DataFrame, max_rel: float = MAX_REL_SPREAD) -> pd.Series:
    """(ask - bid) / mid <= max_rel."""
    return ((df["ask_price"] - df["bid_price"]) / df["mid"] <= max_rel).fillna(False)


def f_parity(df: pd.DataFrame, tol_mult: float = PARITY_TOL_MULT, r_coin: float = R_COIN) -> pd.Series:
    """Put-call parity at the mids, for strikes where both call and put have valid two-sided quotes.

    Math (coin units, verified conversion V_coin = e^(-r_coin T) B76(F) / F):
        C - P = D (F - K) / F with D = e^(-r_coin T).
    Mid deviation dev = (C_mid - P_mid) - D (F - K) / F. |dev| > (spread_C + spread_P) / 2 is
    equivalent to C_bid - P_ask > D(F-K)/F or C_ask - P_bid < D(F-K)/F, i.e. a parity arbitrage
    executable at the quotes (before fees and the future's own spread). Such a pair is stale, and
    both of its rows fail. Rows without a valid counterpart pass (cannot be checked).
    Needs the full snapshot including ITM rows, so it is computed before the OTM filter drops them.
    """
    valid = f_quotes_valid(df)
    key = ["run_id", "expiration_ts_ms", "K"]
    cols = key + ["mid", "bid_price", "ask_price", "F", "T"]
    calls = df.loc[valid & df["is_call"], cols]
    puts = df.loc[valid & ~df["is_call"], cols]
    pairs = calls.merge(puts, on=key, suffixes=("_c", "_p"))
    F = 0.5 * (pairs["F_c"] + pairs["F_p"])
    D = np.exp(-r_coin * pairs["T_c"])
    dev = (pairs["mid_c"] - pairs["mid_p"]) - D * (F - pairs["K"]) / F
    tol = tol_mult * 0.5 * ((pairs["ask_price_c"] - pairs["bid_price_c"])
                            + (pairs["ask_price_p"] - pairs["bid_price_p"]))
    bad_keys = pairs.loc[dev.abs() > tol, key]
    bad = df[key].merge(bad_keys.assign(_bad=True), on=key, how="left")["_bad"].fillna(False)
    return pd.Series(~bad.to_numpy(dtype=bool), index=df.index)


# ---- Pipeline ----

def clean_quotes(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply all filters in FILTER_ORDER to one or more snapshots.

    Returns (clean, waterfall). clean has one row per surviving OTM option with F, K, T,
    log_moneyness, bid/ask/mid (coin), bid_iv/ask_iv/mid_iv (decimal; bid/ask IV may be NaN, e.g.
    a bid below intrinsic) and Greeks at mid_iv. waterfall has, per currency, rows in, rows removed
    by each filter in order (each counts only rows still alive at that step), and rows out.
    """
    df = add_basics(raw)
    parity_ok = f_parity(df)  # needs ITM counterparts, so computed on the full snapshot

    alive = pd.Series(True, index=df.index)
    removed: dict[str, pd.Series] = {}
    masks = {
        "quotes_valid": lambda d: f_quotes_valid(d),
        "min_expiry": lambda d: f_min_expiry(d),
        "otm": lambda d: pd.Series(f_otm(d), index=d.index),
        "moneyness": lambda d: f_moneyness(d),
        "rel_spread": lambda d: f_rel_spread(d),
        "parity": lambda d: parity_ok,
    }
    for name in FILTER_ORDER[:-1]:
        passed = masks[name](df).astype(bool)
        removed[name] = alive & ~passed
        alive &= passed

    # iv_ok: solve only for survivors (the solver is the expensive step).
    out = df[alive].copy()
    iv_args = (out["F"].to_numpy(), out["K"].to_numpy(), out["T"].to_numpy(), out["is_call"].to_numpy())
    mid_res = implied_vol_coin(out["mid"].to_numpy(), *iv_args, r_coin=R_COIN)
    out["mid_iv"], out["iv_reason"] = mid_res.sigma, mid_res.reason
    out["bid_iv"] = implied_vol_coin(out["bid_price"].to_numpy(), *iv_args, r_coin=R_COIN).sigma
    out["ask_iv"] = implied_vol_coin(out["ask_price"].to_numpy(), *iv_args, r_coin=R_COIN).sigma
    iv_ok = pd.Series(False, index=df.index)
    iv_ok[out.index] = out["iv_reason"] == "ok"
    removed["iv_ok"] = alive & ~iv_ok
    alive &= iv_ok
    out = out[out["iv_reason"] == "ok"]

    F, K, T, s, c = (out[x].to_numpy() for x in ("F", "K", "T", "mid_iv", "is_call"))
    out["delta"] = black76.delta(F, K, T, s, c, R_COIN)
    out["gamma"] = black76.gamma(F, K, T, s, R_COIN)
    out["vega_per_volpt"] = black76.vega(F, K, T, s, R_COIN, per_vol_point=True)
    out["theta_per_day"] = black76.theta(F, K, T, s, c, R_COIN, per_day=True)
    out["exchange_ts"] = pd.to_datetime(out["exchange_ts_ms"], unit="ms", utc=True)
    out["expiry"] = pd.to_datetime(out["expiration_ts_ms"], unit="ms", utc=True)
    clean = out[["run_id", "currency", "instrument_name", "option_type", "exchange_ts", "expiry",
                 "F", "K", "T", "log_moneyness", "bid_price", "ask_price", "mid", "bid_iv",
                 "ask_iv", "mid_iv", "mark_iv_pct", "delta", "gamma", "vega_per_volpt",
                 "theta_per_day"]].rename(columns={"bid_price": "bid", "ask_price": "ask"})

    wf = []
    for ccy, idx in df.groupby("currency").groups.items():
        row = {"currency": ccy, "rows_in": len(idx)}
        row.update({f"removed_{k}": int(v[idx].sum()) for k, v in removed.items()})
        row["rows_out"] = int(alive[idx].sum())
        wf.append(row)
    return clean.reset_index(drop=True), pd.DataFrame(wf)


def clean_snapshot(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """clean_quotes for a single collector run (one currency at one time)."""
    if raw["run_id"].nunique() != 1:
        raise ValueError("clean_snapshot expects exactly one run_id")
    return clean_quotes(raw)


def main() -> None:
    from src.db.connection import REPO_ROOT
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--date", type=dt.date.fromisoformat,
                    default=dt.datetime.now(dt.timezone.utc).date(), help="UTC date, default today")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    raw = load_day(args.date)
    clean, wf = clean_quotes(raw)
    print(f"{args.date} UTC: {raw['run_id'].nunique()} snapshots, {len(raw)} rows")
    print(wf.set_index("currency").T.to_string())
    print("\nclean rows per snapshot (median):", clean.groupby("run_id").size().median())
    err = (clean["mid_iv"] * 100 - clean["mark_iv_pct"])
    print(f"mid IV - mark IV (vol pts): median {err.median():.3f}, "
          f"median abs {err.abs().median():.3f}, p99 abs {err.abs().quantile(0.99):.3f}")
    if not args.no_save:
        out = REPO_ROOT / "results" / f"clean_waterfall_{args.date}.csv"
        wf.to_csv(out, index=False)
        print(f"saved {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
