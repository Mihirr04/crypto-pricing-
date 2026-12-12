"""Export cleaned quote snapshots for the dashboard (run once; the dashboard never reads the database).

    .venv\\Scripts\\python.exe -m src.dashboard.export

For each UTC day from the first collector day to 2026-12-09, load the ok collector runs, clean
them with the Phase 1 filters (src.clean.filters.clean_quotes) and keep the "full" snapshots
(cleaned rows >= 90% of the currency's median per run, as scripts/plot_vol_surface.py). Writes
data/dashboard/surface_snapshots.parquet: one row per clean OTM quote with currency, run_id,
snapshot_ts (UTC), expiry, T (years, ACT/365), log_moneyness k = ln(K/F), mid_iv (decimal),
delta, option_type.

Cutoff: nothing at or after 2026-12-10 00:00 UTC is read, so the Phase 4 final test window
(from 2026-12-11) stays untouched.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd

from src.clean.filters import clean_quotes, load_day
from src.db.connection import REPO_ROOT

FIRST_DAY = dt.date(2026, 11, 28)
CUTOFF = pd.Timestamp("2026-12-10", tz="UTC")     # exclusive; final test window starts after it
FULL_SHARE = 0.9
OUT = REPO_ROOT / "data" / "dashboard" / "surface_snapshots.parquet"
COLS = ["currency", "run_id", "snapshot_ts", "expiry", "T", "log_moneyness", "mid_iv", "delta", "option_type"]


def full_snapshots(clean: pd.DataFrame) -> pd.DataFrame:
    """Keep runs whose cleaned row count is >= FULL_SHARE x the currency's median per run."""
    out = []
    for _, g in clean.groupby("currency"):
        sizes = g.groupby("run_id").size()
        out.append(g[g["run_id"].isin(sizes[sizes >= FULL_SHARE * sizes.median()].index)])
    return pd.concat(out, ignore_index=True) if out else clean.iloc[:0]


def main() -> None:
    parts = []
    day = FIRST_DAY
    while pd.Timestamp(day, tz="UTC") < CUTOFF:
        raw = load_day(day)
        if len(raw):
            clean, _ = clean_quotes(raw)
            if len(clean):
                clean = clean.copy()
                clean["snapshot_ts"] = clean.groupby("run_id")["exchange_ts"].transform("max")
                parts.append(full_snapshots(clean)[COLS])
        print(f"{day}: {sum(len(p) for p in parts):,} rows so far", flush=True)
        day += dt.timedelta(days=1)
    df = pd.concat(parts, ignore_index=True)
    df["snapshot_ts"] = pd.to_datetime(df["snapshot_ts"], utc=True)
    assert (df["snapshot_ts"] < CUTOFF).all(), "snapshot inside the final test window"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT)
    print(f"wrote {OUT}: {len(df):,} rows, {df['run_id'].nunique()} snapshots")


if __name__ == "__main__":
    main()
