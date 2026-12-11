"""Deribit perpetual funding history (public/get_funding_rate_history), cached per currency.

Each record covers the hour ending at `timestamp` (ms, on the hour): interest_1h is the funding
accrued over that hour as a share of the position, index_price the index at the timestamp.
Convention (Deribit): a positive rate means longs pay shorts. For the inverse perpetual a long
of N USD pays N / index x interest_1h coin over the hour; the replay charges it minute by minute,
N_m / P_m x interest_1h / 60, using the position held at each minute (src/mm/engine.py).

The API returns at most 744 records per call (the last 744 in the window), so it is paged in
30-day windows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.collect.deribit_client import DeribitClient, RequestStats
from src.mm.data import DAY_MS, HOUR_MS, P4, ms

WINDOW_MS = 30 * DAY_MS


def fetch(ccy: str, t0: int, t1: int) -> pd.DataFrame:
    c, st = DeribitClient(min_interval_s=0.2), RequestStats()
    rows = []
    for a in range(t0, t1, WINDOW_MS):
        r, _ = c.get("get_funding_rate_history", st, instrument_name=f"{ccy}-PERPETUAL",
                     start_timestamp=a, end_timestamp=min(a + WINDOW_MS, t1))
        rows += r
    d = pd.DataFrame(rows).drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    return d.rename(columns={"timestamp": "t"})


def funding(ccy: str) -> pd.DataFrame:
    """Hourly funding records for the development period (plus one day either side), cached."""
    path = P4 / f"funding_{ccy}.parquet"
    if not path.exists():
        d = fetch(ccy, ms("2025-11-30"), ms("2026-11-02"))
        gaps = np.diff(d["t"].to_numpy())
        assert (gaps == HOUR_MS).all(), f"{ccy} funding history has gaps: {np.unique(gaps)}"
        d.to_parquet(path)
    return pd.read_parquet(path)


def hourly_rate(ccy: str) -> tuple[np.ndarray, np.ndarray]:
    """(hour-end times ms, interest_1h). The minute [m, m + 1 min) belongs to the hour ending at
    the first record timestamp > m."""
    d = funding(ccy)
    return d["t"].to_numpy(np.int64), d["interest_1h"].to_numpy(float)
