"""Forward F_T(t) for an option expiry at any time t, from 1-second futures and perpetual bars.

Construction (docs/data_notes.md, decision 1; SYN rule decided 2026-12-09, docs/phase2_dataset.md):
- Price "at t" of an instrument = last_price of its bar with the largest last_trade_ts_ms <= t.
  A bar whose last trade is after t is never used, even if the bar started before t (no lookahead
  inside the second).
- Listed dated future i: log-basis b_i(t) = ln(F_i(t0) / perp(t0)), t0 = time of its last trade
  at or before t. Usable if t0 >= t - MAX_BASIS_AGE_MS and the future has not expired.
- Anchor at tau = 0: b_0(t) = ln(index(t) / perp(t)); at expiry the forward equals the index.
- Expiry T with time to expiry tau: b(tau) linear in tau between the nearest usable points with
  tau_i <= tau and tau_j >= tau (an expiry with its own usable future hits its point exactly);
  beyond the longest usable future, the last segment extended linearly (constant carry rate).
  F_T(t) = perp(t) * exp(b(tau)).
  (Flat extrapolation was tried first and missed Deribit's F by a median 120 to 146 bps on the
  live quotes, so it was replaced; docs/phase2_dataset.md.)
Units: prices USD per coin, times ms UTC, tau in years ACT/365.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MS_PER_YEAR = 365 * 86_400_000
MAX_BASIS_AGE_MS = 3_600_000  # a dated future's last trade must be at most 1 h old to give a basis


def asof(ts_sorted: np.ndarray, values: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Value and timestamp of the last observation with ts <= t (NaN / -1 if none).

    ts_sorted must be non-decreasing (bars sorted by last_trade_ts_ms).
    """
    t = np.asarray(t, dtype=np.int64)
    idx = np.searchsorted(ts_sorted, t, side="right") - 1
    ok = idx >= 0
    safe = np.where(ok, idx, 0)
    val = np.where(ok, values[safe] if len(values) else np.nan, np.nan)
    ts = np.where(ok, ts_sorted[safe] if len(ts_sorted) else -1, -1)
    return val.astype(float), ts.astype(np.int64)


def bar_series(bars: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(last_trade_ts_ms, last_price) arrays sorted by last_trade_ts_ms, for asof()."""
    b = bars.sort_values(["last_trade_ts_ms", "bar_start_ms"])
    return b["last_trade_ts_ms"].to_numpy(np.int64), b["last_price"].to_numpy(float)


def forward(t: np.ndarray, expiry_ms: np.ndarray, index_px: np.ndarray,
            perp: tuple[np.ndarray, np.ndarray],
            futures: dict[int, tuple[np.ndarray, np.ndarray]],
            max_age_ms: int = MAX_BASIS_AGE_MS) -> pd.DataFrame:
    """Forward for each (t, expiry) row. futures maps expiry_ms -> bar_series of that dated future.

    Returns columns F, perp, perp_age_ms, method ('own', 'interp', 'extrap', 'anchor', 'none'),
    basis_age_ms (age of the oldest future price used; NaN for 'anchor').
    'own': its own future is usable. 'interp': between two points (one may be the tau = 0
    anchor). 'extrap': beyond the longest usable future, the line through the two longest points
    (the anchor counts as a point). 'anchor': no usable future, b = b_0.
    'none': no perpetual price at or before t.
    """
    t = np.asarray(t, dtype=np.int64)
    expiry_ms = np.asarray(expiry_ms, dtype=np.int64)
    n = len(t)
    perp_t, perp_ts = asof(*perp, t)
    tau = (expiry_ms - t) / MS_PER_YEAR

    # Points per row: anchor (tau 0) plus every usable future. Columns sorted by expiry.
    exps = np.array(sorted(futures), dtype=np.int64)
    m = len(exps)
    pt_tau = np.full((n, m + 1), np.nan)
    pt_b = np.full((n, m + 1), np.nan)
    pt_age = np.full((n, m + 1), np.nan)
    pt_tau[:, 0], pt_b[:, 0] = 0.0, np.log(np.asarray(index_px, float) / perp_t)
    for j, e in enumerate(exps, start=1):
        f_px, f_ts = asof(*futures[e], t)
        p0, _ = asof(*perp, f_ts)
        usable = (e > t) & np.isfinite(f_px) & (f_ts >= 0) & (t - f_ts <= max_age_ms) & np.isfinite(p0)
        pt_tau[usable, j] = (e - t[usable]) / MS_PER_YEAR
        pt_b[usable, j] = np.log(f_px[usable] / p0[usable])
        pt_age[usable, j] = (t - f_ts)[usable]

    tau_c = tau[:, None]
    lo_cand = np.where(np.isfinite(pt_tau) & (pt_tau <= tau_c), pt_tau, -np.inf)
    hi_cand = np.where(np.isfinite(pt_tau) & (pt_tau >= tau_c), pt_tau, np.inf)
    lo = lo_cand.argmax(axis=1)                        # anchor always qualifies (tau >= 0)
    hi = hi_cand.argmin(axis=1)
    has_hi = np.isfinite(hi_cand[np.arange(n), hi])
    r = np.arange(n)
    t_lo, b_lo, t_hi, b_hi = pt_tau[r, lo], pt_b[r, lo], pt_tau[r, hi], pt_b[r, hi]
    w = np.where(has_hi & (t_hi > t_lo), (tau - t_lo) / np.where(t_hi > t_lo, t_hi - t_lo, 1.0), 0.0)
    b = np.where(has_hi, b_lo + w * (b_hi - b_lo), b_lo)
    # Extrapolation: lo is the longest point; prev is the longest point strictly shorter than lo.
    prev_cand = np.where(np.isfinite(pt_tau) & (pt_tau < t_lo[:, None]), pt_tau, -np.inf)
    prev = prev_cand.argmax(axis=1)
    has_prev = np.isfinite(prev_cand[r, prev])
    t_pv, b_pv = pt_tau[r, prev], pt_b[r, prev]
    slope = np.where(has_prev, (b_lo - b_pv) / np.where(has_prev, t_lo - t_pv, 1.0), 0.0)
    b = np.where(~has_hi, b_lo + slope * (tau - t_lo), b)

    n_fut = np.isfinite(pt_tau[:, 1:]).sum(axis=1)
    own = np.zeros(n, bool)
    if m:
        own_col = np.searchsorted(exps, expiry_ms)
        in_range = own_col < m
        own[in_range] = (exps[np.minimum(own_col, m - 1)] == expiry_ms)[in_range]
        own &= np.isfinite(pt_tau[r, np.minimum(own_col, m - 1) + 1])
    method = np.where(own, "own", np.where(n_fut == 0, "anchor", np.where(has_hi, "interp", "extrap")))
    age = np.where(has_hi, np.fmax(pt_age[r, lo], pt_age[r, hi]), pt_age[r, lo])
    F = perp_t * np.exp(b)
    none = ~np.isfinite(perp_t)
    method = np.where(none, "none", method)
    return pd.DataFrame({"F": np.where(none, np.nan, F), "perp": perp_t,
                         "perp_age_ms": np.where(none, np.nan, t - perp_ts),
                         "method": method, "basis_age_ms": age})
