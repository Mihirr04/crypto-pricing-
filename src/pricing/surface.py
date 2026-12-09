"""Vol surface diagnostics from one cleaned snapshot (src/clean/filters.py output).

Units: k = ln(K/F) (log forward moneyness), T in years ACT/365, IVs decimal, total variance
w = sigma^2 T (decimal^2 * years). Deltas are Black-76 forward deltas at the strike's own mid IV,
r = 0: calls in (0, 1), puts in (-1, 0).

No extrapolation anywhere: a value outside the quoted range of an expiry is NaN.
Interpolation is linear (in k for smiles, in delta for the 25-delta points).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def interp_no_extrap(x: np.ndarray, y: np.ndarray, x_new: np.ndarray | float) -> np.ndarray:
    """Linear interpolation of y(x) at x_new; NaN outside [min x, max x] and where y is NaN.

    x need not be sorted; NaN pairs are dropped; duplicate x values are averaged.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x_new = np.asarray(x_new, dtype=float)
    if ok.sum() < 2:
        return np.full(x_new.shape, np.nan)
    s = pd.Series(y[ok]).groupby(x[ok]).mean()
    xs, ys = s.index.to_numpy(dtype=float), s.to_numpy()
    out = np.interp(x_new, xs, ys)
    return np.where((x_new >= xs[0]) & (x_new <= xs[-1]), out, np.nan)


def atm_iv(k: np.ndarray, iv: np.ndarray) -> float:
    """ATM-forward IV: smile interpolated linearly in k at k = 0. NaN if 0 is not bracketed.

    Math: with neighbours k_lo <= 0 <= k_hi, sigma_ATM = sigma_lo + (0 - k_lo) (sigma_hi - sigma_lo) / (k_hi - k_lo).
    """
    return float(interp_no_extrap(k, iv, 0.0))


def iv_at_delta(delta: np.ndarray, iv: np.ndarray, target: float) -> float:
    """IV at a target delta, linear in delta between the two bracketing strikes. NaN if not bracketed.

    Delta must be strictly monotone across the strikes used (it is for a smile without arbitrage:
    call delta falls with K, put delta falls with K too). If not, return NaN rather than guess.
    """
    d, v = np.asarray(delta, dtype=float), np.asarray(iv, dtype=float)
    ok = np.isfinite(d) & np.isfinite(v)
    d, v = d[ok], v[ok]
    if d.size < 2:
        return np.nan
    order = np.argsort(d)
    d, v = d[order], v[order]
    if np.any(np.diff(d) <= 0):
        return np.nan
    return float(interp_no_extrap(d, v, target))


def expiry_metrics(clean: pd.DataFrame) -> pd.DataFrame:
    """Per expiry: T, ATM IV, 25-delta call/put IV, risk reversal and butterfly.

    Math: sigma_25C = IV at call delta +0.25 (OTM calls), sigma_25P = IV at put delta -0.25
    (OTM puts), RR25 = sigma_25C - sigma_25P, BF25 = (sigma_25C + sigma_25P) / 2 - sigma_ATM.
    ATM here is ATM-forward (k = 0), not the delta-neutral straddle strike.
    """
    rows = []
    for expiry, g in clean.groupby("expiry"):
        calls, puts = g[g["option_type"] == "call"], g[g["option_type"] == "put"]
        atm = atm_iv(g["log_moneyness"].to_numpy(), g["mid_iv"].to_numpy())
        c25 = iv_at_delta(calls["delta"].to_numpy(), calls["mid_iv"].to_numpy(), 0.25)
        p25 = iv_at_delta(puts["delta"].to_numpy(), puts["mid_iv"].to_numpy(), -0.25)
        rows.append({"expiry": expiry, "T": g["T"].median(), "n": len(g),
                     "k_min": g["log_moneyness"].min(), "k_max": g["log_moneyness"].max(),
                     "atm_iv": atm, "iv_25c": c25, "iv_25p": p25,
                     "rr25": c25 - p25, "bf25": 0.5 * (c25 + p25) - atm})
    return pd.DataFrame(rows).sort_values("T").reset_index(drop=True)


def total_variance_grid(clean: pd.DataFrame, k_grid: np.ndarray) -> pd.DataFrame:
    """Long table: per expiry and grid k, interpolated mid/bid/ask IV and w = IV^2 T."""
    out = []
    for expiry, g in clean.groupby("expiry"):
        T = g["T"].median()
        k = g["log_moneyness"].to_numpy()
        row = pd.DataFrame({"expiry": expiry, "T": T, "k": k_grid})
        for col in ("mid_iv", "bid_iv", "ask_iv"):
            row[col] = interp_no_extrap(k, g[col].to_numpy(), k_grid)
        out.append(row)
    df = pd.concat(out, ignore_index=True)
    for side in ("mid", "bid", "ask"):
        df[f"w_{side}"] = df[f"{side}_iv"] ** 2 * df["T"]
    return df.sort_values(["k", "T"]).reset_index(drop=True)


def calendar_violations(grid: pd.DataFrame) -> pd.DataFrame:
    """Pairs of consecutive quoted expiries T1 < T2 at the same k where w_mid(T2) < w_mid(T1).

    Math: with no calendar arbitrage, total variance w(k, T) = sigma^2 T is non-decreasing in T
    at fixed log forward moneyness k. Consecutive means consecutive among expiries that have a
    value at that k (no extrapolation). A violation is 'executable' if it survives the quotes:
    w_ask(T2) < w_bid(T1), i.e. even buying the long expiry at the ask and selling the short at
    the bid would lock in negative forward variance. NaN bid/ask IV -> executable is NaN.
    """
    rows = []
    for k, g in grid.dropna(subset=["w_mid"]).groupby("k"):
        g = g.sort_values("T")
        for (_, a), (_, b) in zip(g.iloc[:-1].iterrows(), g.iloc[1:].iterrows()):
            if b["w_mid"] < a["w_mid"]:
                exe = np.nan
                if np.isfinite(b["w_ask"]) and np.isfinite(a["w_bid"]):
                    exe = bool(b["w_ask"] < a["w_bid"])
                rows.append({"k": k, "expiry_1": a["expiry"], "expiry_2": b["expiry"],
                             "T1_days": a["T"] * 365, "T2_days": b["T"] * 365,
                             "w1": a["w_mid"], "w2": b["w_mid"], "dw": b["w_mid"] - a["w_mid"],
                             "iv1": a["mid_iv"], "iv2": b["mid_iv"], "executable": exe})
    cols = ["k", "expiry_1", "expiry_2", "T1_days", "T2_days", "w1", "w2", "dw", "iv1", "iv2",
            "executable"]
    return pd.DataFrame(rows, columns=cols)
