"""Regime guard for the smile + MLP correction: fall back to the trailing smile in extreme inputs.

Designed on 2026-12-10, AFTER the step 3 results showed smile_mlp failing in December 2026.
Its December numbers are therefore not an out-of-sample test (docs/phase2_dataset.md).

Math, per walk-forward fold:
    q_rv  = 99th percentile of rv_24h          over the fold's training rows with a target
    q_atm = 99th percentile of baseline_atm_iv over the same rows
    sigma = smile_iv            if rv_24h > q_rv or baseline_atm_iv > q_atm
            smile_mlp otherwise
Assumptions: thresholds pool BTC and ETH (the MLP is fitted on both together); a missing rv_24h
or baseline_atm_iv never triggers the guard (NaN > q is False); a test row's own inputs are
known at its trade time (both are trailing features), so the guard uses no future data.
Units: rv_24h and baseline_atm_iv as decimals.
"""
from __future__ import annotations

import numpy as np

QUANTILE = 99.0


def thresholds(rv: np.ndarray, atm: np.ndarray, has_target: np.ndarray) -> tuple[float, float]:
    """(q_rv, q_atm) from training rows only: the QUANTILE-th percentile over rows with a
    target, NaN inputs ignored. Pass training-window arrays, never test rows."""
    m = np.asarray(has_target, bool)
    return (float(np.nanpercentile(np.asarray(rv, float)[m], QUANTILE)),
            float(np.nanpercentile(np.asarray(atm, float)[m], QUANTILE)))


def mask(rv: np.ndarray, atm: np.ndarray, q_rv: float, q_atm: float) -> np.ndarray:
    """True where the guard fires (rows use the smile)."""
    with np.errstate(invalid="ignore"):
        return (np.asarray(rv, float) > q_rv) | (np.asarray(atm, float) > q_atm)


def apply(model_iv: np.ndarray, smile_iv: np.ndarray, fired: np.ndarray) -> np.ndarray:
    """Guarded prediction: smile_iv where the guard fires, model_iv elsewhere (decimals)."""
    return np.where(fired, smile_iv, model_iv)
