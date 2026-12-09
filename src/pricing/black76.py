"""Black-76 pricing and Greeks for European options on a forward.

Units and conventions (all functions):
- F, K: USD per coin (F is the forward for the option's expiry, e.g. Deribit underlying_price).
- T: years, ACT/365, expiry minus observation time. T >= 0.
- sigma: decimal annual vol (0.65 = 65 vol points). sigma >= 0.
- r: continuously compounded annual rate, decimal. Defaults to 0. Only enters via the
  discount factor D = exp(-r T); the forward F already carries the carry/funding.
- is_call: bool or bool array. True for calls, False for puts.
- Prices are USD per 1 coin of underlying (Deribit option contract size is 1 coin).
  Converting to Deribit's coin quote is a separate step (see scripts/check_inverse_conversion.py).

Every function accepts scalars or NumPy-broadcastable arrays and returns a float or ndarray.

Degenerate inputs: when sigma * sqrt(T) == 0 the option is worth discounted intrinsic,
D * max(+-(F - K), 0). Greeks there are the limits of the formulas: delta is D or 0 (D/2 at F == K),
gamma and vega are 0, theta is r * V. Caveat: as T -> 0 at F == K the true gamma and
theta diverge; the 0 returned at exactly T == 0 is a convention, not a limit.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr  # standard normal CDF, vectorized

DAYS_PER_YEAR = 365.0  # ACT/365, matches the T convention
_SQRT_2PI = np.sqrt(2.0 * np.pi)


def _norm_pdf(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.exp(-0.5 * x * x) / _SQRT_2PI


def _out(x: NDArray[np.float64]) -> float | NDArray[np.float64]:
    """Return a Python float for 0-d results, else the array."""
    return float(x) if np.ndim(x) == 0 else x


def _prepare(F: ArrayLike, K: ArrayLike, T: ArrayLike, sigma: ArrayLike, r: ArrayLike):
    """Broadcast inputs to float arrays, validate, and compute D, d1, d2 and a degenerate mask.

    Math: total vol s = sigma sqrt(T); d1 = [ln(F/K) + s^2/2] / s; d2 = d1 - s; D = exp(-r T).
    Where s == 0, d1 and d2 are set to +-inf by the sign of ln(F/K) (0 at F == K), which makes
    N(d1), N(d2) collapse to the intrinsic payoff indicator.
    """
    F, K, T, sigma, r = (np.asarray(a, dtype=float) for a in (F, K, T, sigma, r))
    if np.any(F <= 0) or np.any(K <= 0):
        raise ValueError("F and K must be positive")
    if np.any(T < 0) or np.any(sigma < 0):
        raise ValueError("T and sigma must be non-negative")

    s = sigma * np.sqrt(T)
    degenerate = s == 0.0
    log_fk = np.log(F / K)
    s_safe = np.where(degenerate, 1.0, s)  # avoid divide-by-zero; masked below
    d_limit = np.where(log_fk > 0, np.inf, np.where(log_fk < 0, -np.inf, 0.0))
    d1 = np.where(degenerate, d_limit, (log_fk + 0.5 * s * s) / s_safe)
    d2 = np.where(degenerate, d_limit, d1 - s)
    D = np.exp(-r * T)
    return F, K, T, sigma, D, d1, d2, s, degenerate


def price(F: ArrayLike, K: ArrayLike, T: ArrayLike, sigma: ArrayLike, is_call: ArrayLike,
          r: ArrayLike = 0.0) -> float | NDArray[np.float64]:
    """Black-76 option value in USD per coin.

    Math: C = D [F N(d1) - K N(d2)],  P = D [K N(-d2) - F N(-d1)],
    with d1 = [ln(F/K) + sigma^2 T / 2] / (sigma sqrt T), d2 = d1 - sigma sqrt T, D = exp(-r T).
    Put-call parity C - P = D (F - K) follows from N(x) + N(-x) = 1.
    At F == K with zero vol, N(0) = 1/2 in both terms, so the value is 0 = intrinsic.
    """
    F, K, T, sigma, D, d1, d2, s, degenerate = _prepare(F, K, T, sigma, r)
    is_call = np.asarray(is_call, dtype=bool)
    call = D * (F * ndtr(d1) - K * ndtr(d2))
    put = D * (K * ndtr(-d2) - F * ndtr(-d1))
    return _out(np.where(is_call, call, put))


def delta(F: ArrayLike, K: ArrayLike, T: ArrayLike, sigma: ArrayLike, is_call: ArrayLike,
          r: ArrayLike = 0.0) -> float | NDArray[np.float64]:
    """Forward delta dV/dF, in USD of option value per 1 USD move in F (dimensionless).

    Math: dC/dF = D N(d1), dP/dF = -D N(-d1) = D [N(d1) - 1].
    (The F N'(d1) and K N'(d2) terms from differentiating d1, d2 cancel because F n(d1) = K n(d2).)
    This is sensitivity to the forward, not spot; the hedge instrument is the future for this expiry.
    """
    F, K, T, sigma, D, d1, d2, s, degenerate = _prepare(F, K, T, sigma, r)
    is_call = np.asarray(is_call, dtype=bool)
    return _out(np.where(is_call, D * ndtr(d1), -D * ndtr(-d1)))


def gamma(F: ArrayLike, K: ArrayLike, T: ArrayLike, sigma: ArrayLike,
          r: ArrayLike = 0.0) -> float | NDArray[np.float64]:
    """Forward gamma d2V/dF2, per USD (same for calls and puts).

    Math: Gamma = D n(d1) / (F sigma sqrt T), n = standard normal pdf.
    Identical for calls and puts because their difference D (F - K) is linear in F.
    Set to 0 where sigma sqrt T == 0 (the true limit is a Dirac mass at F == K).
    """
    F, K, T, sigma, D, d1, d2, s, degenerate = _prepare(F, K, T, sigma, r)
    g = D * _norm_pdf(d1) / (F * np.where(degenerate, 1.0, s))
    return _out(np.where(degenerate, 0.0, g))


def vega(F: ArrayLike, K: ArrayLike, T: ArrayLike, sigma: ArrayLike, r: ArrayLike = 0.0,
         per_vol_point: bool = False) -> float | NDArray[np.float64]:
    """Vega dV/dsigma in USD per coin, same for calls and puts.

    Math: Vega = D F n(d1) sqrt T, per 1.00 change in sigma (i.e. 100 vol points).
    per_vol_point=True divides by 100: USD per 1 vol point (sigma 0.65 -> 0.66).
    Identical for calls and puts because D (F - K) does not depend on sigma.
    """
    F, K, T, sigma, D, d1, d2, s, degenerate = _prepare(F, K, T, sigma, r)
    v = np.where(degenerate, 0.0, D * F * _norm_pdf(d1) * np.sqrt(T))
    return _out(v / 100.0 if per_vol_point else v)


def theta(F: ArrayLike, K: ArrayLike, T: ArrayLike, sigma: ArrayLike, is_call: ArrayLike,
          r: ArrayLike = 0.0, per_day: bool = False) -> float | NDArray[np.float64]:
    """Theta = -dV/dT holding F, K, sigma, r fixed, in USD per coin per year (default).

    Math: V = D * B(F, K, sigma^2 T) with D = exp(-r T), so
    dV/dT = -r V + D F n(d1) sigma / (2 sqrt T), and Theta = r V - D F n(d1) sigma / (2 sqrt T).
    Sign: negative theta means the option loses value as time passes (T shrinks).
    per_day=True divides by 365 (ACT/365): USD per calendar day.
    Holding F fixed is the Black-76 convention; it ignores the drift of F itself.
    """
    F, K, T, sigma, D, d1, d2, s, degenerate = _prepare(F, K, T, sigma, r)
    r = np.asarray(r, dtype=float)
    V = np.asarray(price(F, K, T, sigma, is_call, r))
    sqrtT_safe = np.where(degenerate, 1.0, np.sqrt(T))
    decay = np.where(degenerate, 0.0, D * F * _norm_pdf(d1) * sigma / (2.0 * sqrtT_safe))
    th = r * V - decay
    return _out(th / DAYS_PER_YEAR if per_day else th)
