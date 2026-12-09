"""Black-76 implied volatility: safeguarded Newton with bisection fallback, vectorized.

Units: price in USD per coin (implied_vol) or coin per coin (implied_vol_coin); F, K in USD;
T in years ACT/365; r continuously compounded decimal; returned sigma is a decimal (0.65 = 65 vol).

Reason codes (one per option):
- ok: converged.
- below_intrinsic: price <= D * intrinsic. No time value, so no positive sigma fits.
- above_max: price >= D * F (call) or D * K (put), the sigma -> infinity limit.
- no_convergence: inside no-arbitrage bounds but the root is outside the search bracket
  [SIGMA_LO, SIGMA_HI] (this includes T == 0 with time value), the inputs are invalid
  (NaN, F, K <= 0 or T < 0), or MAX_ITER was reached.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.pricing import black76

SIGMA_LO, SIGMA_HI = 0.001, 5.0     # search bracket, decimal vol (0.1 to 500 vol points)
GUESS_LO, GUESS_HI = 0.01, 3.0      # clip for the Brenner-Subrahmanyam initial guess
VEGA_MIN_REL = 1e-8                 # Newton only if vega / F >= this (vega per 1.00 vol)
SIGMA_TOL = 1e-12                   # stop when the sigma step or bracket width is below this
MAX_ITER = 100                      # bisection alone needs about 43 halvings to reach SIGMA_TOL


class IVResult(NamedTuple):
    sigma: NDArray[np.float64]      # decimal vol; NaN unless reason == "ok"
    iterations: NDArray[np.int64]   # iterations used (0 if rejected before solving)
    method: NDArray[np.str_]        # "newton" if only Newton steps were taken, else "bisection";
                                    # "none" if rejected before solving
    reason: NDArray[np.str_]        # ok, below_intrinsic, above_max, no_convergence


def implied_vol(price: ArrayLike, F: ArrayLike, K: ArrayLike, T: ArrayLike, is_call: ArrayLike,
                r: ArrayLike = 0.0) -> IVResult:
    """Black-76 implied vol from a USD option price. Accepts scalars or broadcastable arrays.

    Math:
    1. Bounds, D = exp(-r T): D max(F-K, 0) < C < D F and D max(K-F, 0) < P < D K. Outside
       them return NaN (below_intrinsic / above_max).
    2. Solve on the OTM side: if the option is ITM, swap to the other type via parity
       C - P = D (F - K). Same sigma, but the price is pure time value, so no precision is lost
       to a large intrinsic part.
    3. Guess (Brenner-Subrahmanyam, ATM approximation C ~ D F sigma sqrt(T) / sqrt(2 pi)):
       sigma0 = sqrt(2 pi / T) * C / (D F), clipped to [0.01, 3].
    4. Newton sigma <- sigma - (V(sigma) - price) / vega, keeping a bracket [lo, hi] that holds
       the root (V is increasing in sigma). If vega / F < VEGA_MIN_REL or the Newton step leaves
       (lo, hi), take the bisection step (lo + hi) / 2 instead.
    """
    price, F, K, T, r = np.broadcast_arrays(*(np.asarray(a, dtype=float)
                                              for a in (price, F, K, T, r)))
    is_call = np.broadcast_to(np.asarray(is_call, dtype=bool), price.shape)
    shape = price.shape
    price, F, K, T, r, is_call = (a.ravel().copy() for a in (price, F, K, T, r, is_call))
    n = price.size

    sigma = np.full(n, np.nan)
    iters = np.zeros(n, dtype=np.int64)
    method = np.full(n, "none", dtype="<U9")
    reason = np.full(n, "no_convergence", dtype="<U15")

    with np.errstate(invalid="ignore"):
        valid = (np.isfinite(price) & np.isfinite(F) & np.isfinite(K) & np.isfinite(T)
                 & np.isfinite(r) & (F > 0) & (K > 0) & (T >= 0))
    D = np.exp(-r * np.where(valid, T, 0.0))
    Fv, Kv = np.where(valid, F, 1.0), np.where(valid, K, 1.0)  # safe dummies for invalid rows
    intrinsic = np.where(is_call, np.maximum(Fv - Kv, 0.0), np.maximum(Kv - Fv, 0.0))
    upper = np.where(is_call, Fv, Kv)

    below = valid & (price <= D * intrinsic)
    above = valid & ~below & (price >= D * upper)
    reason[below] = "below_intrinsic"
    reason[above] = "above_max"
    todo = valid & ~below & ~above

    # Step 2: OTM side. Solve as a call when K >= F (call OTM or ATM), else as a put.
    # Call ITM (F > K): P = C - D(F - K). Put ITM (K > F): C = P + D(F - K).
    solve_call = Kv >= Fv
    parity_sign = np.where(is_call, 1.0, -1.0)
    target = np.where(is_call == solve_call, price, price - parity_sign * D * (Fv - Kv))

    idx = np.flatnonzero(todo)
    if idx.size:
        s, it, meth, ok = _solve(target[idx], Fv[idx], Kv[idx], T[idx], solve_call[idx], r[idx], D[idx])
        sigma[idx] = np.where(ok, s, np.nan)
        iters[idx] = it
        method[idx] = meth
        reason[idx] = np.where(ok, "ok", "no_convergence")

    return IVResult(sigma.reshape(shape), iters.reshape(shape), method.reshape(shape),
                    reason.reshape(shape))


def _solve(target, F, K, T, is_call, r, D):
    """Safeguarded Newton on 1-d arrays of in-bounds OTM prices. Returns sigma, iters, method, ok."""
    n = target.size
    lo, hi = np.full(n, SIGMA_LO), np.full(n, SIGMA_HI)
    it = np.zeros(n, dtype=np.int64)
    used_bisect = np.zeros(n, dtype=bool)
    ok = np.zeros(n, dtype=bool)

    # Root must lie inside [SIGMA_LO, SIGMA_HI]; otherwise report no_convergence without iterating.
    in_bracket = ((black76.price(F, K, T, SIGMA_LO, is_call, r) <= target)
                  & (target <= black76.price(F, K, T, SIGMA_HI, is_call, r)))

    with np.errstate(divide="ignore", invalid="ignore"):
        guess = np.sqrt(2.0 * np.pi / T) * target / (D * F)
    sigma = np.clip(np.nan_to_num(guess, nan=GUESS_HI, posinf=GUESS_HI), GUESS_LO, GUESS_HI)

    active = in_bracket.copy()
    for _ in range(MAX_ITER):
        a = np.flatnonzero(active)
        if a.size == 0:
            break
        s = sigma[a]
        f = np.asarray(black76.price(F[a], K[a], T[a], s, is_call[a], r[a])) - target[a]
        vega = np.asarray(black76.vega(F[a], K[a], T[a], s, r[a]))
        it[a] += 1

        exact = f == 0.0
        lo[a] = np.where(f < 0, s, lo[a])   # price too low -> root is above s
        hi[a] = np.where(f > 0, s, hi[a])
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):  # vega can underflow to 0
            newton = s - f / vega
        use_newton = (vega / F[a] >= VEGA_MIN_REL) & (newton > lo[a]) & (newton < hi[a])
        new = np.where(use_newton, newton, 0.5 * (lo[a] + hi[a]))
        used_bisect[a] |= ~use_newton & ~exact
        new = np.where(exact, s, new)

        done = exact | (np.abs(new - s) < SIGMA_TOL) | (hi[a] - lo[a] < SIGMA_TOL)
        sigma[a] = new
        ok[a[done]] = True
        active[a[done]] = False

    method = np.where(used_bisect, "bisection", "newton")
    return sigma, it, method, ok


def implied_vol_coin(price_coin: ArrayLike, F: ArrayLike, K: ArrayLike, T: ArrayLike,
                     is_call: ArrayLike, r_coin: ArrayLike = 0.0) -> IVResult:
    """Implied vol from a Deribit inverse-option price in coin (e.g. mark_price).

    Math: V_coin = e^(-r_coin T) * B76_undiscounted(F) / F (docs/data_notes.md, "Inverse option
    conversion"). So V_coin * F is a Black-76 USD price with discount rate r_coin, and the solve is
    implied_vol(V_coin * F, F, K, T, is_call, r=r_coin). r_coin defaults to 0, matching Deribit's
    interest_rate of 0.0. F must be underlying_price (the forward), not the index.
    """
    price_usd = np.asarray(price_coin, dtype=float) * np.asarray(F, dtype=float)
    return implied_vol(price_usd, F, K, T, is_call, r=r_coin)
