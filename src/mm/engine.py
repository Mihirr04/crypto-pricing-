"""Phase 4 market-making replay engine (docs/phase4_design.md, iteration 1 in docs/phase4_results.md).

Units: option prices and cash in coin (BTC or ETH), perpetual positions in USD contracts, Greeks
from Black-76 on the expiry's forward, all reported P&L in USD. Time in UTC milliseconds.

One account per currency:
- C: coin cash (premiums, fees, funding, settlement payoffs);
- n[i]: option contracts held per instrument (1 contract = 1 coin of underlying);
- N: perpetual position in USD (inverse contract: BTC 10 USD, ETH 1 USD per contract);
- I = sum over perpetual trades of dN / P_trade (coin), so the perpetual is worth I - N / P coin.
Coin equity E = C + I - N / P + sum n V_c, V_c = B76(F, K, T, iv) / F; USD equity W = P E, with P
the perpetual price (index and perpetual are treated as equal for coin-USD conversion). With
F_i = r_i P (r_i the expiry's forward / perpetual ratio), an option's USD value is B76(F_i) / r_i.

Book exposures (all from W, every forward moving with P):
    D  = dW/dP     = C + I + sum n Delta_B76                  coin
    Gp = dD/dP     = sum n Gamma_B76 r                        coin per USD
    G1 = 0.01 P Gp   (change in D for a 1% move in P)         coin
    V  = dW/dsigma = sum n vega_vp / r                        USD per vol point
    Th = dW/dt     = sum n Theta_B76 / r                      USD per year
A sold option's premium is part of D: selling a call for V_c coin changes D by -Delta + V_c
(Deribit's premium-adjusted delta).

Base settings fixed before any result (docs/phase4_design.md): quote size 1 BTC / 10 ETH, delta
limit 5 BTC / 50 ETH, vega limit 20,000 / 10,000 USD per vol point, half-spread 1 vol point,
Standard fees, fill haircut 100%. Iteration 1 (docs/phase4_results.md, fixed before its rerun)
adds the reservation-price skew, a gamma limit, a linear size ramp, the Whalley-Wilmott band,
funding, the delta check at every event, the IV re-mark every minute and the residual split.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import ndtr

from src.features import toxic_folds as tf
from src.pricing import black76 as b76

YEAR_MS = 365 * 86_400_000
DAY_MS = 86_400_000
MINUTE_MS = 60_000
EPS = 1e-12
INF = float("inf")


@dataclass(frozen=True)
class Settings:
    h_vp: float = 1.0                                    # half-spread, vol points
    size: dict = field(default_factory=lambda: {"BTC": 1.0, "ETH": 10.0})          # contracts per side
    delta_limit: dict = field(default_factory=lambda: {"BTC": 5.0, "ETH": 50.0})   # coin
    vega_limit: dict = field(default_factory=lambda: {"BTC": 20_000.0, "ETH": 10_000.0})  # USD / vol point
    band: dict = field(default_factory=lambda: {"BTC": 0.5, "ETH": 5.0})           # coin, band_mode fixed
    haircut: float = 1.0                                 # share of min(size, order amount) filled
    overlay: str = "none"                                # none | widen | skip | random
    widen_w: float = 1.0                                 # widen: h x (1 + w) when flagged
    random_seed: int = 0                                 # overlay random: which events are skipped
    option_fee: tuple = tf.STANDARD                      # (coin per contract, cap share of price)
    delivery_fee: float = 0.00015                        # coin per contract, capped 12.5% of payoff
    perp_taker: float = 0.00035                          # share of notional (official schedule)
    perp_tick: dict = field(default_factory=lambda: {"BTC": 0.5, "ETH": 0.05})     # USD
    perp_contract: dict = field(default_factory=lambda: {"BTC": 10.0, "ETH": 1.0})  # USD
    hedge_latency_ms: int = 100
    hedge_check_ms: int = MINUTE_MS
    # ---- iteration 1 ----
    skew: bool = True                                    # reservation-price skew
    skew_clip: float = 2.0                               # |shift| <= skew_clip x half-spread
    tau_days: float = 1.0                                # holding horizon in the covariance
    gamma_limit: dict = field(default_factory=lambda: {"BTC": 5.0, "ETH": 50.0})   # coin of delta per 1% move
    size_ramp: bool = True                               # linear size ramp near the limits
    ramp_start: float = 0.5                              # full size below this usage, 0 at 1
    lot: dict = field(default_factory=lambda: {"BTC": 0.1, "ETH": 1.0})            # option minimum size
    band_mode: str = "ww"                                # ww (Whalley-Wilmott) | fixed
    band_min: dict = field(default_factory=lambda: {"BTC": 0.1, "ETH": 1.0})       # coin, ww floor
    band_cap: float = 0.5                                # ww band <= band_cap x delta limit
    funding: bool = True
    season_ms: int = MINUTE_MS                           # fills younger than this: adverse line, not Greeks
    remark_ms: int = 5 * MINUTE_MS                       # IV and basis re-mark interval (and at fills, 00:00)
    # ---- iteration 2 ----
    unwind: bool = True                                  # breached limit: quote only the reducing side, improved
    unwind_unit: float = 0.1                             # one tick of improvement per 10% of the limit beyond it
    unwind_max_ticks: int = 10                           # cap on the improvement
    min_T_add_days: float = 3.0                          # no fill that adds |position| with T below this
    snapshots: bool = False                              # store positions at each 00:00 mark (diagnostics)


# The first base run (commit b10bfc0) differs from iteration 1 in these switches. It also lacked the
# delta check at every event and the minute IV re-mark, which are always on now.
BASE0 = Settings(skew=False, size_ramp=False, band_mode="fixed", funding=False,
                 gamma_limit={"BTC": INF, "ETH": INF}, unwind=False, min_T_add_days=0.0)
# Iteration 1 (commit 934ba79): iteration 2 without unwinding and the short-expiry rule.
ITER1 = Settings(unwind=False, min_T_add_days=0.0)

LINE_COLS = ["t", "currency", "kind", "spread", "adverse", "hedging", "fees", "funding",
             "model_gap", "delta", "gamma", "theta", "vega", "settlement"]
LINE_COLS = LINE_COLS + ["basis", "vega_convexity"]
ATTRIB = ("funding", "delta", "gamma", "theta", "vega", "vega_convexity", "basis", "settlement")
SPLIT = ("model_gap", "delta", "gamma", "theta", "vega", "vega_convexity", "basis", "settlement")


# ---------- pure pieces (unit-tested) ----------

def tick_round(x, up: bool) -> np.ndarray:
    """Round a coin price to the Deribit option tick at that price (0.0001 below 0.005, else 0.0005)."""
    x = np.asarray(x, float)
    tk = tf.tick_coin(x)
    f = np.ceil if up else np.floor
    return f(x / tk - (EPS if up else -EPS)) * tk


def quotes(fv, vega_coin, h_vp, widen=1.0, shift=0.0) -> tuple[np.ndarray, np.ndarray]:
    """(bid, ask) in coin: r -/+ h with r = fv - shift (reservation price), h = h_vp / 100 x
    vega_coin x widen, rounded outward to the tick. No bid (NaN) if it would be below one tick."""
    h = np.asarray(h_vp, float) / 100 * np.asarray(vega_coin, float) * np.asarray(widen, float)
    r = np.asarray(fv, float) - np.asarray(shift, float)
    ask = tick_round(r + h, up=True)
    bid = tick_round(r - h, up=False)
    bid = np.where(bid >= tf.TICK_SMALL - EPS, bid, np.nan)
    return bid, ask


def fill(side, order_price, bid, ask, size, amount, haircut=1.0) -> tuple[np.ndarray, np.ndarray]:
    """(our signed fill in contracts, fill price). side = +1 taker buy, -1 taker sell.
    A taker buy at VWAP p fills our ask a if a <= p, at a; a taker sell fills our bid b if b >= p,
    at b. Quantity haircut x min(our size, order amount); we sell to a buyer (negative)."""
    side, p = np.asarray(side, float), np.asarray(order_price, float)
    hit_ask = (side > 0) & np.isfinite(ask) & (ask <= p + EPS)
    hit_bid = (side < 0) & np.isfinite(bid) & (bid >= p - EPS)
    q = haircut * np.minimum(np.asarray(size, float), np.asarray(amount, float))
    qty = np.where(hit_ask, -q, np.where(hit_bid, q, 0.0))
    px = np.where(hit_ask, ask, np.where(hit_bid, bid, np.nan))
    return qty, px


def option_fee(qty, price, tier=tf.STANDARD) -> np.ndarray:
    """Maker fee in coin: |qty| x min(rate, cap x price)."""
    return np.abs(np.asarray(qty, float)) * tf.maker_fee_coin(price, tier)


def risk_allowed(cur: float, change: float, limit: float) -> bool:
    """A trade is allowed unless it ends beyond the limit AND increases the exposure: a trade that
    reduces |exposure| is always allowed, so only the risk-adding side is blocked."""
    new = cur + change
    return abs(new) <= limit or abs(new) < abs(cur)


def unwind_ticks(usages, changes, unit: float, max_ticks: int) -> int:
    """Unwinding rule for one side of a quote. usages = exposure / limit for (delta, gamma, vega)
    before the fill, changes = the fill's exposure changes. -1: the side adds to a breached
    exposure (|usage| > 1 and usage x change > 0), do not quote it. Otherwise the number of ticks
    to improve the quote: ceil((|usage| - 1) / unit) for the worst breached exposure this side
    reduces, capped at max_ticks; 0 if it reduces no breached exposure."""
    worst = 0.0
    for u, ch in zip(usages, changes):
        if abs(u) > 1.0:
            if u * ch > 0:
                return -1
            if u * ch < 0:
                worst = max(worst, abs(u) - 1.0)
    if worst <= 0:
        return 0
    return int(min(max_ticks, max(1, np.ceil(worst / unit - 1e-9))))


def size_scale(usage: float, change: float, ramp_start: float) -> float:
    """Share of the quote size allowed by one limit. usage = exposure / limit before the fill,
    change = the fill's exposure change. Only a fill that adds |exposure| (usage x change > 0) is
    scaled: 1 up to |usage| = ramp_start, then linear to 0 at |usage| = 1."""
    if usage * change <= 0:
        return 1.0
    return float(min(1.0, max(0.0, (1.0 - abs(usage)) / (1.0 - ramp_start))))


def risk_aversion(vega_limit: float, volvol2: float, tau_days: float) -> float:
    """gamma (1/USD) such that at full vega usage (V = vega limit) the vega term of the
    reservation shift equals one vol point of the option's vega: gamma V nu volvol2 tau = nu."""
    return 1.0 / (vega_limit * volvol2 * tau_days)


def reservation_shift(gam, P, s2, volvol2, tau, x_delta, x_gamma, x_vega, D, Gp, V) -> float:
    """Reservation-price shift in USD per contract, gamma x Cov(dV_option, dW_book) over tau days:
        (x_delta D P^2 s2 tau) + (1/2 x_gamma Gp P^4 s2^2 tau^2) + (x_vega V volvol2 tau)
    with the option's per-contract exposures x_delta = Delta - V_c (coin), x_gamma = Gamma r
    (coin per USD), x_vega = vega_vp / r (USD per vol point), and the book's D, Gp, V. Price and
    vol shocks assumed independent; the gamma term uses Var(rho^2) = 2 (s2 tau)^2 for a normal
    return rho. Positive: the book already holds this risk, so we want to sell (quote lower)."""
    return gam * (x_delta * D * P * P * s2 * tau + 0.5 * x_gamma * Gp * P ** 4 * s2 * s2 * tau * tau
                  + x_vega * V * volvol2 * tau)


def ww_band(Gp: float, P: float, lam: float, gam: float) -> float:
    """Whalley-Wilmott (1997) asymptotic half-width of the no-trade band in coin of delta:
    H = (3 lam P Gp^2 / (2 gam))^(1/3), lam = proportional cost per unit notional. Volatility
    cancels at leading order (the rate of hitting the band and the risk inside it both scale with
    sigma^2), so the band moves with the book's gamma only."""
    return float((3.0 * lam * P * Gp * Gp / (2.0 * gam)) ** (1.0 / 3.0))


def book_delta(cash: float, inv: float, n: np.ndarray, delta: np.ndarray) -> float:
    """USD delta in coin: D = C + I + sum n Delta_B76 (module docstring)."""
    return float(cash + inv + np.dot(n, delta))


def hedge_size(D: float, band: float, price: float, contract: float, to_edge: bool = False) -> float:
    """Perpetual trade in USD when |D| > band: buying dN USD at price P adds dN / P to I, so
    dN = -(D - target) P, rounded to whole contracts; target 0, or the nearest band edge
    sign(D) x band (Whalley-Wilmott). 0 inside the band."""
    if abs(D) <= band:
        return 0.0
    target = np.sign(D) * band if to_edge else 0.0
    return float(np.round(-(D - target) * price / contract) * contract)


def settlement_payoff(K, is_call, S) -> np.ndarray:
    """Coin payoff per long contract at delivery price S: max(S - K, 0) / S or max(K - S, 0) / S."""
    K, S = np.asarray(K, float), np.asarray(S, float)
    return np.where(np.asarray(is_call, bool), np.maximum(S - K, 0.0), np.maximum(K - S, 0.0)) / S


def check_no_lookahead(t, train_end, fold_month=None, event_month=None, label="model") -> None:
    """Fail unless every used prediction comes from a model trained strictly before the event and,
    when given, from the fold whose test month is the event's month."""
    t, te = np.asarray(t, np.int64), np.asarray(train_end, float)
    bad = ~(te < t)
    if fold_month is not None:
        bad |= np.asarray(fold_month) != np.asarray(event_month)
    if bad.any():
        raise AssertionError(f"{label}: {int(bad.sum())} events use a prediction not made strictly before them")


def greeks_b76(F, K, T, iv, is_call) -> dict:
    """Black-76 with r = 0 in one pass (d1 computed once), arrays in, USD per coin of underlying:
    price, delta, gamma (per USD), vega_vp (per vol point), theta (dV/dt per year, calendar time).
    d1 = (ln(F/K) + s^2/2) / s, s = iv sqrt(T); gamma = n(d1) / (F s); vega = F n(d1) sqrt(T);
    theta = -F n(d1) iv / (2 sqrt(T)). Matches src/pricing/black76 (tested)."""
    sq = np.sqrt(T)
    s = iv * sq
    d1 = (np.log(F / K) + 0.5 * s * s) / s
    d2 = d1 - s
    pdf = np.exp(-0.5 * d1 * d1) / np.sqrt(2 * np.pi)
    n1 = ndtr(d1)
    call = np.asarray(is_call, bool)
    price = np.where(call, F * n1 - K * ndtr(d2), K * ndtr(-d2) - F * ndtr(-d1))
    return {"price": price, "delta": np.where(call, n1, n1 - 1.0), "gamma": pdf / (F * s),
            "vega_vp": F * pdf * sq / 100.0, "theta": -F * pdf * iv / (2.0 * sq)}


def coin_value(F, K, T, iv, is_call) -> np.ndarray:
    return np.asarray(b76.price(F, K, np.maximum(T, 0.0), iv, is_call), float) / np.asarray(F, float)


def random_flags(month, ccy, flag, seed: int) -> np.ndarray:
    """Random-skip control: in each (month, currency) flag exactly as many events as the overlay
    flags there, chosen uniformly without replacement with numpy default_rng(seed)."""
    rng = np.random.default_rng(seed)
    flag = np.asarray(flag, bool)
    out = np.zeros(len(flag), bool)
    key = pd.Series(np.asarray(month).astype(str)) + "|" + pd.Series(np.asarray(ccy).astype(str))
    for _, idx in sorted(key.groupby(key).indices.items()):
        k = int(flag[idx].sum())
        if k:
            out[rng.choice(idx, size=k, replace=False)] = True
    return out


# ---------- account and replay ----------

class Account:
    """One currency's book. Instruments are indexed 0..n_inst-1."""

    def __init__(self, ccy: str, inst: pd.DataFrame, s: Settings):
        self.ccy, self.s = ccy, s
        self.K = inst["K"].to_numpy(float)
        self.call = inst["is_call"].to_numpy(bool)
        self.exp = inst["expiry_ms"].to_numpy(np.int64)
        self.n = np.zeros(len(inst))
        self.ny = np.zeros(len(inst))                 # young (unseasoned) part of n
        self.iv = np.full(len(inst), np.nan)          # last valid marking IV
        self.ratio = np.full(len(inst), np.nan)       # forward / perpetual, last observed
        self.cash = self.inv = self.N = 0.0
        self.open = np.array([], np.int64)

    def refresh_open(self):
        self.open = np.flatnonzero(self.n != 0)

    def exposures(self, now: int, p: float) -> dict:
        """Full recompute at (now, p): D, Gp, V for the whole book; Gp_s, V_s, Th_s for the
        seasoned part n - ny (module docstring)."""
        o = self.open
        if not len(o):
            return {"D": self.cash + self.inv, "Gp": 0.0, "V": 0.0, "Gp_s": 0.0, "V_s": 0.0, "Th_s": 0.0}
        r = self.ratio[o]
        F = r * p
        T = np.maximum((self.exp[o] - now) / YEAR_MS, 1e-9)
        gk = greeks_b76(F, self.K[o], T, self.iv[o], self.call[o])
        d, g, v, th = gk["delta"], gk["gamma"] * r, gk["vega_vp"] / r, gk["theta"] / r
        n, ns = self.n[o], self.n[o] - self.ny[o]
        return {"D": book_delta(self.cash, self.inv, n, d), "Gp": float(n @ g), "V": float(n @ v),
                "Gp_s": float(ns @ g), "V_s": float(ns @ v), "Th_s": float(ns @ th)}

    def greeks(self, now: int, p: float) -> tuple[float, float]:
        """(D coin, vega USD per vol point) at time now and perpetual price p."""
        e = self.exposures(now, p)
        return e["D"], e["V"]

    def equity_coin(self, now: int, p: float) -> float:
        o = self.open
        opt = 0.0
        if len(o):
            F = self.ratio[o] * p
            opt = float(np.dot(self.n[o], coin_value(F, self.K[o], (self.exp[o] - now) / YEAR_MS, self.iv[o], self.call[o])))
        return self.cash + self.inv - self.N / p + opt

    def trade_perp(self, dN: float, price: float, fee_rate: float) -> float:
        """Execute dN USD at price; returns the fee in coin."""
        fee = fee_rate * abs(dN) / price
        self.cash -= fee
        self.inv += dN / price
        self.N += dN
        return fee


class State:
    """Running exposures of one currency between full recomputes, and attribution accumulators.
    Between minute ticks D is carried by Taylor: D(p) = D_ref + Gp (p - p_ref)."""

    def __init__(self):
        self.D = self.Gp = self.V = self.Gp_s = self.V_s = self.Th_s = 0.0
        self.p = np.nan
        self.t = 0
        self.band = 0.0
        self.gam = np.nan
        self.s2 = self.vv2 = np.nan
        self.acc = dict.fromkeys(ATTRIB, 0.0)

    def set(self, e: dict):
        self.D, self.Gp, self.V = e["D"], e["Gp"], e["V"]
        self.Gp_s, self.V_s, self.Th_s = e["Gp_s"], e["V_s"], e["Th_s"]


class Replay:
    """Event-driven replay of one strategy and overlay over the given events.

    risk: DataFrame (currency, day_ms, s2, volvol2) from src/mm/data.risk_params (trailing, no
    lookahead); funding: {ccy: (hour-end ms, interest_1h)} from src/mm/funding.hourly_rate."""

    def __init__(self, ev: pd.DataFrame, fv: np.ndarray, s: Settings, perp: dict, marker, delivery: dict,
                 risk: pd.DataFrame | None = None, funding: dict | None = None):
        self.ev, self.s, self.perp, self.marker, self.delivery = ev, s, perp, marker, delivery
        self.fv = np.asarray(fv, float)
        self.acc, self.inst_idx, self.st = {}, {}, {}
        for ccy, g in ev.groupby("currency"):
            inst = g.drop_duplicates("instrument_name")[["instrument_name", "K", "is_call", "expiry_ms"]].reset_index(drop=True)
            self.inst_idx[ccy] = dict(zip(inst["instrument_name"], range(len(inst))))
            self.acc[ccy] = Account(ccy, inst, s)
            self.st[ccy] = State()
        self.risk = {}
        if risk is not None:
            for r in risk.itertuples():
                self.risk[(r.currency, int(r.day_ms))] = (float(r.s2), float(r.volvol2))
        if (s.skew or s.band_mode == "ww") and not self.risk:
            raise ValueError("skew and the Whalley-Wilmott band need risk parameters")
        if s.funding and funding is None:
            raise ValueError("funding is on but no funding history was given")
        self.funding = funding or {}
        self.young = {c: deque() for c in self.acc}
        self.lines = []          # per fill / hedge / settlement / daily attribution
        self.daily = []
        self.blocked = {"delta": 0, "gamma": 0, "vega": 0, "ramp": 0, "unwind_side": 0, "short_T": 0}
        self.n_improved = 0
        self.snaps = []
        self.fill_rec = []      # (event row, signed contracts, fill price coin)
        self.n_hedges = 0
        self.n_event_hedges = 0
        self.hedge_usd = 0.0
        self.max_abs_D_event = {c: 0.0 for c in self.acc}
        self.max_abs_D_when = {}
        self.next_m = None
        self.day = None

    # ----- prices and parameters -----

    def p_at(self, ccy: str, t: int) -> float:
        tt, pp = self.perp[ccy]
        i = np.searchsorted(tt, t, side="right") - 1
        return float(pp[i]) if i >= 0 else np.nan

    def p_exec(self, ccy: str, t: int) -> float:
        """First perpetual trade at or after t + latency (the hedge's reference price)."""
        tt, pp = self.perp[ccy]
        i = min(np.searchsorted(tt, t + self.s.hedge_latency_ms, side="left"), len(tt) - 1)
        return float(pp[i])

    def set_day(self, day_ms: int) -> None:
        """Risk parameters of the day (estimated from data before day_ms) and gamma per currency."""
        self.day = day_ms
        for c, st in self.st.items():
            s2, vv2 = self.risk.get((c, day_ms), (np.nan, np.nan))
            st.s2, st.vv2 = s2, vv2
            st.gam = risk_aversion(self.s.vega_limit[c], vv2, self.s.tau_days) if np.isfinite(vv2) else np.nan

    def set_band(self, c: str, p: float) -> None:
        s, st = self.s, self.st[c]
        if s.band_mode == "fixed":
            st.band = s.band[c]
            return
        lam = s.perp_taker + s.perp_tick[c] / p
        h = ww_band(st.Gp, p, lam, st.gam) if np.isfinite(st.gam) else s.band_min[c]
        st.band = min(max(h, s.band_min[c]), s.band_cap * s.delta_limit[c])

    # ----- attribution -----

    def advance(self, c: str, t: int, p: float) -> None:
        """Attribute the move from (t_ref, p_ref) to (t, p): delta D dP, gamma 1/2 Gp_s dP^2 and
        theta Th_s dt (seasoned positions; fills younger than season_ms are in the adverse line);
        then carry D by Taylor."""
        st = self.st[c]
        if not np.isfinite(st.p):
            st.p, st.t = p, t
            return
        dP = p - st.p
        a = st.acc
        a["delta"] += st.D * dP
        a["gamma"] += 0.5 * st.Gp_s * dP * dP
        a["theta"] += st.Th_s * (t - st.t) / YEAR_MS
        st.D += st.Gp * dP
        st.p, st.t = p, t

    # ----- hedging, settlement, marking -----

    def hedge(self, ccy: str, t: int, D: float) -> bool:
        """Taker perpetual trade at the first trade price after the latency, one tick against us.
        Hedging cost line = the tick (coin dN (1/p_ref - 1/p_exec)) plus the taker fee; the price
        drift during the latency is not a cost by construction and stays in the unexplained part.
        Returns True if a trade was made."""
        a, st, s = self.acc[ccy], self.st[ccy], self.s
        band = st.band if s.band_mode == "ww" else s.band[ccy]
        dN = hedge_size(D, band, self.p_at(ccy, t), s.perp_contract[ccy], to_edge=s.band_mode == "ww")
        if dN == 0:
            return False
        p_ref = self.p_exec(ccy, t)
        px = p_ref + np.sign(dN) * s.perp_tick[ccy]
        fee = a.trade_perp(dN, px, s.perp_taker)
        tick_cost = dN * (1 / p_ref - 1 / px)                    # >= 0 coin for either sign of dN
        self.line(t, ccy, "hedge", hedging=-(fee + tick_cost) * px)
        st.D += dN / px - fee
        self.n_hedges += 1
        self.hedge_usd += abs(dN)
        return True

    def line(self, t, ccy, kind, **v) -> None:
        self.lines.append((t, ccy, kind) + tuple(float(v.get(k, 0.0)) for k in LINE_COLS[3:]))

    def settle(self, ccy: str, now: int) -> None:
        a, st = self.acc[ccy], self.st[ccy]
        due = a.open[a.exp[a.open] <= now]
        if not len(due):
            return
        for e in np.unique(a.exp[due]):
            sel = due[a.exp[due] == e]
            S = self.delivery.get((ccy, int(e)), np.nan)
            p = self.p_at(ccy, int(e))
            if not np.isfinite(S):
                S = p
            pay = settlement_payoff(a.K[sel], a.call[sel], S)
            model = coin_value(a.ratio[sel] * p, a.K[sel], 0.0, a.iv[sel], a.call[sel])   # intrinsic at F(expiry)
            dfee = np.where(pay > 0, np.abs(a.n[sel]) * np.minimum(self.s.delivery_fee, 0.125 * pay), 0.0)
            a.cash += float(np.dot(a.n[sel], pay) - dfee.sum())
            st.acc["settlement"] += float(np.dot(a.n[sel], pay - model)) * p
            a.n[sel] = 0.0
            a.ny[sel] = 0.0
            self.line(int(e), ccy, "settle", fees=-float(dfee.sum()) * S)
        a.refresh_open()

    def reval(self, ccy: str, idx: np.ndarray, iv_new: np.ndarray, r_new: np.ndarray, now: int, p: float) -> None:
        """Set IV and basis ratio of instruments idx and attribute the seasoned part n - ny (USD):
        vega = vega_vp / r x (iv_new - iv_old) x 100 at the old IV and ratio (first order);
        vega_convexity = exact IV revaluation at the old ratio minus that first-order term;
        basis = exact revaluation from the old to the new ratio at the new IV, value B76(r P) / r."""
        a = self.acc[ccy]
        iv_old, r_old = a.iv[idx], a.ratio[idx]
        iv_n = np.where(np.isfinite(iv_new), iv_new, iv_old)
        r_n = np.where(np.isfinite(r_new), r_new, r_old)
        ok = np.isfinite(iv_old) & np.isfinite(r_old) & np.isfinite(iv_n) & np.isfinite(r_n)
        if ok.any():
            i = idx[ok]
            T = np.maximum((a.exp[i] - now) / YEAR_MS, 1e-9)
            ns = a.n[i] - a.ny[i]
            g0 = greeks_b76(r_old[ok] * p, a.K[i], T, iv_old[ok], a.call[i])
            acc = self.st[ccy].acc
            first = ns @ (g0["vega_vp"] / r_old[ok] * (iv_n[ok] - iv_old[ok]) * 100)
            v_iv = greeks_b76(r_old[ok] * p, a.K[i], T, iv_n[ok], a.call[i])["price"] / r_old[ok]
            acc["vega"] += float(first)
            acc["vega_convexity"] += float(ns @ (v_iv - g0["price"] / r_old[ok]) - first)
            if (r_n[ok] != r_old[ok]).any():
                v_new = greeks_b76(r_n[ok] * p, a.K[i], T, iv_n[ok], a.call[i])["price"] / r_n[ok]
                acc["basis"] += float(ns @ (v_new - v_iv))
        a.iv[idx], a.ratio[idx] = iv_n, r_n

    def remark(self, ccy: str, now: int, p: float) -> None:
        """Re-mark open positions' IV and basis from the marking model (attributed by reval)."""
        a = self.acc[ccy]
        o = a.open
        if not len(o):
            return
        iv, F = self.marker.iv(ccy, a.exp[o], a.K[o], now, p)
        self.reval(ccy, o, iv, F / p, now, p)

    def fund(self, ccy: str, m: int, p: float) -> None:
        """Funding for the minute [m, m + 1 min): a long of N USD pays N / P x interest_1h / 60 coin."""
        a = self.acc[ccy]
        if not (self.s.funding and a.N):
            return
        tt, rr = self.funding[ccy]
        i = np.searchsorted(tt, m, side="right")
        if i >= len(tt):
            return
        coin = -a.N / p * rr[i] / 60.0
        a.cash += coin
        st = self.st[ccy]
        st.D += coin
        st.acc["funding"] += coin * p

    def tick(self, ccy: str, m: int) -> None:
        """One minute: attribute, funding, season young fills, settle, re-mark IVs, recompute
        exposures and the band, hedge outside the band."""
        a, st = self.acc[ccy], self.st[ccy]
        if not (len(a.open) or a.N or a.cash or a.inv):
            st.p = np.nan
            return
        p = self.p_at(ccy, m)
        self.advance(ccy, m, p)
        self.fund(ccy, m, p)
        y = self.young[ccy]
        while y and y[0][0] <= m:
            _, i, q = y.popleft()
            a.ny[i] -= q
        if len(a.open):
            self.settle(ccy, m)
            if m % self.s.remark_ms == 0:
                self.remark(ccy, m, p)
        st.set(a.exposures(m, p))
        self.set_band(ccy, p)
        self.hedge(ccy, m, st.D)

    def mark(self, now: int) -> None:
        row = {"t": now}
        W = 0.0
        for ccy, a in self.acc.items():
            p = self.p_at(ccy, now)
            st = self.st[ccy]
            if len(a.open):
                self.remark(ccy, now, p)
            E = a.equity_coin(now, p)
            e = a.exposures(now, p)
            row.update({f"{ccy}_W": E * p, f"{ccy}_E_coin": E, f"{ccy}_delta": e["D"], f"{ccy}_vega": e["V"],
                        f"{ccy}_gamma1pct": 0.01 * p * e["Gp"], f"{ccy}_band": st.band,
                        f"{ccy}_gross": float(np.abs(a.n).sum()), f"{ccy}_open": len(a.open),
                        f"{ccy}_perp_usd": a.N, f"{ccy}_cash_coin": a.cash, f"{ccy}_p": p})
            W += E * p
            if self.s.snapshots:
                o = a.open
                self.snaps.append({"t": now, "currency": ccy, "p": p, "cash": a.cash, "inv": a.inv, "N": a.N,
                                   "K": a.K[o].copy(), "is_call": a.call[o].copy(), "expiry_ms": a.exp[o].copy(),
                                   "n": a.n[o].copy(), "ratio": a.ratio[o].copy(), "iv": a.iv[o].copy()})
            self.line(now, ccy, "attrib", **st.acc)
            st.acc = dict.fromkeys(ATTRIB, 0.0)
        row["W"] = W
        self.daily.append(row)

    def clock(self, t0: int, t1: int) -> None:
        """Minute ticks from the next unprocessed minute (or the first minute >= t0) up to t1
        exclusive: risk parameters at 00:00, tick each currency, then mark at 00:00 UTC (after
        the ticks, so the mark sees the minute's re-mark and hedges)."""
        m = self.next_m if self.next_m is not None else ((t0 + MINUTE_MS - 1) // MINUTE_MS) * MINUTE_MS
        while m < t1:
            if m % DAY_MS == 0 and m != self.day:
                self.set_day(m)
            for ccy in self.acc:
                self.tick(ccy, m)
            if m % DAY_MS == 0:
                self.mark(m)
            m += MINUTE_MS
        self.next_m = m

    # ----- main loop -----

    def flags(self) -> np.ndarray:
        ev, s = self.ev, self.s
        if s.overlay == "none":
            return np.zeros(len(ev), bool)
        flag = (ev["score_gbm_qt"] >= ev["qt_thr"]).to_numpy() & np.isfinite(ev["qt_thr"].to_numpy())
        if s.overlay == "random":
            month = pd.to_datetime(ev["t"], unit="ms").dt.strftime("%Y-%m").to_numpy()
            flag = random_flags(month, ev["currency"].to_numpy(), flag, s.random_seed)
        return flag

    def run(self, end_ms: int) -> None:
        ev, s = self.ev, self.s
        n = len(ev)
        t = ev["t"].to_numpy(np.int64)
        side = ev["side"].to_numpy(float)
        ccy = ev["currency"].to_numpy()
        flag = self.flags()
        self.n_flagged = int(flag.sum())
        widen = np.where(flag & (s.overlay == "widen"), 1 + s.widen_w, 1.0)
        size = np.where(ccy == "BTC", s.size["BTC"], s.size["ETH"])
        if s.overlay in ("skip", "random"):
            size = np.where(flag, 0.0, size)
        F0, K, T = ev["F0"].to_numpy(float), ev["K"].to_numpy(float), ev["T"].to_numpy(float)
        call, iv_m = ev["is_call"].to_numpy(bool), ev["smile_iv"].to_numpy(float)
        price, amount = ev["price"].to_numpy(float), ev["amount"].to_numpy(float)
        p0 = ev["p0"].to_numpy(float)
        ratio0 = F0 / p0
        vega_coin = np.asarray(b76.vega(F0, K, T, iv_m), float) / F0
        hb = s.h_vp / 100 * vega_coin                           # base half-spread, coin
        hs = hb * widen
        fv = self.fv
        clip = s.skew_clip * hb if s.skew else np.zeros(n)
        # events that can fill for some shift in [-clip, clip]; the rest only get the delta check
        cand_buy = (side > 0) & (tick_round(fv + hs - clip, up=True) <= price + EPS)
        bmax = tick_round(fv - hs + clip, up=False)
        cand_sell = (side < 0) & (bmax >= price - EPS) & (bmax >= tf.TICK_SMALL - EPS)
        if s.unwind:                                            # an improved quote can fill further away
            imp = s.unwind_max_ticks * tf.TICK_LARGE
            cand_buy = (side > 0) & (tick_round(fv + hs - clip, up=True) - imp <= price + EPS)
            cand_sell = (side < 0) & (bmax + imp >= price - EPS)
        cand = (cand_buy | cand_sell) & (size > 0)
        min_T = s.min_T_add_days / 365.0
        # per-contract exposures and the ex-post pieces of the adverse-selection line
        iv60 = np.where(np.isfinite(ev["iv_60"]), ev["iv_60"], iv_m)
        F60 = np.where(np.isfinite(ev["F_60m"]), ev["F_60m"], ev["F_60s"])
        U0 = np.asarray(b76.price(F0, K, T, iv_m, call), float)
        U60 = np.asarray(b76.price(F60, K, np.maximum(T - MINUTE_MS / YEAR_MS, 1e-9), iv60, call), float)
        d0 = np.asarray(b76.delta(F0, K, T, iv_m, call), float)
        g0 = np.asarray(b76.gamma(F0, K, T, iv_m), float) * ratio0          # coin per USD of P
        v0 = np.asarray(b76.vega(F0, K, T, iv_m, per_vol_point=True), float) / ratio0
        inst = ev["instrument_name"].to_numpy()
        self.n_quoted = int((size > 0).sum())
        self.n_candidates = int(cand.sum())
        self.fills = []
        start = int(t[0]) // DAY_MS * DAY_MS
        self.set_day(start)
        self.mark(start)
        self.next_m = start + MINUTE_MS
        tau = s.tau_days
        for j in range(n):
            tj = int(t[j])
            if tj >= self.next_m:
                self.clock(tj, tj + 1)                          # minute ticks up to and including tj
            c = ccy[j]
            st, a = self.st[c], self.acc[c]
            p = float(p0[j])
            if not np.isfinite(p):
                continue
            # delta check at every event (Taylor between minute recomputes)
            if np.isfinite(st.p):
                Dn = st.D + st.Gp * (p - st.p)
                if abs(Dn) > self.max_abs_D_event[c]:
                    self.max_abs_D_event[c] = abs(Dn)
                    self.max_abs_D_when[c] = (tj, Dn, st.D, st.Gp, p, st.p, st.band)
                if abs(Dn) > (st.band if s.band_mode == "ww" else s.band[c]):
                    self.advance(c, tj, p)
                    self.n_event_hedges += self.hedge(c, tj, st.D)
            if not cand[j]:
                continue
            if not np.isfinite(st.p):
                st.p, st.t = p, tj
            Dn = st.D + st.Gp * (p - st.p)
            G1 = 0.01 * p * st.Gp
            buy = side[j] > 0                                   # taker buys: we sell at our ask
            sgn = -1.0 if buy else 1.0
            fvj, x_g, x_v = fv[j], g0[j], v0[j]
            shift = 0.0
            if s.skew and np.isfinite(st.gam):
                shift = reservation_shift(st.gam, p, st.s2, st.vv2, tau, d0[j] - fvj, x_g, x_v, Dn, st.Gp, st.V) / p
                shift = min(max(shift, -clip[j]), clip[j])
            r = fvj - shift
            px = float(tick_round(r + hs[j], up=True)) if buy else float(tick_round(r - hs[j], up=False))
            if s.unwind:
                k = unwind_ticks((Dn / s.delta_limit[c], G1 / s.gamma_limit[c], st.V / s.vega_limit[c]),
                                 (sgn * (d0[j] - fvj), sgn * 0.01 * p * x_g, sgn * x_v),
                                 s.unwind_unit, s.unwind_max_ticks)
                if k < 0:
                    self.blocked["unwind_side"] += 1
                    continue
                if k:
                    px = px + sgn * k * float(tf.tick_coin(px))   # bid higher when buying (sgn +1), ask lower when selling
                    px = max(px, tf.TICK_SMALL)
            if buy:
                if px > price[j] + EPS:
                    continue
            else:
                if px < tf.TICK_SMALL - EPS or px < price[j] - EPS:
                    continue
            i = self.inst_idx[c][inst[j]]
            if T[j] < min_T and a.n[i] * sgn >= 0:              # would open or add in an expiry < 3 days out
                self.blocked["short_T"] += 1
                continue
            q_size = size[j]
            if s.size_ramp:
                sc = min(size_scale(Dn / s.delta_limit[c], sgn * (d0[j] - px), s.ramp_start),
                         size_scale(G1 / s.gamma_limit[c], sgn * x_g, s.ramp_start),
                         size_scale(st.V / s.vega_limit[c], sgn * x_v, s.ramp_start))
                lot = s.lot[c]
                q_size = np.floor(q_size * sc / lot + 1e-9) * lot
                if q_size <= 0:
                    self.blocked["ramp"] += 1
                    continue
            q = sgn * s.haircut * min(q_size, amount[j])
            fee = float(option_fee(q, px, s.option_fee))
            dD = q * d0[j] - q * px - fee
            if not risk_allowed(Dn, dD, s.delta_limit[c]):
                self.blocked["delta"] += 1
                continue
            if not risk_allowed(G1, q * 0.01 * p * x_g, s.gamma_limit[c]):
                self.blocked["gamma"] += 1
                continue
            if not risk_allowed(st.V, q * x_v, s.vega_limit[c]):
                self.blocked["vega"] += 1
                continue
            # execute
            self.advance(c, tj, p)
            if s.unwind and k:
                self.n_improved += 1
            if a.n[i] != 0:                                     # re-mark the held part to this order's IV and basis
                self.reval(c, np.array([i]), np.array([iv_m[j]]), np.array([ratio0[j]]), tj, p)
            a.cash += -q * px - fee
            a.n[i] += q
            a.ny[i] += q
            self.young[c].append((tj + s.season_ms, i, q))
            a.iv[i], a.ratio[i] = iv_m[j], ratio0[j]
            a.refresh_open()
            st.D += dD
            st.Gp += q * x_g
            st.V += q * x_v
            spread = -q * (px - fvj) * p
            adverse = q * ((U60[j] - U0[j]) - d0[j] * (F60[j] - F0[j]))
            gap = q * (U0[j] / F0[j] - fvj) * p
            self.line(tj, c, "fill", spread=spread, adverse=adverse, fees=-fee * p, model_gap=gap)
            self.fills.append(j)
            self.fill_rec.append((j, q, px))
            self.set_band(c, p)
            self.hedge(c, tj, st.D)
        self.clock(int(t[-1]) + 1, end_ms + 1)

    def summary(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(lines with LINE_COLS; daily marks)."""
        return pd.DataFrame(self.lines, columns=LINE_COLS), pd.DataFrame(self.daily)


def decompose(lines: pd.DataFrame, daily: pd.DataFrame) -> dict:
    """Total P&L (USD equity at the end minus at the start) and its lines; residual = total - the
    five flow lines, split into model gap, delta, gamma, theta, vega, settlement and an
    unexplained remainder, so everything adds up exactly."""
    total = float(daily["W"].iloc[-1] - daily["W"].iloc[0])
    out = {k: float(lines[k].sum()) for k in ("spread", "adverse", "hedging", "fees", "funding")}
    out["residual"] = total - sum(out.values())
    split = {k: float(lines[k].sum()) for k in SPLIT}
    split["unexplained"] = out["residual"] - sum(split.values())
    out.update({f"res_{k}": v for k, v in split.items()})
    out["total"] = total
    return out


def metrics(daily: pd.DataFrame) -> dict:
    """Daily Sharpe = mean / std of daily USD P&L x sqrt(365); max drawdown of cumulative P&L."""
    pnl = daily["W"].diff().dropna()
    cum = daily["W"] - daily["W"].iloc[0]
    dd = float((cum - cum.cummax()).min())
    sd = pnl.std()
    return {"days": len(pnl), "sharpe_daily_ann": float(pnl.mean() / sd * np.sqrt(365)) if sd > 0 else np.nan,
            "max_drawdown_usd": dd, "worst_day_usd": float(pnl.min()), "best_day_usd": float(pnl.max())}
