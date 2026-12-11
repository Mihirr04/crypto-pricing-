"""Phase 4 market-making replay engine (docs/phase4_design.md).

Units: option prices and cash in coin (BTC or ETH), perpetual positions in USD contracts, Greeks
from Black-76 on the expiry's forward, all reported P&L in USD. Time in UTC milliseconds.

One account per currency:
- C: coin cash (premiums, fees, settlement payoffs);
- n[i]: option contracts held per instrument (1 contract = 1 coin of underlying);
- N: perpetual position in USD (inverse contract: BTC 10 USD, ETH 1 USD per contract);
- I = sum over perpetual trades of dN / P_trade (coin), so the perpetual is worth I - N / P coin.
Coin equity E = C + I - N / P + sum n V_c, V_c = B76(F, K, T, iv) / F; USD equity W = P E, with P
the perpetual price (index and perpetual are treated as equal for coin-USD conversion).

USD delta of the account, in coin of underlying (dW/dF with every forward moving with P):
    D = C + I + sum n Delta_B76.
Derivation: d(n V_c F)/dF = n Delta_B76 for an option position; coin cash and the perpetual's
coin value contribute their coin amount (C, and I - N/P + N/P = I). So a sold option's premium
is part of the delta: selling a call for V_c coin changes D by -Delta_B76 + V_c, Deribit's
premium-adjusted delta.

Settings (fixed before any result, docs/phase4_design.md "Base settings"): quote size 1 BTC /
10 ETH contracts, delta limit 5 BTC / 50 ETH, vega limit 20,000 / 10,000 USD per vol point,
hedge band 0.5 BTC / 5 ETH, half-spread 1 vol point, Standard fees, fill haircut 100%.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.features import toxic_folds as tf
from src.pricing import black76 as b76

YEAR_MS = 365 * 86_400_000
MINUTE_MS = 60_000
EPS = 1e-12


@dataclass(frozen=True)
class Settings:
    h_vp: float = 1.0                                    # half-spread, vol points
    size: dict = field(default_factory=lambda: {"BTC": 1.0, "ETH": 10.0})          # contracts per side
    delta_limit: dict = field(default_factory=lambda: {"BTC": 5.0, "ETH": 50.0})   # coin
    vega_limit: dict = field(default_factory=lambda: {"BTC": 20_000.0, "ETH": 10_000.0})  # USD / vol point
    band: dict = field(default_factory=lambda: {"BTC": 0.5, "ETH": 5.0})           # coin
    haircut: float = 1.0                                 # share of min(size, order amount) filled
    overlay: str = "none"                                # none | widen | skip
    widen_w: float = 1.0                                 # widen: h x (1 + w) when flagged
    option_fee: tuple = tf.STANDARD                      # (coin per contract, cap share of price)
    delivery_fee: float = 0.00015                        # coin per contract, capped 12.5% of payoff
    perp_taker: float = 0.00035                          # share of notional (official schedule)
    perp_tick: dict = field(default_factory=lambda: {"BTC": 0.5, "ETH": 0.05})     # USD
    perp_contract: dict = field(default_factory=lambda: {"BTC": 10.0, "ETH": 1.0})  # USD
    hedge_latency_ms: int = 100
    hedge_check_ms: int = MINUTE_MS


# ---------- pure pieces (unit-tested) ----------

def tick_round(x, up: bool) -> np.ndarray:
    """Round a coin price to the Deribit option tick at that price (0.0001 below 0.005, else 0.0005)."""
    x = np.asarray(x, float)
    tk = tf.tick_coin(x)
    f = np.ceil if up else np.floor
    return f(x / tk - (EPS if up else -EPS)) * tk


def quotes(fv, vega_coin, h_vp, widen=1.0) -> tuple[np.ndarray, np.ndarray]:
    """(bid, ask) in coin: fv -/+ h, h = h_vp / 100 x vega_coin x widen, rounded outward to the
    tick. No bid (NaN) if it would be below one tick."""
    h = np.asarray(h_vp, float) / 100 * np.asarray(vega_coin, float) * np.asarray(widen, float)
    ask = tick_round(np.asarray(fv) + h, up=True)
    bid = tick_round(np.asarray(fv) - h, up=False)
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


def book_delta(cash: float, inv: float, n: np.ndarray, delta: np.ndarray) -> float:
    """USD delta in coin: D = C + I + sum n Delta_B76 (module docstring)."""
    return float(cash + inv + np.dot(n, delta))


def hedge_size(D: float, band: float, price: float, contract: float) -> float:
    """Perpetual trade in USD that brings D to about 0 when |D| > band: buying dN USD at price P
    adds dN / P to I, so dN = -D P, rounded to whole contracts; 0 inside the band."""
    if abs(D) <= band:
        return 0.0
    return float(np.round(-D * price / contract) * contract)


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


def coin_value(F, K, T, iv, is_call) -> np.ndarray:
    return np.asarray(b76.price(F, K, np.maximum(T, 0.0), iv, is_call), float) / np.asarray(F, float)


# ---------- account and replay ----------

class Account:
    """One currency's book. Instruments are indexed 0..n_inst-1."""

    def __init__(self, ccy: str, inst: pd.DataFrame, s: Settings):
        self.ccy, self.s = ccy, s
        self.K = inst["K"].to_numpy(float)
        self.call = inst["is_call"].to_numpy(bool)
        self.exp = inst["expiry_ms"].to_numpy(np.int64)
        self.n = np.zeros(len(inst))
        self.iv = np.full(len(inst), np.nan)          # last valid marking IV
        self.ratio = np.full(len(inst), np.nan)       # forward / perpetual, last observed
        self.cash = self.inv = self.N = 0.0
        self.open = np.array([], np.int64)

    def refresh_open(self):
        self.open = np.flatnonzero(self.n != 0)

    def greeks(self, now: int, p: float) -> tuple[float, float]:
        """(D coin, vega USD per vol point) at time now and perpetual price p."""
        o = self.open
        if not len(o):
            return self.cash + self.inv, 0.0
        F = self.ratio[o] * p
        T = np.maximum((self.exp[o] - now) / YEAR_MS, 1e-9)
        d = np.asarray(b76.delta(F, self.K[o], T, self.iv[o], self.call[o]), float)
        v = np.asarray(b76.vega(F, self.K[o], T, self.iv[o], per_vol_point=True), float)
        return book_delta(self.cash, self.inv, self.n[o], d), float(np.dot(self.n[o], v))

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


class Replay:
    """Event-driven replay of one strategy and overlay over the given events."""

    def __init__(self, ev: pd.DataFrame, fv: np.ndarray, s: Settings, perp: dict, marker, delivery: dict):
        self.ev, self.s, self.perp, self.marker, self.delivery = ev, s, perp, marker, delivery
        self.fv = fv
        self.acc, self.inst_idx = {}, {}
        for ccy, g in ev.groupby("currency"):
            inst = g.drop_duplicates("instrument_name")[["instrument_name", "K", "is_call", "expiry_ms"]].reset_index(drop=True)
            self.inst_idx[ccy] = dict(zip(inst["instrument_name"], range(len(inst))))
            self.acc[ccy] = Account(ccy, inst, s)
        self.lines = []          # per fill / hedge / settlement: t, ccy, kind, USD amounts
        self.daily = []
        self.blocked = {"delta": 0, "vega": 0}
        self.n_hedges = 0

    def p_at(self, ccy: str, t: int) -> float:
        tt, pp = self.perp[ccy]
        i = np.searchsorted(tt, t, side="right") - 1
        return float(pp[i]) if i >= 0 else np.nan

    def p_exec(self, ccy: str, t: int) -> float:
        """First perpetual trade at or after t + latency (the hedge's reference price)."""
        tt, pp = self.perp[ccy]
        i = min(np.searchsorted(tt, t + self.s.hedge_latency_ms, side="left"), len(tt) - 1)
        return float(pp[i])

    def hedge(self, ccy: str, t: int, D: float) -> None:
        """Taker perpetual trade at the first trade price after the latency, one tick against us.
        Hedging cost line = the tick (coin dN (1/p_ref - 1/p_exec)) plus the taker fee; the price
        drift during the latency is not a cost by construction and stays in the residual."""
        a = self.acc[ccy]
        dN = hedge_size(D, self.s.band[ccy], self.p_at(ccy, t), self.s.perp_contract[ccy])
        if dN == 0:
            return
        p_ref = self.p_exec(ccy, t)
        px = p_ref + np.sign(dN) * self.s.perp_tick[ccy]
        fee = a.trade_perp(dN, px, self.s.perp_taker)
        tick_cost = dN * (1 / p_ref - 1 / px)                    # >= 0 coin for either sign of dN
        self.lines.append((t, ccy, "hedge", 0.0, 0.0, -(fee + tick_cost) * px, 0.0))
        self.n_hedges += 1

    def settle(self, ccy: str, now: int) -> None:
        a = self.acc[ccy]
        due = a.open[a.exp[a.open] <= now]
        if not len(due):
            return
        for e in np.unique(a.exp[due]):
            sel = due[a.exp[due] == e]
            S = self.delivery.get((ccy, int(e)), np.nan)
            if not np.isfinite(S):
                S = self.p_at(ccy, int(e))
            pay = settlement_payoff(a.K[sel], a.call[sel], S)
            dfee = np.where(pay > 0, np.abs(a.n[sel]) * np.minimum(self.s.delivery_fee, 0.125 * pay), 0.0)
            a.cash += float(np.dot(a.n[sel], pay) - dfee.sum())
            a.n[sel] = 0.0
            self.lines.append((int(e), ccy, "settle", 0.0, 0.0, 0.0, -float(dfee.sum()) * S))
        a.refresh_open()

    def mark(self, now: int) -> None:
        row = {"t": now}
        W = 0.0
        for ccy, a in self.acc.items():
            p = self.p_at(ccy, now)
            if len(a.open):
                iv, F = self.marker.iv(ccy, a.exp[a.open], a.K[a.open], now, p)
                ok = np.isfinite(iv)
                a.iv[a.open[ok]] = iv[ok]
                okF = np.isfinite(F)
                a.ratio[a.open[okF]] = F[okF] / p
            E = a.equity_coin(now, p)
            D, V = a.greeks(now, p)
            row.update({f"{ccy}_W": E * p, f"{ccy}_E_coin": E, f"{ccy}_delta": D, f"{ccy}_vega": V,
                        f"{ccy}_gross": float(np.abs(a.n).sum()), f"{ccy}_open": len(a.open),
                        f"{ccy}_perp_usd": a.N, f"{ccy}_cash_coin": a.cash, f"{ccy}_p": p})
            W += E * p
        row["W"] = W
        self.daily.append(row)

    def clock(self, t0: int, t1: int) -> None:
        """Minute ticks in [t0, t1): settle expiries, hedge outside the band, mark at 00:00 UTC."""
        m = (t0 // MINUTE_MS + 1) * MINUTE_MS if t0 % MINUTE_MS else t0
        while m < t1:
            for ccy, a in self.acc.items():
                if len(a.open):
                    self.settle(ccy, m)
                if len(a.open) or a.N or a.cash:
                    D, _ = a.greeks(m, self.p_at(ccy, m))
                    self.hedge(ccy, m, D)
            if m % 86_400_000 == 0:
                self.mark(m)
            m += MINUTE_MS

    def run(self, end_ms: int) -> None:
        ev, s = self.ev, self.s
        t = ev["t"].to_numpy(np.int64)
        side = ev["side"].to_numpy(float)
        ccy = ev["currency"].to_numpy()
        size = np.where(ccy == "BTC", s.size["BTC"], s.size["ETH"])
        if s.overlay != "none":
            flag = (ev["score_gbm_qt"] >= ev["qt_thr"]).to_numpy() & np.isfinite(ev["qt_thr"].to_numpy())
        else:
            flag = np.zeros(len(ev), bool)
        widen = np.where(flag & (s.overlay == "widen"), 1 + s.widen_w, 1.0)
        if s.overlay == "skip":
            size = np.where(flag, 0.0, size)
        F0, K, T = ev["F0"].to_numpy(float), ev["K"].to_numpy(float), ev["T"].to_numpy(float)
        call, iv_m = ev["is_call"].to_numpy(bool), ev["smile_iv"].to_numpy(float)
        vega_coin = np.asarray(b76.vega(F0, K, T, iv_m), float) / F0
        bid, ask = quotes(self.fv, vega_coin, s.h_vp, widen)
        qty, px = fill(side, ev["price"].to_numpy(float), bid, ask, size, ev["amount"].to_numpy(float), s.haircut)
        # ex-post pieces for the adverse-selection line (USD, per contract)
        iv60 = np.where(np.isfinite(ev["iv_60"]), ev["iv_60"], iv_m)
        F60 = np.where(np.isfinite(ev["F_60m"]), ev["F_60m"], ev["F_60s"])
        U0 = np.asarray(b76.price(F0, K, T, iv_m, call), float)
        U60 = np.asarray(b76.price(F60, K, np.maximum(T - MINUTE_MS / YEAR_MS, 1e-9), iv60, call), float)
        d0 = np.asarray(b76.delta(F0, K, T, iv_m, call), float)
        vega_vp = np.asarray(b76.vega(F0, K, T, iv_m, per_vol_point=True), float)
        p0 = ev["p0"].to_numpy(float)
        inst = ev["instrument_name"].to_numpy()
        self.n_quoted = int(np.isfinite(ask).sum())
        self.n_candidates = int((qty != 0).sum())
        self.fills = []
        last = int(t[0]) // 86_400_000 * 86_400_000
        self.mark(last)
        last += 1                                              # that midnight is marked
        for j in np.flatnonzero(qty != 0):
            self.clock(last, int(t[j]))
            last = int(t[j])
            c = ccy[j]
            a = self.acc[c]
            i = self.inst_idx[c][inst[j]]
            q = qty[j]
            fee = float(option_fee(q, px[j], s.option_fee))
            p = p0[j] if np.isfinite(p0[j]) else self.p_at(c, int(t[j]))
            D, V = a.greeks(int(t[j]), p)
            dD = q * d0[j] - q * px[j] - fee                  # option delta + premium paid (coin)
            if not risk_allowed(D, dD, s.delta_limit[c]):
                self.blocked["delta"] += 1
                continue
            if not risk_allowed(V, q * vega_vp[j], s.vega_limit[c]):
                self.blocked["vega"] += 1
                continue
            a.cash += -q * px[j] - fee
            a.n[i] += q
            a.iv[i], a.ratio[i] = iv_m[j], F0[j] / p
            a.refresh_open()
            sgn = -q                                           # +|q| when we sold
            spread = sgn * (px[j] - self.fv[j]) * p
            adverse = q * ((U60[j] - U0[j]) - d0[j] * (F60[j] - F0[j]))
            self.lines.append((int(t[j]), c, "fill", spread, adverse, 0.0, -fee * p))
            self.fills.append(j)
            self.hedge(c, int(t[j]), D + dD)
        self.clock(last, end_ms + 1)

    def summary(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(lines per event with columns t, currency, kind, spread, adverse, hedging, fees; daily marks)."""
        lines = pd.DataFrame(self.lines, columns=["t", "currency", "kind", "spread", "adverse", "hedging", "fees"])
        return lines, pd.DataFrame(self.daily)


def decompose(lines: pd.DataFrame, daily: pd.DataFrame) -> dict:
    """Total P&L (USD equity at the end minus at the start) and its lines; residual = total - the
    four lines, so the decomposition adds up exactly."""
    total = float(daily["W"].iloc[-1] - daily["W"].iloc[0])
    out = {k: float(lines[k].sum()) for k in ("spread", "adverse", "hedging", "fees")}
    out["residual"] = total - sum(out.values())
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
