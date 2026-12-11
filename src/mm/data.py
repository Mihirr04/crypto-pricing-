"""Phase 4 replay inputs: events, perpetual prices, marking smiles, delivery prices, model joins.

Built once and cached in data/phase4/ (delete a file to rebuild it). docs/phase4_design.md.

Events = Phase 3 taker orders (on-book fills grouped by currency, instrument, t, side; OTM at the
order's forward; T >= 1 day), with:
- F0: the Phase 2 forward at the order (perpetual and dated-future prices at or before t);
- mark: the Deribit mark price in the record of the order's first fill (contemporaneous);
- smile_iv: the trailing smile of the expiry (same-expiry trades in [t - 1 h, t)), Phase 2;
- fair_iv_mlp: the side-neutral guarded MLP refit (src/models/fv_refit.py), fold = test month;
- score_qt: the Phase 3 quote-time GBM classifier score (src/models/toxic_quote_time.py);
- iv_60 and F_60: the marking model 60 s later, for the adverse-selection line only (ex post).

Marking model M(tau) for an instrument (one model for every strategy): the smile coefficients
of the latest same-expiry trade with t' <= tau (its fit used trades in [t' - 1 h, t')), evaluated
at k = ln(K / F(tau)); valid if tau - t' <= 1 h and k lies inside the k range of that fit's pool.
Otherwise the instrument keeps its last valid marking IV. F(tau) = F(t') x P(tau) / P(t'), with P
the perpetual price (the expiry's basis is held at its last observed value).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.db.connection import REPO_ROOT, connect
from src.features import toxic_folds as tf
from src.features.forward import asof

P4 = REPO_ROOT / "data" / "phase4"
HOUR_MS = 3_600_000
DAY_MS = 86_400_000
START = "2025-12-01"
END = "2026-11-01"                      # development months 2025-12 to 2026-10 (end exclusive)

PERP_SQL = """
SELECT b.last_trade_ts_ms AS t, b.last_price AS p
FROM futures_bars_1s b JOIN instruments i USING (instrument_id)
WHERE i.instrument_name = %(name)s AND b.bar_start_ms >= %(t0)s AND b.bar_start_ms < %(t1)s
ORDER BY b.last_trade_ts_ms, b.bar_start_ms
"""


def ms(date: str) -> int:
    return int(pd.Timestamp(date, tz="UTC").value // 1_000_000)


def perp_series(ccy: str) -> tuple[np.ndarray, np.ndarray]:
    """(last-trade time ms, price USD) of ccy-PERPETUAL 1 s bars, sorted, cached."""
    path = P4 / f"perp_1s_{ccy}.parquet"
    if not path.exists():
        with connect() as conn:
            cur = conn.execute(PERP_SQL, {"name": f"{ccy}-PERPETUAL", "t0": ms(START) - DAY_MS,
                                          "t1": ms("2026-12-10")})
            pd.DataFrame(cur.fetchall(), columns=["t", "p"]).to_parquet(path)
    d = pd.read_parquet(path)
    return d["t"].to_numpy(np.int64), d["p"].to_numpy(float)


def smile_table() -> pd.DataFrame:
    """Phase 2 population trades with smile coefficients and the k range of each fit's pool.
    Pool of the fit at t' = same-expiry trades in [t' - 1 h, t'), as in vol_dataset."""
    path = P4 / "smile_table.parquet"
    if path.exists():
        return pd.read_parquet(path)
    v = pd.read_parquet(REPO_ROOT / "data" / "phase2" / "vol_dataset.parquet",
                        columns=["trade_id", "currency", "instrument_name", "t", "expiry_ms", "K", "F", "k",
                                 "index_price", "smile_a", "smile_b", "smile_c", "smile_iv"])
    v = v.sort_values(["currency", "expiry_ms", "t"], kind="stable").reset_index(drop=True)
    kmin = np.full(len(v), np.nan)
    kmax = np.full(len(v), np.nan)
    for _, g in v.groupby(["currency", "expiry_ms"], sort=False):
        s = pd.Series(g["k"].to_numpy(), index=pd.to_datetime(g["t"].to_numpy(), unit="ms"))
        r = s.rolling("1h", closed="left")
        kmin[g.index] = r.min().to_numpy()
        kmax[g.index] = r.max().to_numpy()
    v["kmin"], v["kmax"] = kmin, kmax
    v.to_parquet(path)
    return v


class Marker:
    """Marking model M(tau) per (currency, expiry); see the module docstring."""

    def __init__(self, smiles: pd.DataFrame, perp: dict[str, tuple[np.ndarray, np.ndarray]]):
        s = smiles[np.isfinite(smiles["smile_iv"])]
        self.perp = perp
        self.by_exp = {}
        for (ccy, e), g in s.groupby(["currency", "expiry_ms"], sort=False):
            pt, pp = perp[ccy]
            p_at, _ = asof(pt, pp, g["t"].to_numpy())
            self.by_exp[(ccy, int(e))] = (g["t"].to_numpy(np.int64), g[["smile_a", "smile_b", "smile_c"]].to_numpy(),
                                          g["kmin"].to_numpy(), g["kmax"].to_numpy(),
                                          g["F"].to_numpy() / p_at)
        self.perp_at = {c: (lambda tt, c=c: asof(*perp[c], np.asarray(tt))[0]) for c in perp}
        # flat arrays per currency sorted by (expiry rank, t), for one vectorised searchsorted
        self.flat = {}
        for ccy in {c for c, _ in self.by_exp}:
            exps = np.array(sorted(e for c, e in self.by_exp if c == ccy), np.int64)
            parts = [self.by_exp[(ccy, int(e))] for e in exps]
            rank = np.concatenate([np.full(len(p[0]), r, np.int64) for r, p in enumerate(parts)])
            tt = np.concatenate([p[0] for p in parts])
            self.flat[ccy] = (exps, rank, (rank << self.SHIFT) + tt, tt,
                              np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts]),
                              np.concatenate([p[3] for p in parts]), np.concatenate([p[4] for p in parts]))

    SHIFT = 42                                  # 2^42 ms is about 139 years: rank << 42 + t never overlaps

    def forward(self, ccy: str, expiry: int, tau: int, p_tau: float) -> float:
        """F(tau) = basis ratio of the latest same-expiry trade x P(tau); NaN if none."""
        tt, cf, kmin, kmax, ratio = self.by_exp.get((ccy, expiry), (None,) * 5)
        if tt is None:
            return np.nan
        i = np.searchsorted(tt, tau, side="right") - 1
        return ratio[i] * p_tau if i >= 0 else np.nan

    def iv(self, ccy: str, expiry: np.ndarray, K: np.ndarray, tau, p_tau) -> tuple[np.ndarray, np.ndarray]:
        """(marking IV, F(tau)) for arrays of positions or events; IV NaN where not valid.
        Same result as iv_loop (one searchsorted over all expiries instead of a loop)."""
        expiry, K = np.asarray(expiry, np.int64), np.asarray(K, float)
        tau = np.broadcast_to(np.asarray(tau, np.int64), K.shape)
        p_tau = np.broadcast_to(np.asarray(p_tau, float), K.shape)
        out, Fo = np.full(K.shape, np.nan), np.full(K.shape, np.nan)
        if ccy not in self.flat or not K.size:
            return out, Fo
        exps, rank, key, tt, cf, kmin, kmax, ratio = self.flat[ccy]
        r = np.minimum(np.searchsorted(exps, expiry), len(exps) - 1)
        known = exps[r] == expiry
        i = np.searchsorted(key, (r << self.SHIFT) + tau, side="right") - 1
        ok = known & (i >= 0)
        j = np.where(ok, i, 0)
        ok &= rank[j] == r
        F = np.where(ok, ratio[j] * p_tau, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            k = np.log(K / F)
        sig = cf[j, 0] + cf[j, 1] * k + cf[j, 2] * k * k
        ok &= (tau - tt[j] <= HOUR_MS) & (k >= kmin[j]) & (k <= kmax[j]) & (sig >= 0.01) & (sig <= 5.0)
        out = np.where(ok, sig, np.nan)
        return out, F

    def iv_loop(self, ccy: str, expiry: np.ndarray, K: np.ndarray, tau, p_tau) -> tuple[np.ndarray, np.ndarray]:
        """Reference implementation of iv (loop over expiries); kept for the equality test."""
        expiry, K = np.asarray(expiry, np.int64), np.asarray(K, float)
        tau = np.broadcast_to(np.asarray(tau, np.int64), K.shape)
        p_tau = np.broadcast_to(np.asarray(p_tau, float), K.shape)
        out, Fo = np.full(K.shape, np.nan), np.full(K.shape, np.nan)
        for e in np.unique(expiry):
            sel = expiry == e
            tt, cf, kmin, kmax, ratio = self.by_exp.get((ccy, int(e)), (None,) * 5)
            if tt is None:
                continue
            i = np.searchsorted(tt, tau[sel], side="right") - 1
            ok = i >= 0
            j = np.where(ok, i, 0)
            F = np.where(ok, ratio[j] * p_tau[sel], np.nan)
            k = np.log(K[sel] / F)
            sig = cf[j, 0] + cf[j, 1] * k + cf[j, 2] * k * k
            ok &= (tau[sel] - tt[j] <= HOUR_MS) & (k >= kmin[j]) & (k <= kmax[j]) & (sig >= 0.01) & (sig <= 5.0)
            out[sel] = np.where(ok, sig, np.nan)
            Fo[sel] = F
        return out, Fo


def delivery_prices(smiles: pd.DataFrame) -> dict[tuple[str, int], float]:
    """Delivery price per (currency, expiry): mean index price over option trades in
    [expiry - 30 min, expiry) (Deribit: 30-minute TWAP of the index before 08:00 UTC; trade-time
    average as the approximation). NaN if no trade in the window."""
    out = {}
    for ccy, g in smiles.groupby("currency"):
        g = g.sort_values("t")
        t, ix = g["t"].to_numpy(np.int64), g["index_price"].to_numpy(float)
        for e in np.unique(g["expiry_ms"].to_numpy(np.int64)):
            lo, hi = np.searchsorted(t, e - 1_800_000, "left"), np.searchsorted(t, e, "left")
            out[(ccy, int(e))] = float(np.mean(ix[lo:hi])) if hi > lo else np.nan
    return out


def prior_mark(ev: pd.DataFrame, marks: pd.DataFrame, max_age_ms: int = HOUR_MS) -> pd.DataFrame:
    """Deribit mark IV known strictly before each order: the latest trade-level mark IV of the
    same (currency, expiry, strike) with t' < t and t - t' <= max_age_ms (the order's own trades,
    at t, are excluded). marks: currency, expiry_ms, K, t, mark_iv. Returns (mark_iv_prior,
    mark_t_prior) aligned with ev's index; NaN / -1 where none."""
    typ = {"currency": str, "expiry_ms": np.int64, "K": float}
    left = ev[["currency", "expiry_ms", "K", "t"]].astype({**typ, "t": np.int64}).assign(_i=np.arange(len(ev)))
    left = left.sort_values("t", kind="stable")
    right = marks[["currency", "expiry_ms", "K", "t", "mark_iv"]].astype({**typ, "t": np.int64})
    right = right.rename(columns={"t": "mark_t"}).sort_values("mark_t", kind="stable")
    m = pd.merge_asof(left, right, left_on="t", right_on="mark_t", by=["currency", "expiry_ms", "K"],
                      allow_exact_matches=False, tolerance=max_age_ms, direction="backward")
    m = m.sort_values("_i")
    return pd.DataFrame({"mark_iv_prior": m["mark_iv"].to_numpy(float),
                         "mark_t_prior": m["mark_t"].fillna(-1).to_numpy(np.int64)}, index=ev.index)


def risk_params() -> pd.DataFrame:
    """Per currency and UTC day d: trailing estimates from data before d 00:00 (no lookahead).

    s2: daily variance of perpetual log returns = sum of squared 5-minute returns / days, over up
        to 30 days before d (data starts 2025-11-30, so early December uses fewer days).
    volvol2: daily variance of ATM implied vol changes in vol points^2 = (1.4826 x median absolute
        deviation)^2 of day-on-day changes of each expiry's daily median smile level smile_a (IV at
        k = 0), expiries 7 to 90 days out, consecutive days only, same trailing window. Robust
        (MAD) because a few bad smile fits make the plain standard deviation meaningless (ETH 16
        vp/day plain vs 1.8 robust over the whole period); hourly changes are worse still (fit
        noise x 24).
    """
    path = P4 / "risk_params.parquet"
    if path.exists():
        return pd.read_parquet(path)
    out = []
    sm = smile_table()
    for ccy in ("BTC", "ETH"):
        t, p = perp_series(ccy)
        b = pd.Series(p, index=pd.to_datetime(t, unit="ms")).resample("5min").last().dropna()
        r = np.log(b).diff().dropna()
        rd = (r ** 2).groupby(r.index.floor("D")).agg(["sum", "count"])
        g = sm[(sm["currency"] == ccy) & np.isfinite(sm["smile_a"])]
        g = g[(g["expiry_ms"] - g["t"] >= 7 * DAY_MS) & (g["expiry_ms"] - g["t"] <= 90 * DAY_MS)]
        h = g.assign(day=g["t"] // DAY_MS).groupby(["expiry_ms", "day"])["smile_a"].median().reset_index()
        h["d"] = h.groupby("expiry_ms")["smile_a"].diff() * 100
        h = h[np.isfinite(h["d"]) & (h.groupby("expiry_ms")["day"].diff() == 1)]
        h["day"] = pd.to_datetime(h["day"] * DAY_MS, unit="ms")
        for d in pd.date_range(START, END, freq="D", inclusive="left"):
            w0 = d - pd.Timedelta(days=30)
            a = rd[(rd.index >= w0) & (rd.index < d)]
            v = h.loc[(h["day"] >= w0) & (h["day"] < d), "d"].to_numpy()
            out.append({"currency": ccy, "day_ms": int(d.value // 1_000_000),
                        "s2": a["sum"].sum() / (a["count"].sum() / 288), "s2_days": len(a),
                        "volvol2": (1.4826 * np.median(np.abs(v - np.median(v)))) ** 2, "volvol_n": len(v)})
    out = pd.DataFrame(out)
    out.to_parquet(path)
    return out


def events() -> pd.DataFrame:
    """Orders in the development months with every fair-value input and model join; cached."""
    path = P4 / "events_dev.parquet"
    if path.exists():
        return pd.read_parquet(path)
    o = pd.read_parquet(REPO_ROOT / "data" / "phase3" / "toxic_orders_otm.parquet",
                        columns=["currency", "instrument_name", "t", "side", "first_trade_id", "expiry_ms", "K",
                                 "is_call", "F0", "k", "T", "amount", "price", "F_60s"])
    o = o[o["t"] < tf.month_start_ms(tf.HOLDOUT_MONTH)].reset_index(drop=True)
    o["row"] = np.arange(len(o))                  # = `row` of the Phase 3 and quote-time predictions
    o = o[(o["t"] >= ms(START)) & (o["t"] < ms(END))]
    mk = pd.read_parquet(REPO_ROOT / "data" / "phase3" / "trade_mark_price.parquet")
    o = o.merge(mk.rename(columns={"trade_id": "first_trade_id", "mark_price": "mark"}), on="first_trade_id", how="left")
    sm = smile_table()
    o = o.merge(sm[["trade_id", "smile_iv"]].rename(columns={"trade_id": "first_trade_id"}), on="first_trade_id", how="left")
    fv = pd.read_parquet(P4 / "fair_iv_mlp.parquet")
    o = o.merge(fv[["trade_id", "fair_iv_mlp", "guard_fired", "fv_fold", "fv_train_end_ms"]]
                .rename(columns={"trade_id": "first_trade_id"}), on="first_trade_id", how="left")
    qt = pd.concat([pd.read_parquet(p) for p in sorted((P4 / "quote_time_preds").glob("*.parquet"))])
    o = o.merge(qt[["row", "score_gbm_qt", "fold", "train_end_ms"]].rename(
        columns={"fold": "qt_fold", "train_end_ms": "qt_train_end_ms"}), on="row", how="left")
    o["month"] = pd.to_datetime(o["t"], unit="ms").dt.strftime("%Y-%m")
    # Overlay threshold: 90% quantile of the previous month's out-of-sample scores (never month m's).
    q = o.groupby("month")["score_gbm_qt"].quantile(0.9)
    prev = {m: q.get((pd.Period(m) - 1).strftime("%Y-%m"), np.nan) for m in o["month"].unique()}
    o["qt_thr"] = o["month"].map(prev)
    o["qt_thr_month"] = o["month"].map(lambda m: (pd.Period(m) - 1).strftime("%Y-%m"))
    # Ex post marking model 60 s later (adverse-selection line).
    perp = {c: perp_series(c) for c in ("BTC", "ETH")}
    marker = Marker(sm, perp)
    o["iv_60"], o["F_60m"] = np.nan, np.nan
    o["p0"] = np.nan
    for ccy, g in o.groupby("currency"):
        p60 = asof(*perp[ccy], g["t"].to_numpy() + 60_000)[0]
        iv60, F60 = marker.iv(ccy, g["expiry_ms"].to_numpy(), g["K"].to_numpy(), g["t"].to_numpy() + 60_000, p60)
        o.loc[g.index, "iv_60"] = iv60
        o.loc[g.index, "F_60m"] = F60
        o.loc[g.index, "p0"] = asof(*perp[ccy], g["t"].to_numpy() - 1)[0]
    o = o.sort_values(["t", "currency", "instrument_name", "side"], kind="stable").reset_index(drop=True)
    o.to_parquet(path)
    return o
