"""Phase 2 training dataset: one row per option trade, target = our trade IV minus a trailing ATM baseline.

Usage, from the repo root (writes data/phase2/vol_dataset.parquet and results/phase2_dataset_*.csv):
    .venv\\Scripts\\python.exe -m src.features.vol_dataset [--start 2025-11-28] [--end 2026-12-09]

Every quantity for a trade at time t uses only data with timestamp <= t; the trailing fits use
trades strictly before t. Math and fixed parameters: docs/phase2_dataset.md.
Units: prices coin (options) or USD per coin (F, perp, index); times ms UTC; T in years ACT/365;
vols decimal; k = ln(K/F).
"""
from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
import pandas as pd

from src.features.forward import MS_PER_YEAR, asof, bar_series, forward
from src.pricing import black76
from src.pricing.implied_vol import SIGMA_HI, SIGMA_LO, implied_vol_coin

# ---- Fixed parameters (chosen before computing any target; reasons in docs/phase2_dataset.md) ----
MIN_T_DAYS = 1.0
ATM_WINDOW_MS = 3_600_000          # baseline: trades in [t - 1 h, t)
ATM_BAND = 0.5                     # |k| / sqrt(T) <= 0.5 for the ATM fit
ATM_MIN_EACH_SIDE = 2              # >= 2 trades with k < 0 and >= 2 with k >= 0
RR_WINDOW_MS = 4 * 3_600_000       # 25-delta fits: trades in [t - 4 h, t)
RR_DELTA_BAND = (0.10, 0.40)       # |delta| range for each wing fit, evaluated at 0.25
RR_MIN_EACH_SIDE = 2               # >= 2 trades with |delta| < 0.25 and >= 2 with |delta| >= 0.25
RV_STEP_MS = 300_000               # realized vol: 5-minute log returns of the perpetual
RV_N_RETURNS = 288                 # over the 24 h ending at the last 5-minute mark <= t
LOOKBACK_BARS_MS = 2 * 86_400_000  # bars needed before a chunk (24 h RV + stale prices)
SMILE_WINDOW_MS = 3_600_000        # smile benchmark: trades in [t - 1 h, t), all moneyness
SMILE_MIN_N = 8                    # >= 8 pool trades for the quadratic fit
SMILE_MAX_COND = 1e10              # normal-equations condition number limit

TRADES_SQL = """
SELECT t.trade_id, t.exchange_ts_ms AS t, t.price, t.amount, t.direction, t.index_price,
       t.iv_pct, i.instrument_name, i.option_type, i.strike, i.expiration_ts_ms AS expiry_ms
FROM trades t JOIN instruments i USING (instrument_id)
WHERE i.kind = 'option' AND i.base_currency = %(ccy)s
  AND t.exchange_ts_ms >= %(t0)s AND t.exchange_ts_ms < %(t1)s
  AND t.block_trade_id IS NULL AND t.combo_id IS NULL AND t.liquidation IS NULL
  AND t.exchange_ts_ms <= i.expiration_ts_ms
"""
BARS_SQL = """
SELECT i.settlement_period = 'perpetual' AS is_perp, i.expiration_ts_ms AS expiry_ms,
       b.bar_start_ms, b.last_price, b.last_trade_ts_ms
FROM futures_bars_1s b JOIN instruments i USING (instrument_id)
WHERE i.kind = 'future' AND i.base_currency = %(ccy)s
  AND b.bar_start_ms >= %(t0)s AND b.bar_start_ms < %(t1)s
  AND (i.settlement_period = 'perpetual' OR i.expiration_ts_ms > %(t0)s)
"""


def load_inputs(conn, ccy: str, t0: int, t1: int,
                lookback_trades_ms: int = RR_WINDOW_MS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Option trades in [t0 - lookback_trades_ms, t1) and futures bars in [t0 - LOOKBACK_BARS_MS, t1)."""
    def q(sql, params):
        cur = conn.execute(sql, params)
        return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
    trades = q(TRADES_SQL, {"ccy": ccy, "t0": t0 - lookback_trades_ms, "t1": t1})
    bars = q(BARS_SQL, {"ccy": ccy, "t0": t0 - LOOKBACK_BARS_MS, "t1": t1})
    return trades, bars


def split_bars(bars: pd.DataFrame):
    """(perp series, {expiry_ms: dated future series}) for forward()."""
    perp = bar_series(bars[bars["is_perp"]])
    futs = {int(e): bar_series(g) for e, g in bars[~bars["is_perp"]].groupby("expiry_ms")}
    return perp, futs


def realized_vol(t: np.ndarray, perp: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Annualized realized vol of the perpetual over the 24 h ending at g = floor(t / 5 min) * 5 min.

    Math: p_j = perp price at g - j * 5 min (last trade at or before that mark), r_j = ln(p_j / p_{j+1}),
    j = 0..287, RV = sqrt(365 * sum r_j^2) (one day of squared returns scaled to a year, ACT/365,
    no mean subtracted). NaN if any of the 289 prices is missing.
    """
    t = np.asarray(t, dtype=np.int64)
    if not len(t):
        return np.array([])
    g = (t // RV_STEP_MS) * RV_STEP_MS
    grid = np.arange(g.min() - RV_N_RETURNS * RV_STEP_MS, g.max() + 1, RV_STEP_MS, dtype=np.int64)
    px, _ = asof(*perp, grid)
    r2 = np.concatenate([[np.nan], np.diff(np.log(px)) ** 2])      # r2[i]: return ending at grid[i]
    bad = ~np.isfinite(r2)
    cs = np.concatenate([[0.0], np.cumsum(np.where(bad, 0.0, r2))])
    cbad = np.concatenate([[0], np.cumsum(bad)])
    i = ((g - grid[0]) // RV_STEP_MS).astype(np.int64)             # index of g in grid
    lo = i - RV_N_RETURNS + 1                                      # first return in the window
    ok = (lo >= 1) & (cbad[i + 1] - cbad[lo] == 0)
    lo_s = np.maximum(lo, 0)
    return np.where(ok, np.sqrt(365.0 * (cs[i + 1] - cs[lo_s])), np.nan)


def stage1(trades: pd.DataFrame, perp, futs) -> pd.DataFrame:
    """Population, forward, IV, delta, realized vol for each trade. No trailing fits yet.

    Adds columns F, forward_method, basis_age_ms, perp_age_ms, T, K, k, is_call, iv, iv_reason,
    delta, otm, rv_24h, direction_sign, deribit_iv. Rows: population after T and OTM filters with
    an ok IV, plus a 'drop_reason' audit column for the rest (kept so the waterfall can be counted).
    """
    df = trades.copy()
    df["T"] = (df["expiry_ms"] - df["t"]) / MS_PER_YEAR
    df["K"] = df["strike"].astype(float)
    df["is_call"] = df["option_type"] == "call"
    fw = forward(df["t"].to_numpy(), df["expiry_ms"].to_numpy(), df["index_price"].to_numpy(float),
                 perp, futs)
    df["F"], df["forward_method"] = fw["F"].to_numpy(), fw["method"].to_numpy()
    df["basis_age_ms"], df["perp_age_ms"] = fw["basis_age_ms"].to_numpy(), fw["perp_age_ms"].to_numpy()
    df["k"] = np.log(df["K"] / df["F"])
    df["otm"] = np.where(df["is_call"], df["K"] >= df["F"], df["K"] < df["F"])

    reason = np.full(len(df), "", dtype=object)
    reason[(df["T"] < MIN_T_DAYS / 365).to_numpy()] = "short_T"
    reason[(reason == "") & ~np.isfinite(df["F"].to_numpy())] = "no_forward"
    reason[(reason == "") & ~df["otm"].to_numpy()] = "itm"
    cand = reason == ""
    iv = np.full(len(df), np.nan)
    ivr = np.full(len(df), "", dtype=object)
    if cand.any():
        c = df[cand]
        res = implied_vol_coin(c["price"].to_numpy(float), c["F"].to_numpy(), c["K"].to_numpy(),
                               c["T"].to_numpy(), c["is_call"].to_numpy())
        iv[cand], ivr[cand] = res.sigma, res.reason
    df["iv"], df["iv_reason"] = iv, ivr
    reason[cand & (ivr != "ok")] = "iv_" + ivr[cand & (ivr != "ok")].astype(str)
    df["drop_reason"] = reason
    ok = reason == ""
    df["delta"] = np.nan
    if ok.any():
        o = df[ok]
        df.loc[ok, "delta"] = black76.delta(o["F"].to_numpy(), o["K"].to_numpy(), o["T"].to_numpy(),
                                            o["iv"].to_numpy(), o["is_call"].to_numpy())
    df["rv_24h"] = realized_vol(df["t"].to_numpy(), perp)
    df["direction_sign"] = np.where(df["direction"] == "buy", 1, -1)
    df["deribit_iv"] = df["iv_pct"] / 100.0   # cross-check only, never a feature or target
    return df


def trailing_fit(t_query: np.ndarray, t_pool: np.ndarray, x_pool: np.ndarray, y_pool: np.ndarray,
                 x0: float, window_ms: int, min_each_side: int) -> tuple[np.ndarray, np.ndarray]:
    """OLS fit y = a + b x on pool points with t_pool in [t - window, t), evaluated at x0, per query t.

    Math: with sums n, Sx, Sxx, Sy, Sxy over the window, b = (n Sxy - Sx Sy) / (n Sxx - Sx^2),
    a = (Sy - b Sx) / n, fitted value a + b x0. Sums come from cumulative sums and two binary
    searches per query (left edge inclusive, right edge t excluded: strictly before t).
    NaN unless >= min_each_side points have x < x0 and >= min_each_side have x >= x0, so the
    value at x0 is an interpolation. t_pool must be sorted. Returns (fitted value, n points).
    """
    tq = np.asarray(t_query, dtype=np.int64)
    if not len(t_pool):
        return np.full(len(tq), np.nan), np.zeros(len(tq), np.int64)
    xc = np.asarray(x_pool, float) - x0          # centred: fitted value at x0 is the intercept
    y = np.asarray(y_pool, float)
    def cs(v):
        return np.concatenate([[0.0], np.cumsum(v)])
    S1, Sx, Sxx, Sy, Sxy = cs(np.ones_like(xc)), cs(xc), cs(xc * xc), cs(y), cs(xc * y)
    Nlo, Nhi = cs(xc < 0), cs(xc >= 0)
    lo = np.searchsorted(t_pool, tq - window_ms, side="left")
    hi = np.searchsorted(t_pool, tq, side="left")
    n, sx, sxx, sy, sxy = (S[hi] - S[lo] for S in (S1, Sx, Sxx, Sy, Sxy))
    ok = ((Nlo[hi] - Nlo[lo]) >= min_each_side) & ((Nhi[hi] - Nhi[lo]) >= min_each_side)
    den = n * sxx - sx * sx
    ok &= den > 1e-14 * np.maximum(n, 1) ** 2
    b = np.where(ok, (n * sxy - sx * sy) / np.where(ok, den, 1.0), np.nan)
    a = np.where(ok, (sy - b * sx) / np.where(ok, n, 1.0), np.nan)
    return a, n.astype(np.int64)


def _sparse_table(x: np.ndarray, op) -> list[np.ndarray]:
    """Levels of a sparse table: level j holds op over x[i : i + 2^j]."""
    levels = [x]
    j = 1
    while (1 << j) <= len(x):
        prev = levels[-1]
        h = 1 << (j - 1)
        levels.append(op(prev[:-h], prev[h:]))
        j += 1
    return levels


def _range_op(levels: list[np.ndarray], op, lo: np.ndarray, hi: np.ndarray, fill: float) -> np.ndarray:
    """op over x[lo:hi] per query (hi exclusive); fill where the range is empty."""
    n = hi - lo
    out = np.full(len(lo), fill)
    ok = n > 0
    if not ok.any():
        return out
    j = np.floor(np.log2(np.where(ok, n, 1))).astype(int)
    for jj in np.unique(j[ok]):
        m = ok & (j == jj)
        lv = levels[jj]
        out[m] = op(lv[lo[m]], lv[hi[m] - (1 << jj)])
    return out


def trailing_quadfit(t_query: np.ndarray, x_query: np.ndarray, t_pool: np.ndarray,
                     x_pool: np.ndarray, y_pool: np.ndarray, window_ms: int, min_n: int,
                     max_cond: float = SMILE_MAX_COND, return_coefs: bool = False):
    """Least-squares y = c0 + c1 x + c2 x^2 on pool points with t_pool in [t - window, t), at x_query.

    Math: normal equations A c = r with A_ij = sum x^(i+j), r_i = sum y x^i (i, j = 0..2), the
    window sums from cumulative sums (left edge inclusive, t excluded: strictly before t).
    NaN unless n >= min_n, cond(A) < max_cond, and min x <= x_query <= max x over the window
    (interpolation only; a quadratic is not extrapolated). t_pool must be sorted.
    Returns (prediction, n points), plus the coefficients (c0, c1, c2) as an (n, 3) array if
    return_coefs (NaN wherever the prediction is NaN).
    """
    tq = np.asarray(t_query, dtype=np.int64)
    xq = np.asarray(x_query, float)
    out = np.full(len(tq), np.nan)
    coefs = np.full((len(tq), 3), np.nan)
    def ret(n):
        return (out, n, coefs) if return_coefs else (out, n)
    if not len(t_pool):
        return ret(np.zeros(len(tq), np.int64))
    x, y = np.asarray(x_pool, float), np.asarray(y_pool, float)
    def cs(v):
        return np.concatenate([[0.0], np.cumsum(v)])
    P = [cs(x ** p) for p in range(5)]
    R = [cs(y * x ** p) for p in range(3)]
    lo = np.searchsorted(t_pool, tq - window_ms, side="left")
    hi = np.searchsorted(t_pool, tq, side="left")
    n = (hi - lo).astype(np.int64)
    xmin = _range_op(_sparse_table(x, np.minimum), np.minimum, lo, hi, np.inf)
    xmax = _range_op(_sparse_table(x, np.maximum), np.maximum, lo, hi, -np.inf)
    ok = (n >= min_n) & (xq >= xmin) & (xq <= xmax)
    if not ok.any():
        return ret(n)
    lo_o, hi_o = lo[ok], hi[ok]
    m = [P[p][hi_o] - P[p][lo_o] for p in range(5)]
    A = np.stack([np.stack([m[i + j] for j in range(3)], -1) for i in range(3)], -2)
    r = np.stack([R[i][hi_o] - R[i][lo_o] for i in range(3)], -1)
    good = np.linalg.cond(A) < max_cond
    pred = np.full(len(lo_o), np.nan)
    cf = np.full((len(lo_o), 3), np.nan)
    if good.any():
        c = np.linalg.solve(A[good], r[good][..., None])[..., 0]
        xg = xq[ok][good]
        pred[good] = c[:, 0] + c[:, 1] * xg + c[:, 2] * xg * xg
        cf[good] = c
    out[ok] = pred
    coefs[ok] = cf
    return ret(n)


def add_trailing_features(df: pd.DataFrame, atm_window_ms: int = ATM_WINDOW_MS,
                          atm_min_each_side: int = ATM_MIN_EACH_SIDE) -> pd.DataFrame:
    """Baseline ATM IV, target, RR25 and smile benchmark per expiry from earlier trades (one currency).

    Pool = query rows = population rows (drop_reason == '', or all rows if there is no such
    column). Fits in trailing_fit; parameters at the top of this module.
    """
    df = df.copy()
    for col in ("baseline_atm_iv", "n_atm", "iv_25c", "iv_25p", "smile_iv", "n_smile",
                "smile_a", "smile_b", "smile_c"):
        df[col] = np.nan
    pop = df if "drop_reason" not in df else df[df["drop_reason"] == ""]
    pop = pop.sort_values(["expiry_ms", "t"], kind="stable")
    for _, g in pop.groupby("expiry_ms"):
        t = g["t"].to_numpy(np.int64)
        band = (g["k"].abs() / np.sqrt(g["T"]) <= ATM_BAND).to_numpy()
        atm, n_atm = trailing_fit(t, t[band], g["k"].to_numpy()[band], g["iv"].to_numpy()[band],
                                  0.0, atm_window_ms, atm_min_each_side)
        df.loc[g.index, "baseline_atm_iv"], df.loc[g.index, "n_atm"] = atm, n_atm
        d = g["delta"].to_numpy()
        lo_d, hi_d = RR_DELTA_BAND
        for col, sel, x0 in (("iv_25c", g["is_call"].to_numpy() & (d >= lo_d) & (d <= hi_d), 0.25),
                             ("iv_25p", ~g["is_call"].to_numpy() & (-d >= lo_d) & (-d <= hi_d), -0.25)):
            v, _ = trailing_fit(t, t[sel], d[sel], g["iv"].to_numpy()[sel], x0, RR_WINDOW_MS,
                                RR_MIN_EACH_SIDE)
            df.loc[g.index, col] = v
        sm, n_sm, cf = trailing_quadfit(t, g["k"].to_numpy(), t, g["k"].to_numpy(),
                                        g["iv"].to_numpy(), SMILE_WINDOW_MS, SMILE_MIN_N,
                                        return_coefs=True)
        # A fitted parabola can leave the range of valid vols (29 of 3.1M fits were <= 0); a
        # prediction outside the IV solver's bracket [SIGMA_LO, SIGMA_HI] is treated as none.
        valid = (sm >= SIGMA_LO) & (sm <= SIGMA_HI)
        sm = np.where(valid, sm, np.nan)
        cf[~valid] = np.nan
        df.loc[g.index, "smile_iv"], df.loc[g.index, "n_smile"] = sm, n_sm
        df.loc[g.index, ["smile_a", "smile_b", "smile_c"]] = cf
    df["rr25"] = df["iv_25c"] - df["iv_25p"]
    df["target"] = df["iv"] - df["baseline_atm_iv"]
    df["smile_resid"] = df["iv"] - df["smile_iv"]
    return df


FEATURES = ["k", "T", "baseline_atm_iv", "rv_24h", "rr25", "direction_sign"]
OUT_COLS = (["trade_id", "currency", "instrument_name", "t", "expiry_ms", "K", "is_call", "price",
             "amount", "F", "forward_method", "basis_age_ms", "perp_age_ms", "index_price", "iv",
             "delta", "n_atm", "iv_25c", "iv_25p", "deribit_iv", "target", "smile_iv", "n_smile",
             "smile_a", "smile_b", "smile_c", "smile_resid"] + FEATURES)


def build_chunk(trades: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    """stage1 + trailing features on in-memory inputs (all rows, including lookback and dropped)."""
    perp, futs = split_bars(bars)
    return add_trailing_features(stage1(trades, perp, futs))


def build(start: dt.date, end: dt.date, chunk_days: int = 7, cutoff_ms: int | None = None):
    """Stage 1 for UTC days [start, end], both currencies. Returns (stage-1 population, waterfall).

    stage1 runs per chunk of trades [c0, c1) with bars from c0 - LOOKBACK_BARS_MS (forward and
    realized vol need only bars at or before each trade). The trailing fits then run once per
    currency over the whole population, so chunk edges never cut a window.
    """
    from src.db.connection import connect
    out, wf = [], []
    day_ms = 86_400_000
    t_start = int(dt.datetime(start.year, start.month, start.day, tzinfo=dt.timezone.utc).timestamp() * 1000)
    t_end = int(dt.datetime(end.year, end.month, end.day, tzinfo=dt.timezone.utc).timestamp() * 1000) + day_ms
    if cutoff_ms is not None:
        t_end = min(t_end, cutoff_ms)   # trades arriving during the build are left out consistently
    with connect() as conn:
        for ccy in ("BTC", "ETH"):
            c0, parts = t_start, []
            while c0 < t_end:
                c1 = min(c0 + chunk_days * day_ms, t_end)
                trades, bars = load_inputs(conn, ccy, c0, c1, lookback_trades_ms=0)
                if len(trades):
                    perp, futs = split_bars(bars)
                    res = stage1(trades, perp, futs)
                    wf.append(res.groupby("drop_reason").size().rename(ccy))
                    parts.append(res[res["drop_reason"] == ""])
                print(f"{ccy} {dt.datetime.fromtimestamp(c0 / 1000, dt.timezone.utc):%Y-%m-%d}: "
                      f"{len(trades)} trades", flush=True)
                c0 = c1
            if parts:
                out.append(pd.concat(parts, ignore_index=True).assign(currency=ccy))
    stage1_pop = pd.concat(out, ignore_index=True).drop(columns=["drop_reason"])
    waterfall = pd.concat(wf, axis=1).T.groupby(level=0).sum().T.fillna(0).astype(int)
    return stage1_pop, waterfall


def finish(stage1_pop: pd.DataFrame, **kw) -> pd.DataFrame:
    """Trailing features per currency over the whole stage-1 population; OUT_COLS only."""
    return pd.concat([add_trailing_features(g, **kw) for _, g in stage1_pop.groupby("currency")],
                     ignore_index=True)[OUT_COLS]


MONEYNESS_EDGES = [-np.inf, -1.0, -0.5, -0.2, 0.2, 0.5, 1.0, np.inf]   # k / sqrt(T)
EXCLUDED_SQL = """
SELECT i.base_currency AS currency,
       count(*) FILTER (WHERE t.block_trade_id IS NOT NULL) AS block,
       count(*) FILTER (WHERE t.block_trade_id IS NULL AND t.combo_id IS NOT NULL) AS combo,
       count(*) FILTER (WHERE t.block_trade_id IS NULL AND t.combo_id IS NULL
                          AND t.liquidation IS NOT NULL) AS liquidation,
       count(*) FILTER (WHERE t.block_trade_id IS NULL AND t.combo_id IS NULL AND t.liquidation IS NULL
                          AND t.exchange_ts_ms > i.expiration_ts_ms) AS post_expiry,
       count(*) AS all_option_trades
FROM trades t JOIN instruments i USING (instrument_id)
WHERE i.kind = 'option' AND t.exchange_ts_ms >= %(t0)s AND t.exchange_ts_ms < %(t1)s
GROUP BY 1
"""


def dist(x: pd.Series) -> dict:
    """Median, IQR and p1/p99 of a series in vol points."""
    q = (x * 100).quantile([0.01, 0.25, 0.5, 0.75, 0.99])
    return {"n": int(x.notna().sum()), "median": q[0.5], "p25": q[0.25], "p75": q[0.75],
            "iqr": q[0.75] - q[0.25], "p1": q[0.01], "p99": q[0.99]}


def validate_forward(conn, cutoff_ms: int) -> pd.DataFrame:
    """Our forward vs Deribit's underlying_price on live quote snapshots (one row per run and expiry).

    Same construction as for trades, evaluated at each quote row's exchange_ts_ms with the row's
    index_price as the tau = 0 anchor. Error in bps of Deribit's F, by our forward method.
    """
    rows = []
    for ccy in ("BTC", "ETH"):
        cur = conn.execute(
            "SELECT q.run_id, max(q.exchange_ts_ms) AS t, i.expiration_ts_ms AS expiry_ms, "
            "percentile_cont(0.5) WITHIN GROUP (ORDER BY q.underlying_price) AS f_deribit, "
            "percentile_cont(0.5) WITHIN GROUP (ORDER BY q.index_price) AS index_price, "
            "min(q.underlying_index) AS src "
            "FROM option_quotes q JOIN instruments i USING (instrument_id) "
            "JOIN collector_runs r USING (run_id) WHERE r.status = 'ok' AND i.base_currency = %(c)s "
            "AND i.expiration_ts_ms - q.exchange_ts_ms >= 86400000 AND q.exchange_ts_ms < %(cut)s "
            "GROUP BY 1, 3", {"c": ccy, "cut": cutoff_ms})
        q = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
        t0, t1 = int(q["t"].min()), int(q["t"].max()) + 1
        _, bars = load_inputs(conn, ccy, t0, t1)
        perp, futs = split_bars(bars)
        fw = forward(q["t"].to_numpy(np.int64), q["expiry_ms"].to_numpy(np.int64),
                     q["index_price"].to_numpy(float), perp, futs)
        q["F"], q["method"] = fw["F"].to_numpy(), fw["method"].to_numpy()
        q["err_bps"] = (q["F"] / q["f_deribit"] - 1) * 1e4
        q["deribit_syn"] = q["src"].str.startswith("SYN")
        q["currency"] = ccy
        rows.append(q)
    v = pd.concat(rows, ignore_index=True)
    return (v.groupby(["currency", "method"])["err_bps"]
            .agg(n="size", median="median", med_abs=lambda s: s.abs().median(),
                 p99_abs=lambda s: s.abs().quantile(0.99)).reset_index())


def main() -> None:
    from src.db.connection import REPO_ROOT, connect
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", type=dt.date.fromisoformat, default=dt.date(2025, 11, 28))
    ap.add_argument("--end", type=dt.date.fromisoformat,
                    default=dt.datetime.now(dt.timezone.utc).date())
    ap.add_argument("--out-dir", default=None, help="default data/phase2")
    ap.add_argument("--reuse-stage1", action="store_true",
                    help="no database access: read stage1.parquet and the stage-1 reports saved "
                         "with it (waterfall, forward check), so reports match the dataset")
    args = ap.parse_args()
    res_dir = REPO_ROOT / "results"
    import pathlib
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else REPO_ROOT / "data" / "phase2"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "vol_dataset.parquet"
    pd.set_option("display.width", 200)

    # Stage-1 reports are computed once, at build time, with the same cutoff as the trades, and
    # saved next to stage1.parquet; --reuse-stage1 reads them instead of re-querying the database
    # (re-querying counted trades that arrived after the build, so reports drifted from the data).
    if args.reuse_stage1:
        st1 = pd.read_parquet(out_dir / "stage1.parquet")
        waterfall = pd.read_csv(out_dir / "stage1_waterfall.csv", index_col=0)
        fwd_check = pd.read_csv(out_dir / "stage1_forward_check.csv")
    else:
        cutoff = int(dt.datetime.now(dt.timezone.utc).timestamp() * 1000)
        st1, wf = build(args.start, args.end, cutoff_ms=cutoff)
        t0 = int(dt.datetime.combine(args.start, dt.time(), dt.timezone.utc).timestamp() * 1000)
        t1 = min(cutoff, int(dt.datetime.combine(args.end, dt.time(), dt.timezone.utc).timestamp()
                             * 1000) + 86_400_000)
        with connect() as conn:
            excl = pd.DataFrame(conn.execute(EXCLUDED_SQL, {"t0": t0, "t1": t1}).fetchall(),
                                columns=["currency", "block", "combo", "liquidation", "post_expiry",
                                         "all_option_trades"]).set_index("currency").T
            fwd_check = validate_forward(conn, cutoff)
        waterfall = pd.concat([excl, wf.rename(index={"": "kept"})]).fillna(0).astype(int)
        st1.to_parquet(out_dir / "stage1.parquet", index=False)
        waterfall.to_csv(out_dir / "stage1_waterfall.csv")
        fwd_check.to_csv(out_dir / "stage1_forward_check.csv", index=False)
    pop = finish(st1)
    print("\nWaterfall (trades):\n" + waterfall.to_string())

    pop["t_utc"] = pd.to_datetime(pop["t"], unit="ms", utc=True)
    pop["expiry"] = pd.to_datetime(pop["expiry_ms"], unit="ms", utc=True)
    pop.to_parquet(out, index=False)
    print(f"\nsaved {out}: {len(pop)} rows")

    summ = []
    for name, g in [("ALL", pop)] + list(pop.groupby("currency")):
        r = {"currency": name, "rows": len(g),
             "missing_baseline_share": g["baseline_atm_iv"].isna().mean(),
             "missing_rr25_share": g["rr25"].isna().mean(),
             "missing_rv_share": g["rv_24h"].isna().mean()}
        r.update({f"target_{k}": v for k, v in dist(g["target"]).items()})
        r["iv_minus_deribit_med_abs_vp"] = ((g["iv"] - g["deribit_iv"]).abs() * 100).median()
        summ.append(r)
    summ = pd.DataFrame(summ)
    pop["m_bucket"] = pd.cut(pop["k"] / np.sqrt(pop["T"]), MONEYNESS_EDGES)
    by_m = pd.DataFrame([{"currency": c, "bucket": str(b), **dist(g["target"]),
                          "rows": len(g), "missing_baseline_share": g["baseline_atm_iv"].isna().mean()}
                         for (c, b), g in pop.groupby(["currency", "m_bucket"], observed=True)])
    methods = pop.groupby(["currency", "forward_method"]).size().unstack(fill_value=0)

    summ.to_csv(res_dir / "phase2_dataset_summary.csv", index=False, float_format="%.6g")
    by_m.to_csv(res_dir / "phase2_target_by_moneyness.csv", index=False, float_format="%.6g")
    waterfall.to_csv(res_dir / "phase2_dataset_waterfall.csv")
    fwd_check.to_csv(res_dir / "phase2_forward_check.csv", index=False, float_format="%.6g")
    print("\nSummary (target in vol points):\n" + summ.round(4).T.to_string())
    print("\nTarget by k / sqrt(T) bucket (vol points):\n" + by_m.round(3).to_string(index=False))
    print("\nForward method counts:\n" + methods.to_string())
    print("\nbasis age (s) quantiles:", (pop["basis_age_ms"] / 1000).quantile([.5, .9, .99]).round(1).to_dict())
    print("perp age (s) quantiles:", (pop["perp_age_ms"] / 1000).quantile([.5, .9, .99]).round(1).to_dict())
    print("\nForward vs Deribit underlying_price on live quotes (bps):\n" + fwd_check.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
