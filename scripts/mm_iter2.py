"""Phase 4 iteration 2 (docs/phase4_results.md section 6): vol re-mark diagnosis, sensitivity grid,
selection of the final configuration and the settings freeze. Development months 2025-12 to
2026-10 only.

    .venv\\Scripts\\python.exe -u -m scripts.mm_iter2              # all runs, 2 processes at a time
    .venv\\Scripts\\python.exe -u -m scripts.mm_iter2 run <name>   # one run
    .venv\\Scripts\\python.exe -m scripts.mm_iter2 diag            # re-mark diagnosis (needs the d_ runs)
    .venv\\Scripts\\python.exe -m scripts.mm_iter2 grid            # grid table, selection, frozen config

Runs (data/phase4/runs_iter2/):
- d_smile_iter1, d_mlp_iter1: iteration-1 settings (engine.ITER1), no overlay, with daily position
  snapshots, for the diagnosis. Must reproduce the committed iteration-1 totals.
- g_mlp_<overlay>_h<h>_<fee>: mlp, overlay none | skip, half-spread 0.5 | 1 | 2 | 4 vol points,
  fee tier std (option maker 0.0003 coin capped 12.5%, perpetual taker 3.5 bps) | vip1 (option
  maker 0.00025 capped 10.42%, perpetual taker 3 bps); every other setting = iteration 2 defaults.
"""
from __future__ import annotations

import dataclasses
import gc
import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from scripts.mm_base_run import common_events, fair_value
from src.db.connection import REPO_ROOT
from src.features import toxic_folds as tf
from src.features.forward import asof
from src.mm import data as md
from src.mm import engine as en
from src.mm import funding as mf
from src.pricing.implied_vol import implied_vol_coin

RUNS = REPO_ROOT / "data" / "phase4" / "runs_iter2"
RES = REPO_ROOT / "results"
H_GRID = (0.5, 1.0, 2.0, 4.0)
FEES = {"std": {"option_fee": tf.STANDARD, "perp_taker": 0.00035},
        "vip1": {"option_fee": tf.VIP1, "perp_taker": 0.00030}}
LINES = ("spread", "adverse", "hedging", "fees", "funding")
SEL_TRAIN = ("2025-12", "2026-09")      # selection: not worse than the median total over these months
SEL_PICK = "2026-10"                    # then the highest total in this month


STRATS = ("mark", "mlp")
PRIOR = REPO_ROOT / "data" / "phase4" / "mark_prior.parquet"


def configs() -> dict[str, tuple[str, en.Settings]]:
    out = {"d_smile_iter1": ("smile", dataclasses.replace(en.ITER1, snapshots=True)),
           "d_mlp_iter1": ("mlp", dataclasses.replace(en.ITER1, snapshots=True)),
           "d_mark_iter1_prior": ("mark", en.ITER1)}
    for st in STRATS:
        for ov in ("none", "skip"):
            for h in H_GRID:
                for fee, kw in FEES.items():
                    out[f"g_{st}_{ov}_h{h:g}_{fee}"] = (st, en.Settings(overlay=ov, h_vp=h, **kw))
    return out


def prep() -> None:
    """Deribit mark IV strictly before each event (src/mm/data.prior_mark), keyed by event row."""
    ev = common_events()
    pm = md.prior_mark(ev, mark_iv_table())
    pm["row"] = ev["row"].to_numpy()
    pm.to_parquet(PRIOR)
    age = (ev["t"] - pm["mark_t_prior"])[pm["mark_t_prior"] >= 0] / 60_000
    print(f"events {len(ev)}, with a prior mark within 1 h: {np.isfinite(pm['mark_iv_prior']).mean():.3f}, "
          f"age median {age.median():.1f} min, 90% {age.quantile(0.9):.1f} min")


def fair_value2(ev: pd.DataFrame, strategy: str) -> np.ndarray:
    """mark: Deribit mark IV of the latest same-strike trade strictly before the order (at most
    1 h old) priced at the order's forward and T; NaN (no quote) if none. Others: as before."""
    if strategy != "mark":
        return fair_value(ev, strategy)
    pm = pd.read_parquet(PRIOR).set_index("row")["mark_iv_prior"]
    iv = ev["row"].map(pm).to_numpy(float)
    return en.coin_value(ev["F0"], ev["K"], ev["T"], iv, ev["is_call"])


ENGINE_COLS = ["t", "side", "currency", "instrument_name", "K", "is_call", "expiry_ms", "F0", "T", "smile_iv",
               "price", "amount", "p0", "iv_60", "F_60m", "F_60s", "score_gbm_qt", "qt_thr"]


def run_one(name: str) -> dict:
    strategy, s = configs()[name]
    ev = common_events()                               # runs the no-lookahead checks on the full table
    fv = fair_value2(ev, strategy)
    if os.environ.get("MM_TRIM", "1") == "1":          # keep only what the engine reads (memory)
        ev = ev[ENGINE_COLS].astype({"currency": "category", "instrument_name": "category"})
        gc.collect()
    perp = {c: md.perp_series(c) for c in ("BTC", "ETH")}
    sm = md.smile_table()
    marker = md.Marker(sm, perp)
    del sm
    delivery = pickle.load(open(REPO_ROOT / "data" / "phase4" / "delivery_prices.pkl", "rb"))
    funding = {c: mf.hourly_rate(c) for c in ("BTC", "ETH")}
    t0 = time.time()
    r = en.Replay(ev, fv, s, perp, marker, delivery, md.risk_params(), funding)
    r.run(md.ms(md.END))
    lines, daily = r.summary()
    RUNS.mkdir(parents=True, exist_ok=True)
    lines.to_parquet(RUNS / f"{name}_lines.parquet")
    daily.to_parquet(RUNS / f"{name}_daily.parquet")
    pd.DataFrame(r.fill_rec, columns=["j", "q", "px"]).to_parquet(RUNS / f"{name}_fills.parquet")
    if s.snapshots:
        pickle.dump(r.snaps, open(RUNS / f"{name}_snaps.pkl", "wb"))
    out = {"name": name, "strategy": strategy, "quotable": int(np.isfinite(fv).sum()), "overlay": s.overlay, "h_vp": s.h_vp,
           "fee": "vip1" if s.option_fee == tf.VIP1 else "std", "fills": len(r.fills),
           **{f"blocked_{k}": v for k, v in r.blocked.items()}, "improved": r.n_improved,
           "hedges": r.n_hedges, "hedge_usd": r.hedge_usd, "seconds": round(time.time() - t0)}
    out.update(en.decompose(lines, daily))
    out.update(en.metrics(daily))
    import psutil
    out["peak_private_gb"] = round(psutil.Process().memory_info().peak_pagefile / 2 ** 30, 2)
    pd.DataFrame([out]).to_csv(RUNS / f"{name}_summary.csv", index=False)
    return out


def monthly_totals(name: str) -> pd.Series:
    daily = pd.read_parquet(RUNS / f"{name}_daily.parquet")
    month = pd.to_datetime(daily["t"] - 1, unit="ms").dt.strftime("%Y-%m")     # 00:00 closes the day before
    ends = daily.groupby(month)["W"].last()
    tot = ends.diff()
    tot.iloc[0] = ends.iloc[0] - daily["W"].iloc[0]
    return tot[tot.index >= "2025-12"]


# ---------- diagnosis: Deribit mark marking and vol markouts ----------

def mark_iv_table() -> pd.DataFrame:
    """Trade-level Deribit mark IV: mark price of each Phase 2 population trade, solved with the
    trade's forward F, K, T (Black-76 on the forward, r = 0, as Deribit). Cached."""
    path = REPO_ROOT / "data" / "phase4" / "mark_iv.parquet"
    if path.exists():
        return pd.read_parquet(path)
    v = pd.read_parquet(REPO_ROOT / "data" / "phase2" / "vol_dataset.parquet",
                        columns=["trade_id", "currency", "t", "expiry_ms", "K", "is_call", "F", "T"])
    m = pd.read_parquet(REPO_ROOT / "data" / "phase3" / "trade_mark_price.parquet")
    v = v.merge(m, on="trade_id", how="inner")
    res = implied_vol_coin(v["mark_price"].to_numpy(), v["F"].to_numpy(), v["K"].to_numpy(),
                           v["T"].to_numpy(), v["is_call"].to_numpy())
    v["mark_iv"] = np.asarray(res.sigma, float)
    v = v[np.isfinite(v["mark_iv"])].sort_values(["currency", "expiry_ms", "K", "t"], kind="stable")
    v = v[["currency", "expiry_ms", "K", "t", "mark_iv"]].reset_index(drop=True)
    v.to_parquet(path)
    return v


class MarkLookup:
    """Latest trade-level mark IV of the same (currency, expiry, strike) with t' in a window.
    Calls and puts of one strike share the mark IV (Deribit marks both from one smile)."""

    def __init__(self, mk: pd.DataFrame):
        self.g = {}
        for (c, e, k), g in mk.groupby(["currency", "expiry_ms", "K"], sort=False):
            self.g[(c, int(e), float(k))] = (g["t"].to_numpy(np.int64), g["mark_iv"].to_numpy(float))

    def at(self, c: str, e: int, k: float, t: int, after: int | None = None) -> tuple[float, int]:
        """(mark IV, its trade time) of the latest trade with t' <= t (and t' > after if given)."""
        tt, iv = self.g.get((c, int(e), float(k)), (None, None))
        if tt is None:
            return np.nan, -1
        i = np.searchsorted(tt, t, side="right") - 1
        if i < 0 or (after is not None and tt[i] <= after):
            return np.nan, -1
        return float(iv[i]), int(tt[i])


def revalue(name: str, look: MarkLookup) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily USD equity of the same book (same trades) under our smile marks (as replayed) and
    under Deribit trade-level mark IV (latest same-strike trade at or before the mark; our IV
    where the strike never traded). Forward: our marked forward ratio x perpetual price."""
    snaps = pickle.load(open(RUNS / f"{name}_snaps.pkl", "rb"))
    rows = []
    for sn in snaps:
        t, c, p = sn["t"], sn["currency"], sn["p"]
        base = sn["cash"] + sn["inv"] - sn["N"] / p
        n = sn["n"]
        if len(n):
            F, T = sn["ratio"] * p, (sn["expiry_ms"] - t) / en.YEAR_MS
            v_ours = en.coin_value(F, sn["K"], T, sn["iv"], sn["is_call"])
            mk = np.array([look.at(c, e, k, t) for e, k in zip(sn["expiry_ms"], sn["K"])], dtype=object)
            miv = mk[:, 0].astype(float)
            age = (t - mk[:, 1].astype(np.int64)) / 3_600_000
            vega = np.abs(n) * np.asarray(en.greeks_b76(F, sn["K"], np.maximum(T, 1e-9), sn["iv"], sn["is_call"])["vega_vp"])
            has = np.isfinite(miv)
            v_mark = en.coin_value(F, sn["K"], T, np.where(has, miv, sn["iv"]), sn["is_call"])
            W_ours, W_mark = p * (base + n @ v_ours), p * (base + n @ v_mark)
            cov = vega[has].sum() / vega.sum() if vega.sum() > 0 else np.nan
            med_age = float(np.median(age[has])) if has.any() else np.nan
            ivgap = float(np.average((miv - sn["iv"])[has] * 100, weights=vega[has])) if vega[has].sum() > 0 else np.nan
        else:
            W_ours = W_mark = p * base
            cov = med_age = ivgap = np.nan
        rows.append({"t": t, "currency": c, "W_ours": W_ours, "W_mark": W_mark, "vega_share_marked": cov,
                     "median_mark_age_h": med_age, "vega_wtd_markiv_minus_ours_vp": ivgap})
    d = pd.DataFrame(rows).groupby("t")[["W_ours", "W_mark"]].sum().reset_index()
    return d, pd.DataFrame(rows)


def markouts(name: str, strategy: str, look: MarkLookup, ev: pd.DataFrame, marker) -> pd.DataFrame:
    """Per fill: fill IV (our fill price solved at the order's forward), Deribit mark IV at the
    fill (the order's own record) and after 5 min, 1 h, 1 day (latest same-strike trade in
    (t, t + h]; NaN if none), and our marking smile at t + h. Signed for us: + = good,
    markout_h = sign(q) x (IV_later - fill IV) x 100 vol points."""
    f = pd.read_parquet(RUNS / f"{name}_fills.parquet")
    e = ev.iloc[f["j"].to_numpy()].reset_index(drop=True)
    sgn = np.sign(f["q"].to_numpy())
    F0, K, T, call = e["F0"].to_numpy(), e["K"].to_numpy(), e["T"].to_numpy(), e["is_call"].to_numpy()
    fill_iv = np.asarray(implied_vol_coin(f["px"].to_numpy(), F0, K, T, call).sigma, float)
    mark0 = np.asarray(implied_vol_coin(e["mark"].to_numpy(), F0, K, T, call).sigma, float)
    d = np.abs(np.asarray(en.greeks_b76(F0, K, T, e["smile_iv"].to_numpy(), call)["delta"]))
    out = pd.DataFrame({"strategy": strategy, "t": e["t"], "currency": e["currency"], "q": f["q"],
                        "abs_delta": d, "edge_vs_mark0": sgn * (mark0 - fill_iv) * 100,
                        "edge_vs_smile0": sgn * (e["smile_iv"].to_numpy() - fill_iv) * 100})
    t = e["t"].to_numpy(np.int64)
    perp = {c: md.perp_series(c) for c in ("BTC", "ETH")}
    for lab, h in (("5m", 300_000), ("1h", 3_600_000), ("1d", 86_400_000)):
        mk = np.array([look.at(c, ex, k, tt + h, after=tt)[0] for c, ex, k, tt in
                       zip(e["currency"], e["expiry_ms"], K, t)], float)
        out[f"mark_{lab}"] = sgn * (mk - fill_iv) * 100
        sm = np.full(len(e), np.nan)
        for c in ("BTC", "ETH"):
            sel = (e["currency"] == c).to_numpy()
            ph = asof(*perp[c], t[sel] + h)[0]
            sm[sel] = marker.iv(c, e["expiry_ms"].to_numpy()[sel], K[sel], t[sel] + h, ph)[0]
        out[f"smile_{lab}"] = sgn * (sm - fill_iv) * 100
    return out


def summarize_markouts(m: pd.DataFrame) -> pd.DataFrame:
    """Mean signed markout (vol points) with a day-clustered standard error, by strategy and
    |delta| bucket, for the mark- and smile-based horizons and the edge at the fill."""
    m = m.copy()
    m["bucket"] = pd.cut(m["abs_delta"], [0, 0.1, 0.25, 0.4, 1.0], labels=["<0.10", "0.10-0.25", "0.25-0.40", ">=0.40"],
                         include_lowest=True).astype(str)
    m["day"] = m["t"] // 86_400_000
    cols = ["edge_vs_mark0", "edge_vs_smile0", "mark_5m", "mark_1h", "mark_1d", "smile_5m", "smile_1h", "smile_1d"]
    rows = []
    for key, g in list(m.groupby(["strategy", "bucket"])) + [((s, "all"), g) for s, g in m.groupby("strategy")]:
        r = {"strategy": key[0], "bucket": key[1], "fills": len(g)}
        for c in cols:
            x = g[[c, "day"]].dropna()
            r[f"{c}_n"] = len(x)
            r[f"{c}_mean"] = x[c].mean()
            dm = x.groupby("day")[c].agg(["sum", "count"])
            # cluster SE of the mean: sqrt(sum_d (S_d - n_d mean)^2) / n
            r[f"{c}_se"] = np.sqrt(((dm["sum"] - dm["count"] * x[c].mean()) ** 2).sum()) / max(len(x), 1)
        rows.append(r)
    return pd.DataFrame(rows)


def diag() -> None:
    mk = mark_iv_table()
    look = MarkLookup(mk)
    ev = common_events()
    perp = {c: md.perp_series(c) for c in ("BTC", "ETH")}
    sm = md.smile_table()
    marker = md.Marker(sm, perp)
    del sm
    rev, mko = [], []
    for name, strat in (("d_smile_iter1", "smile"), ("d_mlp_iter1", "mlp")):
        summ = pd.read_csv(RUNS / f"{name}_summary.csv").iloc[0]
        d, per = revalue(name, look)
        daily = pd.read_parquet(RUNS / f"{name}_daily.parquet")
        assert np.allclose(d["W_ours"].to_numpy(), daily["W"].to_numpy(), rtol=0, atol=1.0), "snapshot revaluation"
        flows = sum(summ[k] for k in LINES)
        dw_o, dw_m = d["W_ours"].diff().dropna(), d["W_mark"].diff().dropna()
        rev.append({"strategy": strat, "total_ours": d["W_ours"].iloc[-1] - d["W_ours"].iloc[0],
                    "total_mark": d["W_mark"].iloc[-1] - d["W_mark"].iloc[0],
                    "residual_ours": d["W_ours"].iloc[-1] - d["W_ours"].iloc[0] - flows,
                    "residual_mark": d["W_mark"].iloc[-1] - d["W_mark"].iloc[0] - flows,
                    "end_inventory_ours_minus_mark": d["W_ours"].iloc[-1] - d["W_mark"].iloc[-1],
                    "daily_sd_ours": dw_o.std(), "daily_sd_mark": dw_m.std(), "daily_corr": dw_o.corr(dw_m),
                    "vega_share_marked_median": per["vega_share_marked"].median(),
                    "mark_age_h_median": per["median_mark_age_h"].median(),
                    "markiv_minus_ours_vp_median": per["vega_wtd_markiv_minus_ours_vp"].median()})
        mko.append(markouts(name, strat, look, ev, marker))
    rev = pd.DataFrame(rev)
    rev.to_csv(RES / "phase4_iter2_mark_reval.csv", index=False, float_format="%.6g")
    s = summarize_markouts(pd.concat(mko, ignore_index=True))
    s.to_csv(RES / "phase4_iter2_vol_markouts.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(rev.round(1).T.to_string())
    show = ["strategy", "bucket", "fills"] + [f"{c}_mean" for c in ("edge_vs_mark0", "mark_5m", "mark_1h", "mark_1d",
                                                                   "smile_5m", "smile_1h", "smile_1d")]
    print(s[show].round(3).to_string(index=False))
    print(s[["strategy", "bucket"] + [f"{c}_se" for c in ("mark_5m", "mark_1h", "mark_1d")]
            + [f"{c}_n" for c in ("mark_5m", "mark_1h", "mark_1d")]].round(3).to_string(index=False))


# ---------- grid, selection, freeze ----------

def grid() -> None:
    rows = []
    for name, (strategy, s) in configs().items():
        if not name.startswith("g_"):
            continue
        r = pd.read_csv(RUNS / f"{name}_summary.csv").iloc[0].to_dict()
        m = monthly_totals(name)
        r["quoting"] = r["spread"] + r["adverse"] + r["fees"]
        r["total_dec_sep"] = m[(m.index >= SEL_TRAIN[0]) & (m.index <= SEL_TRAIN[1])].sum()
        r["total_oct"] = m.get(SEL_PICK, np.nan)
        rows.append(r)
    g = pd.DataFrame(rows)
    med = g["total_dec_sep"].median()
    g["eligible"] = g["total_dec_sep"] >= med
    best = g[g["eligible"]].sort_values("total_oct", ascending=False).iloc[0]
    g["selected"] = g["name"] == best["name"]
    cols = ["name", "strategy", "overlay", "h_vp", "fee", "quotable", "fills", "total", "quoting", "spread", "adverse", "fees", "hedging",
            "funding", "residual", "total_dec_sep", "total_oct", "eligible", "selected", "sharpe_daily_ann",
            "hedges", "improved", "blocked_unwind_side", "blocked_short_T"]
    g[cols].to_csv(RES / "phase4_iter2_grid.csv", index=False, float_format="%.6g")
    strategy, s = configs()[best["name"]]
    frozen = {"frozen": "2026-12-11", "selected_run": best["name"], "strategy": strategy,
              "rule": f"highest total P&L in {SEL_PICK} among grid configurations whose total over "
                      f"{SEL_TRAIN[0]} to {SEL_TRAIN[1]} is not below the grid median ({med:.0f} USD)",
              "settings": json.loads(json.dumps(dataclasses.asdict(s), default=list))}
    (REPO_ROOT / "config").mkdir(exist_ok=True)
    json.dump(frozen, open(REPO_ROOT / "config" / "phase4_frozen.json", "w"), indent=2)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    k = g.set_index("name")
    print(k[["fills", "total", "quoting", "hedging", "residual", "funding", "total_dec_sep", "total_oct", "eligible",
             "selected"]].assign(**{c: k[c] / 1e3 for c in ("total", "quoting", "hedging", "residual", "funding",
                                                            "total_dec_sep", "total_oct")}).round(0).to_string())
    print("median Dec-Sep", round(med), "selected", best["name"])


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "run":
        r = run_one(sys.argv[2])
        print({k: r[k] for k in ("name", "fills", "total", "seconds")}, flush=True)
        return
    if len(sys.argv) == 2 and sys.argv[1] == "prep":
        prep()
        return
    if len(sys.argv) == 2 and sys.argv[1] == "diag":
        diag()
        return
    if len(sys.argv) == 2 and sys.argv[1] == "grid":
        grid()
        return
    # 2 replays at a time (about 3.8 GB each); if available RAM falls below 1.5 GB, drop to 1 at a
    # time for the rest (running replays are never killed, no new one starts until one finishes).
    import psutil
    todo = [n for n in configs() if not (RUNS / f"{n}_summary.csv").exists()]
    print(f"{len(todo)} runs to do", flush=True)
    procs, limit = [], 2
    while todo or procs:
        procs = [p for p in procs if p.poll() is None]
        avail = psutil.virtual_memory().available / 2 ** 30
        if limit == 2 and avail < 1.5:
            limit = 1
            print(f"{time.strftime('%H:%M:%S')} available RAM {avail:.2f} GB < 1.5 GB: dropping to 1 at a time", flush=True)
        if todo and len(procs) < limit:
            name = todo.pop(0)
            print(f"{time.strftime('%H:%M:%S')} start {name} (running {len(procs) + 1}, avail {avail:.2f} GB)", flush=True)
            procs.append(subprocess.Popen([sys.executable, "-u", "-m", "scripts.mm_iter2", "run", name], cwd=REPO_ROOT))
            time.sleep(90)                         # let it load before judging memory again
        else:
            time.sleep(10)


if __name__ == "__main__":
    main()
