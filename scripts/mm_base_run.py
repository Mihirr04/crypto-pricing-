"""Phase 4 runs: three fair-value strategies x overlay {none, widen, skip} plus the random-skip
control (seeds 0, 1, 2), development months 2025-12 to 2026-10, src/mm/engine.Settings defaults
(iteration 1, docs/phase4_results.md). No sensitivity runs.

    .venv\\Scripts\\python.exe -u -m scripts.mm_base_run                # all runs, 2 processes at a time
    .venv\\Scripts\\python.exe -u -m scripts.mm_base_run smile none      # one run
    .venv\\Scripts\\python.exe -u -m scripts.mm_base_run smile random 1  # random skip, seed 1
    .venv\\Scripts\\python.exe -u -m scripts.mm_base_run report

Writes data/phase4/runs_iter1/<name>_{lines,daily,fills,summary}.* and results/phase4_iter1_*.csv.
The first base run (commit b10bfc0) stays in data/phase4/runs/ and results/phase4_base_*.csv.

Events: Phase 3 orders in the development months with a trailing smile, a Deribit mark and the
MLP fair IV (common to all three strategies, so strategies are compared on the same orders).
Overlay (quote-time GBM score in the top 10% of the previous month's scores): only from 2026-02
(2026-01 has no previous month of scores). Widen: half-spread x 2 on that side; skip: no quote on
that side; random: skip the same number of orders per (month, currency), chosen at random.
"""
from __future__ import annotations

import pickle
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from src.db.connection import REPO_ROOT
from src.mm import data as md
from src.mm import engine as en
from src.mm import funding as mf

STRATEGIES = ("mark", "smile", "mlp")
OVERLAYS = ("none", "widen", "skip")
SEEDS = (0, 1, 2)
RUNS = REPO_ROOT / "data" / "phase4" / "runs_iter1"
TAG = "iter1"
LINES = ("spread", "adverse", "hedging", "fees", "funding")


def run_names() -> list[tuple[str, str, int, str]]:
    out = [(st, ov, 0, f"{st}_{ov}") for st in STRATEGIES for ov in OVERLAYS]
    out += [(st, "random", sd, f"{st}_random_s{sd}") for st in STRATEGIES for sd in SEEDS]
    return out


def fair_value(ev: pd.DataFrame, strategy: str) -> np.ndarray:
    """Fair value in coin per contract, from information before the order (mark: the record's own)."""
    if strategy == "mark":
        return ev["mark"].to_numpy(float)
    iv = ev["smile_iv" if strategy == "smile" else "fair_iv_mlp"].to_numpy(float)
    return en.coin_value(ev["F0"], ev["K"], ev["T"], iv, ev["is_call"])


def common_events() -> pd.DataFrame:
    ev = md.events()
    ok = np.isfinite(ev["smile_iv"]) & np.isfinite(ev["fair_iv_mlp"]) & np.isfinite(ev["mark"]) & np.isfinite(ev["p0"])
    ev = ev[ok].reset_index(drop=True)
    en.check_no_lookahead(ev["t"], ev["fv_train_end_ms"], ev["fv_fold"], ev["month"], "Phase 2 MLP refit")
    has = np.isfinite(ev["score_gbm_qt"].to_numpy())
    en.check_no_lookahead(ev["t"][has], ev["qt_train_end_ms"][has], ev["qt_fold"][has], ev["month"][has], "Phase 3 quote-time")
    thr = np.isfinite(ev["qt_thr"].to_numpy())
    assert (ev["qt_thr_month"][thr] < ev["month"][thr]).all(), "overlay threshold from the same or a later month"
    return ev


def run_one(strategy: str, overlay: str, seed: int, name: str) -> dict:
    ev = common_events()
    perp = {c: md.perp_series(c) for c in ("BTC", "ETH")}
    sm = md.smile_table()
    marker = md.Marker(sm, perp)
    del sm                                             # the marker keeps its own arrays
    delivery = pickle.load(open(REPO_ROOT / "data" / "phase4" / "delivery_prices.pkl", "rb"))
    risk = md.risk_params()                            # per day, from data before that day
    funding = {c: mf.hourly_rate(c) for c in ("BTC", "ETH")}
    s = en.Settings(overlay=overlay, random_seed=seed)
    t0 = time.time()
    r = en.Replay(ev, fair_value(ev, strategy), s, perp, marker, delivery, risk, funding)
    r.run(md.ms(md.END))
    lines, daily = r.summary()
    RUNS.mkdir(parents=True, exist_ok=True)
    lines.to_parquet(RUNS / f"{name}_lines.parquet")
    daily.to_parquet(RUNS / f"{name}_daily.parquet")
    pd.DataFrame({"j": r.fills}).to_parquet(RUNS / f"{name}_fills.parquet")
    out = {"name": name, "strategy": strategy, "overlay": overlay, "seed": seed, "events": len(ev),
           "flagged": r.n_flagged, "quoted": r.n_quoted, "fill_candidates": r.n_candidates, "fills": len(r.fills),
           **{f"blocked_{k}": v for k, v in r.blocked.items()},
           "hedges": r.n_hedges, "event_hedges": r.n_event_hedges, "hedge_usd": r.hedge_usd,
           "max_abs_D_event_BTC": r.max_abs_D_event.get("BTC", np.nan),
           "max_abs_D_event_ETH": r.max_abs_D_event.get("ETH", np.nan), "seconds": round(time.time() - t0)}
    out.update(en.decompose(lines, daily))
    out.update(en.metrics(daily))
    return out


def report() -> None:
    """Summary (one row per run), P&L lines and residual split per month, inventory statistics,
    and each strategy's overlay minus its random-skip control."""
    res = REPO_ROOT / "results"
    names = run_names()
    summ = pd.concat([pd.read_csv(RUNS / f"{nm}_summary.csv") for *_, nm in names], ignore_index=True)
    monthly, inv = [], []
    for st, ov, sd, nm in names:
        lines = pd.read_parquet(RUNS / f"{nm}_lines.parquet")
        daily = pd.read_parquet(RUNS / f"{nm}_daily.parquet")
        # an attribution line at 00:00 closes the day before, like the 00:00 mark
        lines["month"] = pd.to_datetime(lines["t"] - (lines["kind"] == "attrib"), unit="ms").dt.strftime("%Y-%m")
        daily["month"] = pd.to_datetime(daily["t"] - 1, unit="ms").dt.strftime("%Y-%m")
        m = lines.groupby("month")[list(LINES) + list(en.SPLIT)].sum()
        ends = daily.groupby("month")["W"].last()
        m["total"] = ends.diff().fillna(ends.iloc[0] - daily["W"].iloc[0])
        m["residual"] = m["total"] - m[list(LINES)].sum(axis=1)
        m["unexplained"] = m["residual"] - m[list(en.SPLIT)].sum(axis=1)
        m["fills"] = lines[lines["kind"] == "fill"].groupby("month").size()
        m["hedges"] = lines[lines["kind"] == "hedge"].groupby("month").size()
        monthly.append(m.reset_index().assign(name=nm, strategy=st, overlay=ov, seed=sd))
        i = {"name": nm, "strategy": st, "overlay": ov, "seed": sd}
        for c in ("BTC", "ETH"):
            for k in ("delta", "gamma1pct", "vega", "gross", "open", "perp_usd", "band"):
                x = daily[f"{c}_{k}"].iloc[1:]
                i[f"{c}_{k}_median_abs"] = x.abs().median()
                i[f"{c}_{k}_max_abs"] = x.abs().max()
        inv.append(i)
    summ.to_csv(res / f"phase4_{TAG}_summary.csv", index=False, float_format="%.6g")
    pd.concat(monthly).to_csv(res / f"phase4_{TAG}_monthly.csv", index=False, float_format="%.6g")
    inv = pd.DataFrame(inv)
    inv.to_csv(res / f"phase4_{TAG}_inventory.csv", index=False, float_format="%.6g")
    # overlay minus random skip: same strategy, same number of skipped orders per month and currency
    cmp = []
    keys = ["total", "fills", "spread", "adverse", "hedging", "fees", "funding", "residual"]
    for st in STRATEGIES:
        rnd = summ[(summ["strategy"] == st) & (summ["overlay"] == "random")]
        for ov in ("none", "widen", "skip"):
            o = summ[(summ["strategy"] == st) & (summ["overlay"] == ov)].iloc[0]
            row = {"strategy": st, "overlay": ov}
            for k in keys:
                d = o[k] - rnd[k]
                row[f"{k}_minus_random_mean"] = d.mean()
                row[f"{k}_minus_random_min"] = d.min()
                row[f"{k}_minus_random_max"] = d.max()
            cmp.append(row)
    cmp = pd.DataFrame(cmp)
    cmp.to_csv(res / f"phase4_{TAG}_overlay_vs_random.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    k = summ.set_index("name")
    cols = ["fills", "spread", "adverse", "hedging", "fees", "funding", "residual", "total"]
    print(k[cols].div([1, 1e3, 1e3, 1e3, 1e3, 1e3, 1e3, 1e3]).round(0).to_string())
    print(k[["sharpe_daily_ann", "max_drawdown_usd", "hedges", "event_hedges", "hedge_usd",
             "blocked_delta", "blocked_gamma", "blocked_vega", "blocked_ramp"]].round(1).to_string())
    sp = ["residual"] + [f"res_{x}" for x in en.SPLIT] + ["res_unexplained"]
    print((k[sp] / 1e3).round(0).to_string())
    print(inv.set_index("name")[["BTC_gross_median_abs", "BTC_gross_max_abs", "ETH_gross_median_abs",
                                 "ETH_gross_max_abs", "BTC_band_median_abs", "ETH_band_median_abs",
                                 "BTC_perp_usd_median_abs"]].round(1).to_string())
    print(cmp[["strategy", "overlay", "total_minus_random_mean", "total_minus_random_min",
               "total_minus_random_max", "adverse_minus_random_mean"]].round(0).to_string(index=False))


def main() -> None:
    if len(sys.argv) == 2 and sys.argv[1] == "report":
        report()
        return
    if len(sys.argv) in (3, 4):
        st, ov = sys.argv[1], sys.argv[2]
        sd = int(sys.argv[3]) if len(sys.argv) == 4 else 0
        name = f"{st}_random_s{sd}" if ov == "random" else f"{st}_{ov}"
        res = run_one(st, ov, sd, name)
        pd.DataFrame([res]).to_csv(RUNS / f"{name}_summary.csv", index=False)
        print({k: res[k] for k in ("name", "fills", "hedges", "funding", "residual", "total", "seconds")}, flush=True)
        return
    # build caches and check joins once, in a child process so the driver holds no data
    subprocess.run([sys.executable, "-c", "import scripts.mm_base_run as r; r.common_events(); "
                    "from src.mm import data as md, funding as mf; md.risk_params(); "
                    "[mf.funding(c) for c in ('BTC', 'ETH')]"], cwd=REPO_ROOT, check=True)
    procs = []
    for st, ov, sd, nm in run_names():
        if (RUNS / f"{nm}_summary.csv").exists():
            continue
        procs.append(subprocess.Popen([sys.executable, "-u", "-m", "scripts.mm_base_run", st, ov, str(sd)], cwd=REPO_ROOT))
        if len(procs) >= 2:                        # about 4 GB committed per run
            procs.pop(0).wait()
    for p in procs:
        p.wait()


if __name__ == "__main__":
    main()
