"""Phase 4 base run: three fair-value strategies x overlay {none, widen, skip}, development months
2025-12 to 2026-10, base settings only (src/mm/engine.Settings defaults). No sensitivity runs.

    .venv\\Scripts\\python.exe -u -m scripts.mm_base_run            # all 9 runs, one process each
    .venv\\Scripts\\python.exe -u -m scripts.mm_base_run smile none  # one run

Writes results/phase4_base_summary.csv (one row per run), results/phase4_base_monthly.csv (P&L
lines per month) and data/phase4/runs/<strategy>_<overlay>_{lines,daily}.parquet.

Events: Phase 3 orders in the development months with a trailing smile, a Deribit mark and the
MLP fair IV (common to all three strategies, so strategies are compared on the same orders).
Overlay (quote-time GBM score in the top 10% of the previous month's scores): only from 2026-02
(2026-01 has no previous month of scores; Phase 3 scores start 2026-01). Widen: half-spread x 2
on that side; skip: no quote on that side.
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

STRATEGIES = ("mark", "smile", "mlp")
OVERLAYS = ("none", "widen", "skip")
RUNS = REPO_ROOT / "data" / "phase4" / "runs"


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


def run_one(strategy: str, overlay: str) -> dict:
    ev = common_events()
    perp = {c: md.perp_series(c) for c in ("BTC", "ETH")}
    sm = md.smile_table()
    marker = md.Marker(sm, perp)
    del sm                                             # the marker keeps its own arrays
    delivery = pickle.load(open(REPO_ROOT / "data" / "phase4" / "delivery_prices.pkl", "rb"))
    s = en.Settings(overlay=overlay)
    t0 = time.time()
    r = en.Replay(ev, fair_value(ev, strategy), s, perp, marker, delivery)
    r.run(md.ms(md.END))
    lines, daily = r.summary()
    name = f"{strategy}_{overlay}"
    RUNS.mkdir(parents=True, exist_ok=True)
    lines.to_parquet(RUNS / f"{name}_lines.parquet")
    daily.to_parquet(RUNS / f"{name}_daily.parquet")
    pd.DataFrame({"j": r.fills}).to_parquet(RUNS / f"{name}_fills.parquet")
    out = {"strategy": strategy, "overlay": overlay, "events": len(ev), "quoted": r.n_quoted,
           "fill_candidates": r.n_candidates, "fills": len(r.fills), "blocked_delta": r.blocked["delta"],
           "blocked_vega": r.blocked["vega"], "hedges": r.n_hedges, "seconds": round(time.time() - t0)}
    out.update(en.decompose(lines, daily))
    out.update(en.metrics(daily))
    return out


def report() -> None:
    """Summary (one row per run), P&L lines per month, the 2026-02 to 2026-10 window (overlay
    active), and inventory statistics from the daily marks."""
    res = REPO_ROOT / "results"
    summ = pd.concat([pd.read_csv(RUNS / f"{st}_{ov}_summary.csv") for st in STRATEGIES for ov in OVERLAYS])
    monthly, window, inv = [], [], []
    feb = md.ms("2026-02-01")
    for st in STRATEGIES:
        for ov in OVERLAYS:
            lines = pd.read_parquet(RUNS / f"{st}_{ov}_lines.parquet")
            daily = pd.read_parquet(RUNS / f"{st}_{ov}_daily.parquet")
            lines["month"] = pd.to_datetime(lines["t"], unit="ms").dt.strftime("%Y-%m")
            daily["month"] = pd.to_datetime(daily["t"] - 1, unit="ms").dt.strftime("%Y-%m")   # 00:00 mark closes the day before
            w = daily.set_index("t")["W"]
            m = lines.groupby("month")[["spread", "adverse", "hedging", "fees"]].sum()
            ends = daily.groupby("month")["W"].last()
            m["total"] = ends.diff().fillna(ends.iloc[0] - daily["W"].iloc[0])
            m["residual"] = m["total"] - m[["spread", "adverse", "hedging", "fees"]].sum(axis=1)
            m["fills"] = lines[lines["kind"] == "fill"].groupby("month").size()
            monthly.append(m.reset_index().assign(strategy=st, overlay=ov))
            lw = lines[lines["t"] >= feb]
            dw = daily[daily["t"] >= feb]
            r = {k: lw[k].sum() for k in ("spread", "adverse", "hedging", "fees")}
            r["total"] = dw["W"].iloc[-1] - dw["W"].iloc[0]
            r["residual"] = r["total"] - sum(r[k] for k in ("spread", "adverse", "hedging", "fees"))
            r.update(en.metrics(dw.reset_index(drop=True)))
            r["fills"] = int((lw["kind"] == "fill").sum())
            window.append({"strategy": st, "overlay": ov, **r})
            i = {"strategy": st, "overlay": ov}
            for c in ("BTC", "ETH"):
                for k in ("delta", "vega", "gross", "open"):
                    x = daily[f"{c}_{k}"]
                    i[f"{c}_{k}_median_abs"] = x.abs().median()
                    i[f"{c}_{k}_max_abs"] = x.abs().max()
            inv.append(i)
    summ.to_csv(res / "phase4_base_summary.csv", index=False, float_format="%.6g")
    pd.concat(monthly).to_csv(res / "phase4_base_monthly.csv", index=False, float_format="%.6g")
    pd.DataFrame(window).to_csv(res / "phase4_base_feb_oct.csv", index=False, float_format="%.6g")
    pd.DataFrame(inv).to_csv(res / "phase4_base_inventory.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    cols = ["strategy", "overlay", "fills", "spread", "adverse", "hedging", "fees", "residual", "total",
            "sharpe_daily_ann", "max_drawdown_usd"]
    print(summ[cols].round(0).to_string(index=False))
    print("\n2026-02 to 2026-10 (overlay active):")
    print(pd.DataFrame(window)[cols].round(0).to_string(index=False))


def main() -> None:
    if len(sys.argv) == 2 and sys.argv[1] == "report":
        report()
        return
    if len(sys.argv) == 3:
        res = run_one(sys.argv[1], sys.argv[2])
        pd.DataFrame([res]).to_csv(RUNS / f"{sys.argv[1]}_{sys.argv[2]}_summary.csv", index=False)
        print(res, flush=True)
        return
    # build caches and check joins once, in a child process so the driver holds no data
    subprocess.run([sys.executable, "-c", "import scripts.mm_base_run as r; r.common_events()"], cwd=REPO_ROOT, check=True)
    procs = []
    for st in STRATEGIES:
        for ov in OVERLAYS:
            if (RUNS / f"{st}_{ov}_summary.csv").exists():
                continue
            procs.append(subprocess.Popen([sys.executable, "-u", "-m", "scripts.mm_base_run", st, ov], cwd=REPO_ROOT))
            if len(procs) >= 2:                        # about 4 GB committed per run
                procs.pop(0).wait()
    for p in procs:
        p.wait()


if __name__ == "__main__":
    main()
