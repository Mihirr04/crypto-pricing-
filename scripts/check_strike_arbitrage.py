"""Strike no-arbitrage checks (butterfly convexity, call-spread monotonicity) on every clean snapshot.

Usage, from the repo root:
    .venv\\Scripts\\python.exe -m scripts.check_strike_arbitrage [--start 2026-11-28] [--end 2026-12-09]

For each UTC day in [start, end] it loads all ok collector runs, cleans them (src/clean/filters.py)
and runs src.pricing.surface.butterfly_triplets and monotonicity_pairs on each (run, expiry).
Defaults: first to last UTC day with option quotes. Read-only on the database.

Three levels per check (math in src/pricing/surface.py): mid violation (value at the mids < 0),
beyond tick (value < -tol_tick, larger than quote rounding can explain) and executable (value at
the bid/ask < 0, before fees). Prices are USD per coin.

Writes, for CHECK in {butterfly, monotonicity}: results/vol_CHECK_summary.csv (per currency, all
counts) and results/vol_CHECK_violations.csv (rows beyond tick or executable; mid violations
within tick rounding are only counted, to keep the files small).
"""
import argparse
import datetime as dt

import numpy as np
import pandas as pd

from src.clean.filters import clean_quotes, load_day
from src.db.connection import REPO_ROOT, connect
from src.pricing import surface as sf

RESULTS = REPO_ROOT / "results"

# check name -> (function, value prefix in its output, strike columns)
CHECKS = {
    "butterfly": (sf.butterfly_triplets, "b", ["K1", "K2", "K3", "lam", "c1", "c2", "c3"]),
    "monotonicity": (sf.monotonicity_pairs, "v", ["K1", "K2", "c1", "c2"]),
}


def data_days() -> tuple[dt.date, dt.date]:
    """First and last UTC day with option quotes from ok runs."""
    with connect() as conn:
        lo, hi = conn.execute("SELECT min(q.recv_ts_ms), max(q.recv_ts_ms) FROM option_quotes q "
                              "JOIN collector_runs r USING (run_id) WHERE r.status = 'ok'").fetchone()
    to_day = lambda ms: dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).date()
    return to_day(lo), to_day(hi)


def check_day(day: dt.date) -> dict[str, pd.DataFrame]:
    """Per check: all rows of all (run, expiry) on one UTC day, with currency, run and expiry."""
    raw = load_day(day)
    out: dict[str, list] = {name: [] for name in CHECKS}
    if not raw.empty:
        clean, _ = clean_quotes(raw)
        for (ccy, run, expiry), g in clean.groupby(["currency", "run_id", "expiry"]):
            for name, (fn, _, _) in CHECKS.items():
                t = fn(g)
                if len(t):
                    out[name].append(t.assign(currency=ccy, run_id=run, expiry=expiry,
                                              snapshot_ts=g["exchange_ts"].max()))
    return {n: pd.concat(p, ignore_index=True) if p else pd.DataFrame() for n, p in out.items()}


def report(name: str, t: pd.DataFrame) -> None:
    """Classify, save summary and violations, print a breakdown for one check."""
    _, pre, strike_cols = CHECKS[name]
    mid, exe = f"{pre}_mid", f"{pre}_exec"
    t = t.copy()
    t["k2"] = np.log(t["K2"] / t["F"])
    t["days"] = t["T"] * 365
    t["mid_viol"] = t[mid] < 0
    t["beyond_tick"] = t[mid] < -t["tol_tick"]
    t["exec_viol"] = t[exe] < 0

    summary = t.groupby("currency").agg(
        first_snapshot=("snapshot_ts", "min"), last_snapshot=("snapshot_ts", "max"),
        snapshots=("run_id", "nunique"), checked=(mid, "size"),
        exec_checkable=(exe, lambda s: int(s.notna().sum())),
        mid_violations=("mid_viol", "sum"), mid_viol_beyond_tick=("beyond_tick", "sum"),
        exec_violations=("exec_viol", "sum"),
        snapshots_with_mid_viol=("run_id", lambda s: s[t.loc[s.index, "mid_viol"]].nunique()),
    ).reset_index()
    viols = t[t["mid_viol"]]
    cols = (["currency", "run_id", "snapshot_ts", "expiry", "days", "F"] + strike_cols
            + ["k2", mid, "tol_tick", "beyond_tick", exe, "exec_viol"])
    summary.to_csv(RESULTS / f"vol_{name}_summary.csv", index=False)
    keep = viols[viols["beyond_tick"] | viols["exec_viol"]].sort_values(mid)
    keep[cols].to_csv(RESULTS / f"vol_{name}_violations.csv", index=False, float_format="%.6g")

    q = [0, 0.5, 0.9, 1]
    print(f"\n===== {name} =====\n" + summary.to_string(index=False))
    if viols.empty:
        return
    buckets = lambda d: pd.cut(d["days"], [0, 7, 30, 120, 400])
    print(f"\nmid violations: {len(viols)}, by currency and expiry bucket (days):")
    print(viols.groupby(["currency", buckets(viols)], observed=True).size().to_string())
    print("|k2| quantiles:", viols["k2"].abs().quantile(q).round(3).to_dict())
    print(f"{mid} (USD) quantiles:", viols[mid].quantile(q).round(4).to_dict())
    print(f"{mid} / F (bps) quantiles:", (viols[mid] / viols["F"] * 1e4).quantile(q).round(4).to_dict())
    bt = viols[viols["beyond_tick"]]
    print(f"\nbeyond tick: {len(bt)}")
    if len(bt):
        print(bt.groupby(["currency", buckets(bt)], observed=True).size().to_string())
        print("|k2| quantiles:", bt["k2"].abs().quantile(q).round(3).to_dict())
        print(f"{mid} / tol_tick quantiles:", (bt[mid] / bt["tol_tick"]).quantile(q).round(2).to_dict())
        print("snapshots with any:", bt.groupby("currency")["run_id"].nunique().to_dict())
        print("by expiry:", bt.groupby(["currency", bt["expiry"].dt.strftime("%d%b%y")]).size().to_dict())
    ex = viols[viols["exec_viol"]]
    print(f"\nexecutable: {len(ex)}")
    print(f"\nworst 10 by {mid} / tol_tick:")
    show = viols.assign(ratio=viols[mid] / viols["tol_tick"]).sort_values("ratio")
    num = show.select_dtypes("number").columns
    show[num] = show[num].round(4)
    print(show[cols + ["ratio"]].head(10).to_string(index=False))
    if len(ex):
        print("\nexecutable rows:")
        print(ex[cols].to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", type=dt.date.fromisoformat)
    ap.add_argument("--end", type=dt.date.fromisoformat)
    args = ap.parse_args()
    lo, hi = data_days()
    start, end = args.start or lo, args.end or hi

    parts: dict[str, list] = {name: [] for name in CHECKS}
    day = start
    while day <= end:
        res = check_day(day)
        n = res["butterfly"]["run_id"].nunique() if len(res["butterfly"]) else 0
        print(f"{day}: {n} snapshots, " + ", ".join(f"{len(v)} {k}" for k, v in res.items()))
        for k, v in res.items():
            parts[k].append(v)
        day += dt.timedelta(days=1)
    pd.set_option("display.width", 240)
    for name in CHECKS:
        report(name, pd.concat(parts[name], ignore_index=True))


if __name__ == "__main__":
    main()
