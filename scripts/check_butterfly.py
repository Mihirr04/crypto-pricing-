"""Butterfly (strike convexity) check on every clean snapshot and expiry.

Usage, from the repo root:
    .venv\\Scripts\\python.exe -m scripts.check_butterfly [--start 2026-11-28] [--end 2026-12-09]

For each UTC day in [start, end] it loads all ok collector runs, cleans them (src/clean/filters.py)
and runs src.pricing.surface.butterfly_triplets on each (run, expiry). Defaults: first to last
UTC day with option quotes. Read-only on the database.
Writes results/vol_butterfly_summary.csv (per currency, all counts) and
results/vol_butterfly_violations.csv (triplets beyond tick or executable; the far more numerous
mid violations within tick rounding are only counted, to keep the file small). Prices are USD per coin; executable means before fees.
"beyond tick": b_mid < -tol_tick, i.e. larger than quote rounding can explain (see surface.py).
"""
import argparse
import datetime as dt

import numpy as np
import pandas as pd

from src.clean.filters import clean_quotes, load_day
from src.db.connection import REPO_ROOT, connect
from src.pricing import surface as sf

RESULTS = REPO_ROOT / "results"


def data_days() -> tuple[dt.date, dt.date]:
    """First and last UTC day with option quotes from ok runs."""
    with connect() as conn:
        lo, hi = conn.execute("SELECT min(q.recv_ts_ms), max(q.recv_ts_ms) FROM option_quotes q "
                              "JOIN collector_runs r USING (run_id) WHERE r.status = 'ok'").fetchone()
    to_day = lambda ms: dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).date()
    return to_day(lo), to_day(hi)


def check_day(day: dt.date) -> pd.DataFrame:
    """All triplets of all (run, expiry) on one UTC day, with currency, run and expiry columns."""
    raw = load_day(day)
    if raw.empty:
        return pd.DataFrame()
    clean, _ = clean_quotes(raw)
    out = []
    for (ccy, run, expiry), g in clean.groupby(["currency", "run_id", "expiry"]):
        t = sf.butterfly_triplets(g)
        if len(t):
            out.append(t.assign(currency=ccy, run_id=run, expiry=expiry,
                                snapshot_ts=g["exchange_ts"].max()))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", type=dt.date.fromisoformat)
    ap.add_argument("--end", type=dt.date.fromisoformat)
    args = ap.parse_args()
    lo, hi = data_days()
    start, end = args.start or lo, args.end or hi

    parts, day = [], start
    while day <= end:
        t = check_day(day)
        print(f"{day}: {t['run_id'].nunique() if len(t) else 0} snapshots, {len(t)} triplets")
        parts.append(t)
        day += dt.timedelta(days=1)
    t = pd.concat(parts, ignore_index=True)
    t["k2"] = np.log(t["K2"] / t["F"])
    t["days"] = t["T"] * 365
    t["mid_viol"] = t["b_mid"] < 0
    t["beyond_tick"] = t["b_mid"] < -t["tol_tick"]
    t["exec_viol"] = t["b_exec"] < 0

    summary = t.groupby("currency").agg(
        first_snapshot=("snapshot_ts", "min"), last_snapshot=("snapshot_ts", "max"),
        snapshots=("run_id", "nunique"), triplets=("b_mid", "size"),
        exec_checkable=("b_exec", lambda s: int(s.notna().sum())),
        mid_violations=("mid_viol", "sum"), mid_viol_beyond_tick=("beyond_tick", "sum"),
        exec_violations=("exec_viol", "sum"),
        snapshots_with_mid_viol=("run_id", lambda s: s[t.loc[s.index, "mid_viol"]].nunique()),
    ).reset_index()
    viols = t[t["mid_viol"]].sort_values("b_mid")
    cols = ["currency", "run_id", "snapshot_ts", "expiry", "days", "F", "K1", "K2", "K3", "k2",
            "lam", "c1", "c2", "c3", "b_mid", "tol_tick", "beyond_tick", "b_exec", "exec_viol"]
    summary.to_csv(RESULTS / "vol_butterfly_summary.csv", index=False)
    keep = viols[viols["beyond_tick"] | viols["exec_viol"]]
    keep[cols].to_csv(RESULTS / "vol_butterfly_violations.csv", index=False, float_format="%.6g")

    pd.set_option("display.width", 220)
    print("\n" + summary.to_string(index=False))
    if len(viols):
        print(f"\nmid violations: {len(viols)}")
        print("by currency and expiry bucket (days):")
        print(viols.groupby(["currency", pd.cut(viols["days"], [0, 7, 30, 120, 400])],
                            observed=True).size().to_string())
        print("|k2| quantiles:", viols["k2"].abs().quantile([0, 0.5, 0.9, 1]).round(3).to_dict())
        print("b_mid (USD) quantiles:", viols["b_mid"].quantile([0, 0.5, 0.9, 1]).round(4).to_dict())
        print("b_mid / F (bps) quantiles:",
              (viols["b_mid"] / viols["F"] * 1e4).quantile([0, 0.5, 0.9, 1]).round(4).to_dict())
        bt = viols[viols["beyond_tick"]]
        print(f"\nbeyond tick: {len(bt)}")
        if len(bt):
            print(bt.groupby(["currency", pd.cut(bt["days"], [0, 7, 30, 120, 400])],
                             observed=True).size().to_string())
            print("|k2| quantiles:", bt["k2"].abs().quantile([0, 0.5, 0.9, 1]).round(3).to_dict())
            print("b_mid / tol_tick quantiles:",
                  (bt["b_mid"] / bt["tol_tick"]).quantile([0, 0.5, 0.9, 1]).round(2).to_dict())
            print("snapshots with any:", bt.groupby("currency")["run_id"].nunique().to_dict())
            print("by expiry:", bt.groupby(["currency", bt["expiry"].dt.strftime("%d%b%y")]).size().to_dict())
        print("\nworst 15 by b_mid / tol_tick:")
        show = viols.assign(ratio=viols["b_mid"] / viols["tol_tick"]).sort_values("ratio")
        num = show.select_dtypes("number").columns
        show[num] = show[num].round(4)
        print(show[cols + ["ratio"]].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
