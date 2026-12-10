"""Noise floor for trade-IV models: half the quoted bid/ask spread in vol points, vs the smile's errors.

Usage, from the repo root:
    .venv\\Scripts\\python.exe -m scripts.noise_floor

Quotes: every clean OTM quote (src/clean/filters.py) of the live-quote period, both bid and ask IV
present. Half-spread h = (ask_iv - bid_iv) / 2 in vol points: a trade at the bid or the ask sits
about h from the mid IV, so a model of the mid cannot get below h on such trades.
Smile errors: |sigma_trade - smile_iv| from data/phase2/vol_dataset.parquet, over the same live
period and over the whole dataset. Quotes and trades are different populations (a quote per
strike per snapshot vs trades where trading happens), so the comparison is per bucket.
Buckets as in src/models/evaluation.py. Writes results/phase2_noise_floor.csv.
"""
import datetime as dt

import numpy as np
import pandas as pd

from src.clean.filters import clean_quotes, load_day
from src.db.connection import REPO_ROOT, connect
from src.models.evaluation import EXPIRY_EDGES_DAYS, MONEYNESS_EDGES


def live_days() -> list[dt.date]:
    with connect() as conn:
        lo, hi = conn.execute("SELECT min(q.recv_ts_ms), max(q.recv_ts_ms) FROM option_quotes q "
                              "JOIN collector_runs r USING (run_id) WHERE r.status = 'ok'").fetchone()
    d0 = dt.datetime.fromtimestamp(lo / 1000, dt.timezone.utc).date()
    d1 = dt.datetime.fromtimestamp(hi / 1000, dt.timezone.utc).date()
    return [d0 + dt.timedelta(days=i) for i in range((d1 - d0).days + 1)]


def buckets(m: pd.Series, t_days: pd.Series) -> tuple[pd.Series, pd.Series]:
    return (pd.cut(m, MONEYNESS_EDGES).astype(str),
            pd.cut(t_days, EXPIRY_EDGES_DAYS, right=False).astype(str))


def main() -> None:
    parts = []
    for day in live_days():
        raw = load_day(day)
        if raw.empty:
            continue
        c, _ = clean_quotes(raw)
        c = c[c["bid_iv"].notna() & c["ask_iv"].notna()]
        parts.append(pd.DataFrame({
            "currency": c["currency"], "t_ms": c["exchange_ts"].dt.as_unit("ms").astype("int64"),
            "h_vp": (c["ask_iv"] - c["bid_iv"]) / 2 * 100, "h_coin": (c["ask"] - c["bid"]) / 2,
            "m": c["log_moneyness"] / np.sqrt(c["T"]), "t_days": c["T"] * 365}))
        print(day, len(c), flush=True)
    q = pd.concat(parts, ignore_index=True)
    q["m_bucket"], q["t_bucket"] = buckets(q["m"], q["t_days"])
    live_start = int(q["t_ms"].min())

    d = pd.read_parquet(REPO_ROOT / "data" / "phase2" / "vol_dataset.parquet",
                        columns=["currency", "t", "k", "T", "smile_resid"])
    d = d[d["smile_resid"].notna()]
    d["abs_vp"] = d["smile_resid"].abs() * 100
    d["m_bucket"], d["t_bucket"] = buckets(d["k"] / np.sqrt(d["T"]), d["T"] * 365)
    live = d[d["t"] >= live_start]

    rows = []
    for dim in ("m_bucket", "t_bucket"):
        hq = q.groupby(["currency", dim]).agg(n_quotes=("h_vp", "size"), half_spread_med_vp=("h_vp", "median"),
                                              half_spread_mean_vp=("h_vp", "mean"),
                                              half_spread_med_coin=("h_coin", "median"))
        sl = live.groupby(["currency", dim]).agg(n_trades_live=("abs_vp", "size"),
                                                 smile_medae_vp_live=("abs_vp", "median"),
                                                 smile_mae_vp_live=("abs_vp", "mean"))
        sy = d.groupby(["currency", dim]).agg(n_trades_year=("abs_vp", "size"),
                                              smile_medae_vp_year=("abs_vp", "median"),
                                              smile_mae_vp_year=("abs_vp", "mean"))
        t = hq.join([sl, sy], how="outer").reset_index().rename(columns={dim: "bucket"})
        t.insert(1, "dimension", "moneyness" if dim == "m_bucket" else "expiry_days")
        rows.append(t)
    out = pd.concat(rows, ignore_index=True)
    out["smile_medae_over_half_spread_live"] = out["smile_medae_vp_live"] / out["half_spread_med_vp"]
    out.to_csv(REPO_ROOT / "results" / "phase2_noise_floor.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 250)
    print(f"\nlive period from {pd.Timestamp(live_start, unit='ms', tz='UTC')}, {len(q)} quotes, "
          f"{len(live)} trades with a smile")
    print(out.round(3).to_string(index=False))
    for ccy, g in q.groupby("currency"):
        print(ccy, "all quotes: median half-spread", round(g["h_vp"].median(), 3), "vp")
    for ccy, g in live.groupby("currency"):
        print(ccy, "live trades: smile median abs", round(g["abs_vp"].median(), 3), "vp")


if __name__ == "__main__":
    main()
