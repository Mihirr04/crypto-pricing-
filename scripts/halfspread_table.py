"""Phase 3 half-spread table: median quoted half-spread in vol points by currency x moneyness x expiry.

Usage, from the repo root:
    .venv\\Scripts\\python.exe -m scripts.halfspread_table

Fixed on 2026-12-10, before any markout or toxic label was computed (docs/phase3_dataset.md).
- Quotes: every clean OTM quote (src/clean/filters.py) with both bid and ask IV, from the live
  period up to END_MS (the end of the Phase 2 / Phase 3 trade data).
- h = (ask_iv - bid_iv) / 2 in vol points. Cell value = median h over the cell's quotes.
- Cells: currency x k/sqrt(T) bucket x T bucket, edges as in src/models/evaluation.py.
- A cell with fewer than MIN_QUOTES quotes uses the currency x T-bucket median instead
  (source = 'expiry_fallback'); a cell with no quotes at all gets the same fallback.
Limits (stated, not fixed): quotes cover only 2026-11-28 to 2026-12-09, a period that includes
the 3 to 5 December vol event; the quote filter keeps |k|/sqrt(T) <= 1.5, so the outer buckets
hold quotes up to 1.5 only.
Writes results/phase3_halfspread_table.csv.
"""
import datetime as dt

import numpy as np
import pandas as pd

from scripts.noise_floor import buckets, live_days
from src.clean.filters import clean_quotes, load_day
from src.db.connection import REPO_ROOT
from src.models.evaluation import EXPIRY_EDGES_DAYS, MONEYNESS_EDGES

END_MS = 1796792756069 + 1     # last Phase 2 trade (2026-12-09 05:05:56 UTC), inclusive
MIN_QUOTES = 200


def table(q: pd.DataFrame) -> pd.DataFrame:
    """Median h_vp per (currency, m_bucket, t_bucket) with the fallback rule, every cell present."""
    cell = q.groupby(["currency", "m_bucket", "t_bucket"]).agg(
        n_quotes=("h_vp", "size"), cell_median_vp=("h_vp", "median")).reset_index()
    fb = q.groupby(["currency", "t_bucket"])["h_vp"].median().rename("expiry_median_vp").reset_index()
    m_lab = pd.cut(pd.Series([0.0]), MONEYNESS_EDGES).cat.categories.astype(str)
    t_lab = pd.cut(pd.Series([2.0]), EXPIRY_EDGES_DAYS, right=False).cat.categories.astype(str)
    grid = pd.MultiIndex.from_product([sorted(q["currency"].unique()), m_lab, t_lab],
                                      names=["currency", "m_bucket", "t_bucket"]).to_frame(index=False)
    out = grid.merge(cell, how="left").merge(fb, how="left")
    out["n_quotes"] = out["n_quotes"].fillna(0).astype(int)
    use_cell = out["n_quotes"] >= MIN_QUOTES
    out["half_spread_vp"] = np.where(use_cell, out["cell_median_vp"], out["expiry_median_vp"])
    out["source"] = np.where(use_cell, "cell", "expiry_fallback")
    return out


def main() -> None:
    parts = []
    for day in live_days():
        raw = load_day(day)
        if raw.empty:
            continue
        c, _ = clean_quotes(raw)
        c = c[c["bid_iv"].notna() & c["ask_iv"].notna()]
        t_ms = c["exchange_ts"].dt.as_unit("ms").astype("int64")
        c = c[t_ms < END_MS]
        parts.append(pd.DataFrame({"currency": c["currency"], "h_vp": (c["ask_iv"] - c["bid_iv"]) / 2 * 100,
                                   "m": c["log_moneyness"] / np.sqrt(c["T"]), "t_days": c["T"] * 365}))
        print(day, len(c), flush=True)
    q = pd.concat(parts, ignore_index=True)
    q["m_bucket"], q["t_bucket"] = buckets(q["m"], q["t_days"])
    out = table(q)
    out.to_csv(REPO_ROOT / "results" / "phase3_halfspread_table.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 200)
    print(f"{len(q)} quotes")
    print(out.pivot_table(index=["currency", "m_bucket"], columns="t_bucket",
                          values="half_spread_vp").round(3).to_string())
    print(out.pivot_table(index=["currency", "m_bucket"], columns="t_bucket", values="n_quotes").to_string())


if __name__ == "__main__":
    main()
