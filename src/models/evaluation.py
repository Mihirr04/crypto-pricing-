"""Phase 2 evaluation harness: expanding monthly walk-forward, errors in vol points and in price.

Usage, from the repo root (reads data/phase2/vol_dataset.parquet, writes results/phase2_eval_*.csv):
    .venv\\Scripts\\python.exe -m src.models.evaluation

A model predicts each trade's implied vol (decimal; NaN = no prediction). Splits: test month m =
all rows with t in calendar month m (UTC); train = all rows with t < start(m) - EMBARGO_MS
(expanding). The embargo covers the longest trailing input (24 h realized vol), so no training
row's features overlap a test row's window. The first month is never a test month.

Errors are prediction minus market:
- vol points: (sigma_hat - sigma_trade) * 100
- coin: Black-76(F, K, T, sigma_hat) / F - trade price (coin), r = 0, F our forward at t
- USD: coin error * F
Models are compared only on rows where every model has a prediction; coverage (share of test
rows with a prediction) is reported per model separately.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Iterator, Protocol

import numpy as np
import pandas as pd

from src.pricing import black76

EMBARGO_MS = 86_400_000
MONEYNESS_EDGES = [-np.inf, -1.0, -0.5, -0.2, 0.2, 0.5, 1.0, np.inf]   # k / sqrt(T)
EXPIRY_EDGES_DAYS = [1, 7, 30, 90, np.inf]                             # T in days, left-closed
EVAL_COLS = ["trade_id", "currency", "t", "K", "is_call", "price", "F", "T", "k", "iv",
             "baseline_atm_iv", "smile_iv"]


class Model(Protocol):
    name: str
    needs_train: bool   # False: fit is skipped and no training slice is built (saves memory)

    def fit(self, train: pd.DataFrame) -> None: ...

    def predict(self, test: pd.DataFrame) -> np.ndarray: ...


@dataclass
class ColumnModel:
    """Non-ML benchmark: the prediction is a precomputed trailing column; fit does nothing."""
    name: str
    column: str
    needs_train: bool = False

    def fit(self, train: pd.DataFrame) -> None:
        return None

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        return test[self.column].to_numpy(float)


BENCHMARKS = [ColumnModel("flat_atm", "baseline_atm_iv"), ColumnModel("trailing_smile", "smile_iv")]


def monthly_splits(t_ms: pd.Series, embargo_ms: int = EMBARGO_MS) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """(month 'YYYY-MM', train mask, test mask) for every month after the first, expanding train."""
    ts = pd.to_datetime(t_ms, unit="ms", utc=True)
    month = ts.dt.strftime("%Y-%m").to_numpy()
    t = t_ms.to_numpy(np.int64)
    for m in sorted(set(month))[1:]:
        start = int(pd.Timestamp(m + "-01", tz="UTC").timestamp() * 1000)
        test = month == m
        train = t < start - embargo_ms
        yield m, train, test


def price_errors(df: pd.DataFrame, sigma_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(coin error, USD error) of the Black-76 price at sigma_hat vs the trade price. NaN-safe."""
    ok = np.isfinite(sigma_hat)
    coin = np.full(len(df), np.nan)
    if ok.any():
        d = df[ok]
        usd_px = black76.price(d["F"].to_numpy(), d["K"].to_numpy(), d["T"].to_numpy(),
                               sigma_hat[ok], d["is_call"].to_numpy())
        coin[ok] = np.asarray(usd_px) / d["F"].to_numpy() - d["price"].to_numpy()
    return coin, coin * df["F"].to_numpy()


def run(df: pd.DataFrame, models: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk-forward predictions. Returns (long errors on common rows, coverage table)."""
    rows, cov = [], []
    for month, train, test in monthly_splits(df["t"]):
        te = df[test]
        tr = df[train] if any(getattr(m, "needs_train", True) for m in models) else None
        preds = {}
        for m in models:
            if getattr(m, "needs_train", True):
                m.fit(tr)
            preds[m.name] = np.asarray(m.predict(te), float)
        del tr
        have = {n: np.isfinite(p) for n, p in preds.items()}
        common = np.logical_and.reduce(list(have.values())) & np.isfinite(te["iv"].to_numpy())
        for ccy, idx in te.groupby("currency").indices.items():
            r = {"month": month, "currency": ccy, "test_rows": len(idx), "train_rows": int(train.sum()),
                 "common_rows": int(common[idx].sum())}
            r.update({f"coverage_{n}": h[idx].mean() for n, h in have.items()})
            r["coverage_common"] = common[idx].mean()
            cov.append(r)
        c = te[common]
        for name, p in preds.items():
            coin, usd = price_errors(c, p[common])
            rows.append(pd.DataFrame({
                "model": name, "month": month, "currency": c["currency"].to_numpy(),
                "m_bucket": pd.cut(c["k"] / np.sqrt(c["T"]), MONEYNESS_EDGES).astype(str).to_numpy(),
                "t_bucket": pd.cut(c["T"] * 365, EXPIRY_EDGES_DAYS, right=False).astype(str).to_numpy(),
                "err_vp": (p[common] - c["iv"].to_numpy()) * 100, "err_coin": coin, "err_usd": usd}))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(cov)


def summarize(err: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """MAE, median abs error and bias per model and group, in vol points, coin and USD."""
    a = err.assign(abs_vp=err["err_vp"].abs(), abs_coin=err["err_coin"].abs(),
                   abs_usd=err["err_usd"].abs())
    g = a.groupby(by + ["model"], observed=True)
    out = g.agg(n=("err_vp", "size"), mae_vp=("abs_vp", "mean"), medae_vp=("abs_vp", "median"),
                bias_vp=("err_vp", "mean"), mae_coin=("abs_coin", "mean"),
                medae_coin=("abs_coin", "median"), mae_usd=("abs_usd", "mean"),
                medae_usd=("abs_usd", "median"))
    return out.reset_index()


def main() -> None:
    from src.db.connection import REPO_ROOT
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(REPO_ROOT / "data" / "phase2" / "vol_dataset.parquet"))
    args = ap.parse_args()
    df = pd.read_parquet(args.data, columns=EVAL_COLS)
    err, cov = run(df, BENCHMARKS)
    res = REPO_ROOT / "results"
    pd.set_option("display.width", 220)
    tables = {"overall": [], "by_currency": ["currency"], "by_moneyness": ["currency", "m_bucket"],
              "by_expiry": ["currency", "t_bucket"], "by_month": ["month"]}
    for name, by in tables.items():
        s = summarize(err, by) if by else summarize(err.assign(all="all"), ["all"])
        s.to_csv(res / f"phase2_eval_{name}.csv", index=False, float_format="%.6g")
        show = s.copy()
        for c in ("mae_coin", "medae_coin"):
            show[c] = show[c] * 1e4                                  # in 1e-4 coin (tick units)
        print(f"\n== {name} (coin errors in 1e-4 coin) ==")
        print(show.round(3).to_string(index=False))
    cov.to_csv(res / "phase2_eval_coverage.csv", index=False, float_format="%.4f")
    tot = cov.groupby("currency")[["test_rows", "common_rows"]].sum()
    for c in [x for x in cov.columns if x.startswith("coverage_")]:
        tot[c] = (cov[c] * cov["test_rows"]).groupby(cov["currency"]).sum() / tot["test_rows"]
    print("\n== coverage (share of test rows with a prediction) ==")
    print(tot.round(4).to_string())


if __name__ == "__main__":
    main()
