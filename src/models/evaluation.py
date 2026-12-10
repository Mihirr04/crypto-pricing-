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
    needs_train: bool   # False: fit is skipped

    def fit(self, df: pd.DataFrame, train_idx: np.ndarray) -> None: ...

    def predict(self, df: pd.DataFrame, test_idx: np.ndarray) -> np.ndarray: ...


@dataclass
class ColumnModel:
    """Non-ML benchmark: the prediction is a precomputed trailing column; fit does nothing."""
    name: str
    column: str
    needs_train: bool = False

    def fit(self, df: pd.DataFrame, train_idx: np.ndarray) -> None:
        return None

    def predict(self, df: pd.DataFrame, test_idx: np.ndarray) -> np.ndarray:
        return df[self.column].to_numpy(float)[test_idx]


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


def run(df: pd.DataFrame, models: list, log=print, checkpoint_dir=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk-forward predictions.

    Returns (errors on common rows, wide: one row per test trade with month, currency, m_bucket,
    t_bucket, F and per model vp__<name>, coin__<name> as float32; coverage table).
    checkpoint_dir: if given, each finished month is saved there (errors parquet, coverage csv)
    and a month already saved is loaded instead of recomputed. The caller must make the directory
    specific to the models, hyperparameters and data (see main), so a checkpoint is never stale.
    """
    parts, cov = [], []
    names = [m.name for m in models]
    for month, train, test in monthly_splits(df["t"]):
        if checkpoint_dir is not None:
            ep, cp = checkpoint_dir / f"{month}_err.parquet", checkpoint_dir / f"{month}_cov.csv"
            if ep.exists() and cp.exists():
                parts.append(pd.read_parquet(ep))
                cov.extend(pd.read_csv(cp).to_dict("records"))
                log(f"{month}: loaded from checkpoint")
                continue
        train_idx, test_idx = np.flatnonzero(train), np.flatnonzero(test)
        preds = {}
        for m in models:
            if getattr(m, "needs_train", True):
                m.fit(df, train_idx)
            preds[m.name] = np.asarray(m.predict(df, test_idx), float)
            if hasattr(m, "epochs"):
                log(f"{month} {m.name}: {m.epochs} epochs, val loss {m.val_loss:.4f}")
        te = df.iloc[test_idx]
        have = {n: np.isfinite(p) for n, p in preds.items()}
        common = np.logical_and.reduce(list(have.values())) & np.isfinite(te["iv"].to_numpy())
        month_cov = []
        for ccy, idx in te.groupby("currency").indices.items():
            r = {"month": month, "currency": ccy, "test_rows": len(idx), "train_rows": len(train_idx),
                 "common_rows": int(common[idx].sum())}
            r.update({f"coverage_{n}": h[idx].mean() for n, h in have.items()})
            r["coverage_common"] = common[idx].mean()
            month_cov.append(r)
        cov.extend(month_cov)
        c = te[common]
        w = pd.DataFrame({
            "month": month, "currency": c["currency"].to_numpy(),
            "m_bucket": pd.cut(c["k"] / np.sqrt(c["T"]), MONEYNESS_EDGES),
            "t_bucket": pd.cut(c["T"] * 365, EXPIRY_EDGES_DAYS, right=False),
            "F": c["F"].to_numpy()}).reset_index(drop=True)
        for n in names:
            coin, _ = price_errors(c, preds[n][common])
            w[f"vp__{n}"] = ((preds[n][common] - c["iv"].to_numpy()) * 100).astype(np.float32)
            w[f"coin__{n}"] = coin.astype(np.float32)
        parts.append(w)
        if checkpoint_dir is not None:
            w.assign(m_bucket=w["m_bucket"].astype(str), t_bucket=w["t_bucket"].astype(str)).to_parquet(ep)
            pd.DataFrame(month_cov).to_csv(cp, index=False)
        log(f"{month}: {len(test_idx)} test rows, {int(common.sum())} common")
    for i, w in enumerate(parts):                         # same bucket labels whether fresh or loaded
        parts[i] = w.assign(m_bucket=w["m_bucket"].astype(str), t_bucket=w["t_bucket"].astype(str))
    err = pd.concat(parts, ignore_index=True)
    for c in ("month", "currency", "m_bucket", "t_bucket"):
        err[c] = err[c].astype("category")
    return err, pd.DataFrame(cov)


def model_names(err: pd.DataFrame) -> list[str]:
    return [c[4:] for c in err.columns if c.startswith("vp__")]


def summarize(err: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """MAE, median abs error and bias per model and group, in vol points, coin and USD."""
    out = []
    keys = [err[b] for b in by] if by else [pd.Series("all", index=err.index)]
    for n in model_names(err):
        vp, coin = err[f"vp__{n}"].astype(float), err[f"coin__{n}"].astype(float)
        a = pd.DataFrame({"err_vp": vp, "abs_vp": vp.abs(), "abs_coin": coin.abs(),
                          "abs_usd": (coin * err["F"]).abs()})
        g = a.groupby(keys, observed=True).agg(
            n=("err_vp", "size"), mae_vp=("abs_vp", "mean"), medae_vp=("abs_vp", "median"),
            bias_vp=("err_vp", "mean"), mae_coin=("abs_coin", "mean"),
            medae_coin=("abs_coin", "median"), mae_usd=("abs_usd", "mean"),
            medae_usd=("abs_usd", "median")).reset_index()
        if not by:
            g = g.rename(columns={g.columns[0]: "all"})
        g.insert(len(by) if by else 1, "model", n)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def seed_family(name: str) -> str:
    """'smile_mlp_s1' -> 'smile_mlp'; other names unchanged."""
    base, _, s = name.rpartition("_s")
    return base if base and s.isdigit() else name


def aggregate_seeds(table: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Mean and std over seeds of every metric, per seed family and group (std 0 for one seed)."""
    t = table.assign(family=table["model"].map(seed_family))
    metrics = ["mae_vp", "medae_vp", "bias_vp", "mae_coin", "medae_coin", "mae_usd", "medae_usd"]
    g = t.groupby(by + ["family"], observed=True, sort=False)
    mean = g[metrics + ["n"]].mean()
    std = g[metrics].std(ddof=1).fillna(0.0).add_suffix("_seed_std")
    seeds = g.size().rename("seeds")
    return pd.concat([mean, std, seeds], axis=1).reset_index().rename(columns={"family": "model"})


def gain_vs(table: pd.DataFrame, by: list[str], better: str, ref: str, metric: str = "mae_vp") -> pd.DataFrame:
    """Per group: ref metric minus each seed's metric for family `better` (positive = better wins).

    exceeds_seed_noise: every seed beats ref and the mean gain is more than 2 seed std of the
    family's metric (criterion fixed before seeing results).
    If ref also has several seeds (ablation, added later): gain_mean = mean(ref) - mean(better),
    gain_min = the smallest of all ref-seed minus better-seed differences (every seed of
    `better` must beat every seed of ref), and the noise scale is sqrt(sd_better^2 + sd_ref^2),
    the seed std of one seed-vs-seed difference. With one ref seed this is the rule above.
    """
    t = table.assign(family=table["model"].map(seed_family))
    rows = []
    for key, g in t.groupby(by, observed=True) if by else [((), t)]:
        r = g.loc[g["family"] == ref, metric]
        b = g.loc[g["family"] == better, metric]
        if r.empty or b.empty:
            continue
        rv, bv = r.to_numpy(float), b.to_numpy(float)
        gains = rv[:, None] - bv[None, :]
        sd_b = float(np.std(bv, ddof=1)) if len(bv) > 1 else 0.0
        sd_r = float(np.std(rv, ddof=1)) if len(rv) > 1 else 0.0
        sd = float(np.hypot(sd_b, sd_r))
        gain_mean = float(rv.mean() - bv.mean())
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        row.update({"ref": ref, "model": better, "ref_" + metric: float(rv.mean()),
                    "mean_" + metric: float(bv.mean()), "seed_std": sd_b, "ref_seed_std": sd_r,
                    "gain_mean": gain_mean, "gain_min": float(gains.min()),
                    "exceeds_seed_noise": bool(gains.min() > 0 and gain_mean > 2 * sd)})
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    from src.db.connection import REPO_ROOT
    from src.models import vol_models as vm
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(REPO_ROOT / "data" / "phase2" / "vol_dataset.parquet"))
    ap.add_argument("--benchmarks-only", action="store_true")
    args = ap.parse_args()
    cols = sorted(set(EVAL_COLS + vm.DATA_COLS + ["smile_resid"]))
    df = pd.read_parquet(args.data, columns=cols)
    models = list(BENCHMARKS) + ([] if args.benchmarks_only else vm.all_models())
    if not args.benchmarks_only:
        X = vm.design(df)                   # build once, then drop inputs no longer needed
        df = df.drop(columns=["smile_a", "smile_b", "smile_c", "rv_24h", "rr25", "direction_sign"])
        vm.register_design(df, X)
    import hashlib
    import os
    st = os.stat(args.data)
    key = hashlib.sha1(repr(([m.name for m in models], vm.signature(), st.st_size,
                             st.st_mtime_ns)).encode()).hexdigest()[:12]
    ckpt = REPO_ROOT / "data" / "phase2" / "eval_checkpoints" / key
    ckpt.mkdir(parents=True, exist_ok=True)
    print(f"checkpoints: {ckpt}", flush=True)
    err, cov = run(df, models, log=lambda m: print(m, flush=True), checkpoint_dir=ckpt)
    report(err, cov, with_gains=not args.benchmarks_only)


def report(err: pd.DataFrame, cov: pd.DataFrame, with_gains: bool) -> None:
    """Write results/phase2_eval_*.csv and print the summary tables."""
    from src.db.connection import REPO_ROOT
    res = REPO_ROOT / "results"
    pd.set_option("display.width", 250)
    tables = {"overall": [], "by_currency": ["currency"], "by_moneyness": ["currency", "m_bucket"],
              "by_expiry": ["currency", "t_bucket"], "by_month": ["month"]}
    dec = err[err["month"] == "2026-12"]
    for name, by in tables.items():
        s = summarize(err, by)
        s.to_csv(res / f"phase2_eval_{name}.csv", index=False, float_format="%.6g")
        a = aggregate_seeds(s, by if by else ["all"])
        a.to_csv(res / f"phase2_eval_{name}_seedagg.csv", index=False, float_format="%.6g")
        show = a.copy()
        for c in [x for x in show.columns if x.startswith(("mae_coin", "medae_coin"))]:
            show[c] = show[c] * 1e4                                  # in 1e-4 coin
        print(f"\n== {name} (seed mean; coin errors in 1e-4 coin) ==")
        keep = (by if by else ["all"]) + ["model", "n", "mae_vp", "mae_vp_seed_std", "medae_vp",
                                          "bias_vp", "mae_coin", "medae_coin", "mae_usd"]
        print(show[keep].round(3).to_string(index=False))
    for name, by in {"december": ["currency"], "december_by_moneyness": ["currency", "m_bucket"]}.items():
        s = summarize(dec, by)
        a = aggregate_seeds(s, by)
        a.to_csv(res / f"phase2_eval_{name}.csv", index=False, float_format="%.6g")
        print(f"\n== {name} (seed mean) ==")
        print(a[by + ["model", "n", "mae_vp", "mae_vp_seed_std", "medae_vp", "bias_vp"]].round(3)
              .to_string(index=False))
    if with_gains:
        # (better, ref, file): the pre-registered test, then the ablation added afterwards.
        fams = set(err.columns.str.slice(4).map(seed_family))
        pairs = [("smile_mlp", "smile_ridge", "phase2_eval_mlp_vs_ridge.csv"),
                 ("smile_mlp", "smile_huberlin", "phase2_eval_mlp_vs_huberlin.csv"),
                 ("smile_huberlin", "smile_ridge", "phase2_eval_huberlin_vs_ridge.csv")]
        for better, ref, fname in pairs:
            if not {better, ref} <= fams:
                continue
            gains = []
            for by in ([], ["currency"], ["month"], ["currency", "m_bucket"]):
                s = summarize(err, by)
                for metric in ("mae_vp", "medae_vp", "mae_coin"):
                    g = gain_vs(s, by, better, ref, metric)
                    g.insert(0, "metric", metric)
                    g.insert(0, "grouping", "+".join(by) or "overall")
                    gains.append(g)
            gains = pd.concat(gains, ignore_index=True)
            gains.to_csv(res / fname, index=False, float_format="%.6g")
            print(f"\n== {better} vs {ref} ==")
            print(gains.round(4).to_string(index=False))
    cov.to_csv(res / "phase2_eval_coverage.csv", index=False, float_format="%.4f")
    tot = cov.groupby("currency")[["test_rows", "common_rows"]].sum()
    for c in [x for x in cov.columns if x.startswith("coverage_")]:
        tot[c] = (cov[c] * cov["test_rows"]).groupby(cov["currency"]).sum() / tot["test_rows"]
    print("\n== coverage (share of test rows with a prediction) ==")
    print(tot.round(4).T.to_string())


if __name__ == "__main__":
    main()
