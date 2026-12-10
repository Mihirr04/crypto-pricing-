"""Phase 2 step 3 run: walk-forward fits of ridge and MLPs, resumable, one subprocess per fit.

Usage, from the repo root:
    .venv\\Scripts\\python.exe -u -m src.models.step3 [--max-train-rows N]

Same protocol as src/models/evaluation.py (monthly expanding walk-forward, 1-day embargo, common
rows, coverage separately); only the execution differs, to bound memory:
- Cache (built once per dataset version): the 14 model inputs as one float32 matrix, plus t,
  smile_resid, iv and smile_iv, all rows sorted by t (stable sort). Targets stay float64 (30 MB
  each) so the fits are bit-identical to the in-process code. Fits read the cache as memmaps.
- Rows sorted by t make every fold a slice: train = [0, n_train) (t < month start - embargo),
  test = [lo, hi). Slices of a memmap are views; the one full-size copy per fit is the scaled
  training window (float32).
- Unit of work = (month, model, seed), run in a fresh subprocess so all memory is returned to
  the OS. Each finished unit is saved at once (predictions .npy, then metadata .json as the
  completion marker) under data/phase2/step3/runs/<key>/<month>/; a rerun skips finished units.
  key = hash of hyperparameters (vol_models.signature), dataset size and mtime, embargo and
  training cap, so a saved unit is never reused under different settings.
- Peak memory (peak working set) of every fit is logged and written to
  results/phase2_step3_fits.csv with epochs, validation loss and training rows.
- Ablation (smile_huberlin_s*, added after the step 3 results): its units are saved in their
  own run folder, keyed on run_key plus vol_models.ablation_signature(), so the 91 step 3 fits
  are reused unchanged and the ablation fits are never reused under other settings.
- Guard (src/models/guard.py): smile_mlp_guard_s* = smile_mlp_s* with the trailing smile
  where rv_24h or baseline_atm_iv exceeds the fold's training 99th percentile. Post-processing
  of saved predictions, no refit; thresholds and firing rates go to
  results/phase2_guard_thresholds.csv.
- --max-train-rows N: train on the N most recent rows of each training window (before rows
  without a target are dropped), for every model and month alike. Default: no cap.
When every unit is done, the saved predictions are scored by evaluation.run and reported by
evaluation.report, exactly as an in-process run would be.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.db.connection import REPO_ROOT
from src.models import evaluation as ev
from src.models import guard as gd
from src.models import vol_models as vm

DATA = REPO_ROOT / "data" / "phase2" / "vol_dataset.parquet"
STEP3_DIR = REPO_ROOT / "data" / "phase2" / "step3"
CACHE_ARRAYS = ("X", "t", "smile_resid", "iv", "smile_iv", "order")


def data_key(path: Path) -> str:
    st = os.stat(path)
    return hashlib.sha1(repr((st.st_size, st.st_mtime_ns)).encode()).hexdigest()[:12]


def run_key(path: Path, max_train_rows: int | None, extra: str | None = None) -> str:
    """extra=None gives the step 3 key unchanged; the ablation passes its own signature."""
    parts = (vm.signature(), data_key(path), ev.EMBARGO_MS, max_train_rows)
    if extra is not None:
        parts += (extra,)
    return hashlib.sha1(repr(parts).encode()).hexdigest()[:12]


# ---- cache ----

def build_cache(path: Path, out: Path) -> None:
    """Write the time-sorted cache for `path` to `out` (atomic: built in a temp dir, renamed)."""
    import pyarrow.parquet as pq
    cols = sorted(set(vm.DATA_COLS + ["t", "smile_resid", "iv", "smile_iv"]))
    df = pq.read_table(path, columns=cols, read_dictionary=["currency"]).to_pandas()
    order = np.argsort(df["t"].to_numpy(np.int64), kind="stable")
    df = df.iloc[order].reset_index(drop=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    np.save(tmp / "X.npy", vm.design(df))
    np.save(tmp / "t.npy", df["t"].to_numpy(np.int64))
    for c in ("smile_resid", "iv", "smile_iv"):
        np.save(tmp / f"{c}.npy", df[c].to_numpy(np.float64))
    np.save(tmp / "order.npy", order.astype(np.int64))
    os.replace(tmp, out)


def load_cache(d: Path) -> dict[str, np.ndarray]:
    return {a: np.load(d / f"{a}.npy", mmap_mode="r") for a in CACHE_ARRAYS}


# ---- folds and units ----

@dataclass(frozen=True)
class Fold:
    month: str
    n_train: int     # train = sorted rows [0, n_train)
    lo: int          # test = sorted rows [lo, hi)
    hi: int


def folds(t_sorted: np.ndarray) -> list[Fold]:
    """evaluation.monthly_splits on time-sorted rows, as slices (checked contiguous)."""
    out = []
    for month, train, test in ev.monthly_splits(pd.Series(np.asarray(t_sorted))):
        n_train = int(train.sum())
        idx = np.flatnonzero(test)
        lo, hi = int(idx[0]), int(idx[-1]) + 1
        if not (train[:n_train].all() and hi - lo == len(idx)):
            raise ValueError("rows are not sorted by time")
        out.append(Fold(month, n_train, lo, hi))
    return out


def make_model(name: str):
    for m in vm.all_models() + vm.ablation_models():
        if m.name == name:
            return m
    raise KeyError(name)


def unit_paths(run_dir: Path, month: str, name: str) -> tuple[Path, Path]:
    return run_dir / month / f"{name}.npy", run_dir / month / f"{name}.json"


def is_done(run_dir: Path, month: str, name: str) -> bool:
    p, j = unit_paths(run_dir, month, name)
    return p.exists() and j.exists()


def peak_mb() -> float:
    """Peak memory of this process in MB: peak working set on Windows, max RSS elsewhere."""
    import psutil
    mi = psutil.Process().memory_info()
    if hasattr(mi, "peak_wset"):
        return mi.peak_wset / 2 ** 20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def fit_unit(cache: dict, fold: Fold, name: str, max_train_rows: int | None) -> tuple[np.ndarray, dict]:
    """Fit model `name` on the fold's training window, predict its test month (sorted order)."""
    lo_train = 0 if max_train_rows is None else max(0, fold.n_train - max_train_rows)
    m = make_model(name)
    target = cache["smile_resid"] if m.residual else cache["iv"]
    t0 = time.perf_counter()
    m.fit_arrays(cache["X"], target, lo_train, fold.n_train)
    pred = np.asarray(m.predict_arrays(cache["X"], cache["smile_iv"], fold.lo, fold.hi), float)
    meta = {"month": fold.month, "model": name, "train_window_rows": fold.n_train - lo_train,
            "train_rows": int(m.train_rows), "test_rows": fold.hi - fold.lo,
            "epochs": getattr(m, "epochs", None), "val_loss": getattr(m, "val_loss", None),
            "seconds": round(time.perf_counter() - t0, 1), "max_train_rows": max_train_rows}
    del m
    gc.collect()
    return pred, meta


def save_unit(run_dir: Path, month: str, name: str, pred: np.ndarray, meta: dict) -> None:
    """Predictions first, metadata last: the .json marks the unit complete. Both atomic."""
    p, j = unit_paths(run_dir, month, name)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.stem + ".tmp.npy")
    np.save(tmp, pred)
    os.replace(tmp, p)
    tmpj = j.with_suffix(".json.tmp")
    tmpj.write_text(json.dumps(meta))
    os.replace(tmpj, j)


def load_fits(*run_dirs: Path) -> pd.DataFrame:
    rows = [json.loads(j.read_text()) for d in run_dirs for j in sorted(d.glob("*/*.json"))]
    return pd.DataFrame(rows)


def assemble(cache: dict, fs: list[Fold], dirs: dict[str, Path]) -> dict[str, np.ndarray]:
    """Saved predictions -> one array per model in the parquet's original row order.
    dirs: model name -> its run folder."""
    order = np.asarray(cache["order"])
    out = {}
    for n, run_dir in dirs.items():
        full = np.full(len(order), np.nan)
        for f in fs:
            full[order[f.lo:f.hi]] = np.load(unit_paths(run_dir, f.month, n)[0])
        out[n] = full
    return out


def guarded(cache: dict, fs: list[Fold], preds: dict[str, np.ndarray],
            names: list[str]) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Guard (src/models/guard.py) applied to each model in `names`, fold by fold.
    Thresholds use the fold's training window [0, n_train) rows with a smile_resid target
    (the rows smile_mlp is trained on). Returns {name -> name with _guard inserted before the
    seed suffix: guarded predictions, original row order} and a table of thresholds and the
    share of test rows with a smile on which the guard fires, per month and currency."""
    X, order = cache["X"], np.asarray(cache["order"])
    j_rv, j_atm = vm.FULL_COLS.index("rv_24h"), vm.FULL_COLS.index("baseline_atm_iv")
    j_eth = vm.FULL_COLS.index("is_eth")
    resid, smile_sorted = cache["smile_resid"], np.asarray(cache["smile_iv"])
    smile = np.full(len(order), np.nan)
    smile[order] = smile_sorted
    fired = np.zeros(len(order), bool)
    rows = []
    for f in fs:
        q_rv, q_atm = gd.thresholds(X[:f.n_train, j_rv], X[:f.n_train, j_atm],
                                    np.isfinite(resid[:f.n_train]))
        m = gd.mask(X[f.lo:f.hi, j_rv], X[f.lo:f.hi, j_atm], q_rv, q_atm)
        fired[order[f.lo:f.hi]] = m
        has_smile = np.isfinite(smile_sorted[f.lo:f.hi])
        eth = X[f.lo:f.hi, j_eth] == 1
        for cur, sel in (("BTC", ~eth), ("ETH", eth)):
            s = sel & has_smile
            rows.append({"month": f.month, "currency": cur, "q_rv": q_rv, "q_atm": q_atm,
                         "rows_with_smile": int(s.sum()), "fired": int((m & s).sum()),
                         "fired_share": float((m & s).sum() / max(1, s.sum()))})
    out = {}
    for n in names:
        base, _, seed = n.rpartition("_s")
        out[f"{base}_guard_s{seed}"] = gd.apply(preds[n], smile, fired)
    return out, pd.DataFrame(rows)


@dataclass
class Precomputed:
    """A model whose walk-forward predictions were made by step 3 units (fit does nothing)."""
    name: str
    full: np.ndarray
    needs_train: bool = False

    def fit(self, df, train_idx) -> None:
        return None

    def predict(self, df, test_idx) -> np.ndarray:
        return self.full[test_idx]


# ---- entry points ----

def unit_main(args) -> None:
    cache = load_cache(Path(args.cache))
    fold = next(f for f in folds(cache["t"]) if f.month == args.month)
    pred, meta = fit_unit(cache, fold, args.model, args.max_train_rows)
    meta["peak_mb"] = round(peak_mb(), 1)
    save_unit(Path(args.run_dir), args.month, args.model, pred, meta)
    ep = f"{meta['epochs']} epochs, val loss {meta['val_loss']:.4f}, " if meta["epochs"] else ""
    print(f"{args.month} {args.model}: {ep}train rows {meta['train_rows']}, "
          f"{meta['seconds']} s, peak {meta['peak_mb']:.0f} MB", flush=True)


def driver(args) -> None:
    data = Path(args.data)
    cache_dir = STEP3_DIR / f"cache_{data_key(data)}"
    if not cache_dir.exists():
        print(f"building cache {cache_dir}", flush=True)
        subprocess.run([sys.executable, "-u", "-m", "src.models.step3", "build-cache",
                        "--data", str(data), "--cache", str(cache_dir)], cwd=REPO_ROOT, check=True)
    cache = load_cache(cache_dir)
    fs = folds(cache["t"])
    run_dir = STEP3_DIR / "runs" / run_key(data, args.max_train_rows)
    abl_dir = STEP3_DIR / "runs" / run_key(data, args.max_train_rows, vm.ablation_signature())
    for d, extra in ((run_dir, None), (abl_dir, vm.ablation_signature())):
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps(
            {"signature": vm.signature(), "ablation_signature": extra, "data": str(data),
             "data_key": data_key(data), "embargo_ms": ev.EMBARGO_MS,
             "max_train_rows": args.max_train_rows}, indent=1))
    dirs = {m.name: run_dir for m in vm.all_models()}
    dirs.update({m.name: abl_dir for m in vm.ablation_models()})
    names = list(dirs)
    print(f"run dirs {run_dir}, {abl_dir}; {len(fs)} months x {len(names)} fits", flush=True)
    for f in fs:
        for n in names:
            run_dir_n = dirs[n]
            if is_done(run_dir_n, f.month, n):
                print(f"{f.month} {n}: done, skipped", flush=True)
                continue
            cmd = [sys.executable, "-u", "-m", "src.models.step3", "unit", "--cache", str(cache_dir),
                   "--run-dir", str(run_dir_n), "--month", f.month, "--model", n]
            if args.max_train_rows is not None:
                cmd += ["--max-train-rows", str(args.max_train_rows)]
            r = subprocess.run(cmd, cwd=REPO_ROOT)
            if r.returncode != 0:
                sys.exit(f"{f.month} {n} failed (exit code {r.returncode}); rerun to resume")
        fits = load_fits(run_dir, abl_dir)
        mf = fits[fits["month"] == f.month]
        print(f"== fold {f.month}: train window {f.n_train} rows, peak memory max "
              f"{mf['peak_mb'].max():.0f} MB ({mf.loc[mf['peak_mb'].idxmax(), 'model']})", flush=True)
    fits = load_fits(run_dir, abl_dir)
    fits.to_csv(REPO_ROOT / "results" / "phase2_step3_fits.csv", index=False)
    print("\n== peak memory by fold (MB) ==")
    print(fits.pivot(index="month", columns="model", values="peak_mb").round(0).to_string())
    preds = assemble(cache, fs, dirs)
    gpreds, gtab = guarded(cache, fs, preds, [n for n in names if n.startswith("smile_mlp_s")])
    gtab.to_csv(REPO_ROOT / "results" / "phase2_guard_thresholds.csv", index=False,
                float_format="%.6g")
    print("\n== guard: thresholds and share of test rows (with a smile) where it fires ==")
    print(gtab.round(4).to_string(index=False))
    preds.update(gpreds)
    names = names + list(gpreds)
    del cache
    df = pd.read_parquet(data, columns=ev.EVAL_COLS)
    df["currency"] = df["currency"].astype("category")
    models = list(ev.BENCHMARKS) + [Precomputed(n, preds[n]) for n in names]
    err, cov = ev.run(df, models, log=lambda m: print(m, flush=True))
    ev.report(err, cov, with_gains=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd")
    b = sub.add_parser("build-cache")
    b.add_argument("--data", required=True)
    b.add_argument("--cache", required=True)
    u = sub.add_parser("unit")
    for a in ("--cache", "--run-dir", "--month", "--model"):
        u.add_argument(a, required=True)
    u.add_argument("--max-train-rows", type=int, default=None)
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--max-train-rows", type=int, default=None)
    args = ap.parse_args()
    if args.cmd == "build-cache":
        build_cache(Path(args.data), Path(args.cache))
    elif args.cmd == "unit":
        unit_main(args)
    else:
        driver(args)


if __name__ == "__main__":
    main()
