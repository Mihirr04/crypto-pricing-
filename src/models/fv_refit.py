"""Phase 4 fair value: refit the Phase 2 smile_mlp with saved weights, side-neutral predictions.

Usage, from the repo root:
    .venv\\Scripts\\python.exe -u -m src.models.fv_refit            # all months, 3 seeds, resumable
    .venv\\Scripts\\python.exe -m src.models.fv_refit assemble      # verification + side-neutral IV

Why: the Phase 2 MLP takes the taker direction as an input and predicts the trade's IV, so its
saved prediction for a buy sits near the ask (docs/phase4_design.md, decision 1 (a)). The refit
uses the frozen Phase 2 procedure unchanged (src/models/step3.fit_unit: same cache, folds,
1-day embargo, hyperparameters, seeds 0 to 2), then predicts each test row three times: with its
real direction (to check against the saved Phase 2 predictions), with direction +1 and with -1.

Side-neutral fair IV per trade = mean over seeds of (pred(+1) + pred(-1)) / 2; where the Phase 2
guard fires (fold thresholds on rv_24h and baseline ATM IV) the trailing smile IV is used, as in
smile_mlp_guard. Saved per unit in data/phase4/fv_refit/<month>/: weights (torch state_dict),
standardizer statistics and y0 (so the model can be applied to new rows), the three predictions.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.db.connection import REPO_ROOT
from src.models import guard as gd
from src.models import step3
from src.models import vol_models as vm

OUT = REPO_ROOT / "data" / "phase4" / "fv_refit"
SAVED_RUN = step3.STEP3_DIR / "runs" / "ed788a5382aa"        # Phase 2 run holding smile_mlp_s*
SEEDS = (0, 1, 2)
J_DIR = vm.FULL_COLS.index("direction_sign")


def cache_dir() -> Path:
    return step3.STEP3_DIR / f"cache_{step3.data_key(REPO_ROOT / 'data' / 'phase2' / 'vol_dataset.parquet')}"


def unit_dir(month: str, seed: int) -> Path:
    return OUT / month / f"smile_mlp_s{seed}"


def predict_with_direction(m, X, smile_iv, lo: int, hi: int, direction: float | None) -> np.ndarray:
    """m's prediction on sorted rows [lo, hi), with direction_sign set to `direction` (None = real)."""
    if direction is None:
        return np.asarray(m.predict_arrays(X, smile_iv, lo, hi), float)
    Xs = np.array(X[lo:hi], dtype=np.float32)
    Xs[:, J_DIR] = direction
    return np.asarray(m.predict_arrays(Xs, smile_iv[lo:hi], 0, hi - lo), float)


def unit_main(month: str, seed: int) -> None:
    import torch
    cache = step3.load_cache(cache_dir())
    fold = next(f for f in step3.folds(cache["t"]) if f.month == month)
    m = step3.make_model(f"smile_mlp_s{seed}")
    m.fit_arrays(cache["X"], cache["smile_resid"], 0, fold.n_train)
    d = unit_dir(month, seed)
    d.mkdir(parents=True, exist_ok=True)
    for name, direction in (("pred_real", None), ("pred_buy", 1.0), ("pred_sell", -1.0)):
        np.save(d / f"{name}.npy", predict_with_direction(m, cache["X"], cache["smile_iv"], fold.lo, fold.hi, direction))
    torch.save(m.net.state_dict(), d / "weights.pt")
    np.savez(d / "standardizer.npz", **{k: np.asarray(v) for k, v in vars(m.sc).items() if isinstance(v, (np.ndarray, float, int))})
    (d / "meta.json").write_text(json.dumps({"month": month, "seed": seed, "epochs": m.epochs, "val_loss": m.val_loss,
                                             "train_rows": int(m.train_rows), "y0": m.y0, "lo": fold.lo, "hi": fold.hi,
                                             "n_train": fold.n_train, "cols": m.cols, "hidden": list(m.hidden)}))
    print(f"{month} s{seed}: {m.epochs} epochs, val loss {m.val_loss:.4f}", flush=True)


def driver() -> None:
    cache = step3.load_cache(cache_dir())
    for f in step3.folds(cache["t"]):
        for s in SEEDS:
            if (unit_dir(f.month, s) / "meta.json").exists():
                continue
            subprocess.run([sys.executable, "-u", "-m", "src.models.fv_refit", "unit", f.month, str(s)],
                           cwd=REPO_ROOT, check=True)


def assemble() -> pd.DataFrame:
    """Verification table, and data/phase4/fair_iv_mlp.parquet: trade_id, side-neutral guarded
    fair IV, the guard flag, and the month of the fold that produced it."""
    cache = step3.load_cache(cache_dir())
    fs = step3.folds(cache["t"])
    order = np.asarray(cache["order"])
    X, resid, smile = cache["X"], cache["smile_resid"], np.asarray(cache["smile_iv"])
    j_rv, j_atm = vm.FULL_COLS.index("rv_24h"), vm.FULL_COLS.index("baseline_atm_iv")
    ver, parts = [], []
    for f in fs:
        neutral = []
        for s in SEEDS:
            d = unit_dir(f.month, s)
            real = np.load(d / "pred_real.npy")
            saved = np.load(step3.unit_paths(SAVED_RUN, f.month, f"smile_mlp_s{s}")[0])
            ok = np.isfinite(real) & np.isfinite(saved)
            diff = np.abs(real[ok] - saved[ok]) * 100                           # vol points
            ver.append({"month": f.month, "seed": s, "rows": int(ok.sum()), "max_abs_diff_vp": diff.max(),
                        "median_abs_diff_vp": np.median(diff), "p99_abs_diff_vp": np.quantile(diff, 0.99),
                        "corr": np.corrcoef(real[ok], saved[ok])[0, 1],
                        "saved_epochs": json.loads(step3.unit_paths(SAVED_RUN, f.month, f"smile_mlp_s{s}")[1].read_text())["epochs"],
                        "refit_epochs": json.loads((d / "meta.json").read_text())["epochs"]})
            neutral.append((np.load(d / "pred_buy.npy") + np.load(d / "pred_sell.npy")) / 2)
        iv = np.mean(neutral, axis=0)
        q_rv, q_atm = gd.thresholds(X[:f.n_train, j_rv], X[:f.n_train, j_atm], np.isfinite(resid[:f.n_train]))
        fired = gd.mask(X[f.lo:f.hi, j_rv], X[f.lo:f.hi, j_atm], q_rv, q_atm)
        iv = gd.apply(iv, smile[f.lo:f.hi], fired)
        parts.append(pd.DataFrame({"row": order[f.lo:f.hi], "fair_iv_mlp": iv, "guard_fired": fired,
                                   "fv_fold": f.month, "fv_train_end_ms": int(cache["t"][f.n_train - 1])}))
    ds = pd.read_parquet(REPO_ROOT / "data" / "phase2" / "vol_dataset.parquet", columns=["trade_id", "t"])
    p = pd.concat(parts, ignore_index=True)
    p["trade_id"] = ds["trade_id"].to_numpy()[p["row"]]
    p["t"] = ds["t"].to_numpy()[p["row"]]
    assert (p["fv_train_end_ms"] < p["t"]).all()
    p.drop(columns="row").to_parquet(REPO_ROOT / "data" / "phase4" / "fair_iv_mlp.parquet")
    v = pd.DataFrame(ver)
    v.to_csv(REPO_ROOT / "results" / "phase4_fv_refit_check.csv", index=False, float_format="%.6g")
    return v


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "unit":
        unit_main(sys.argv[2], int(sys.argv[3]))
    elif len(sys.argv) > 1 and sys.argv[1] == "assemble":
        pd.set_option("display.width", 200)
        print(assemble().round(4).to_string(index=False))
    else:
        driver()
