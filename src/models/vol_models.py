"""Phase 2 models on the trade-IV dataset: design matrix, ridge and MLP corrections to the smile.

All hyperparameters are module constants, fixed before any test result (docs/phase2_dataset.md).
Interfaces (see _Base): fit(df, train_idx), predict(df, test_idx), and the array versions used
by src/models/step3.py; predictions are trade IV (decimal), NaN = no prediction.
Units: inputs as in the dataset (decimals, years); model targets in vol points.

Design matrix (raw, before scaling), one row per trade:
    k, k/sqrt(T), T, baseline_atm_iv, smile_a, smile_b, smile_c, rv_24h, rr25, direction_sign,
    is_eth, and missing flags for baseline_atm_iv, rr25, rv_24h.
smile_a/b/c are the trailing smile's coefficients (sigma = a + b k + c k^2). MLP-only drops them.
Scaling (Standardizer): mean and std of each column over the training rows only (NaN ignored);
x -> (x - mean) / std, NaN -> 0 (the training mean), clipped to [-CLIP, CLIP].
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ---- Fixed hyperparameters ----
CLIP = 10.0                    # standardized inputs clipped to +-10 (wild parabola coefficients)
RIDGE_ALPHA = 1.0              # on standardized inputs; n is 1e4 to 1e6, so close to OLS
HIDDEN = (64, 64, 32)          # MLP hidden layers, SiLU
HUBER_DELTA_VP = 1.0           # Huber delta in vol points
LR = 1e-3
WEIGHT_DECAY = 1e-4            # AdamW
BATCH = 4096
MAX_EPOCHS = 30
PATIENCE = 3                   # early stopping on validation Huber loss
VAL_FRACTION = 0.10            # last 10% of each training fold by time
SEEDS = (0, 1, 2)

FULL_COLS = ["k", "k_sqrtT", "T", "baseline_atm_iv", "smile_a", "smile_b", "smile_c", "rv_24h",
             "rr25", "direction_sign", "is_eth", "miss_baseline", "miss_rr25", "miss_rv"]
NO_SMILE_COLS = [c for c in FULL_COLS if c not in ("smile_a", "smile_b", "smile_c")]
DATA_COLS = ["k", "T", "baseline_atm_iv", "smile_a", "smile_b", "smile_c", "rv_24h", "rr25",
             "direction_sign", "currency"]

_DESIGN_CACHE: dict[int, tuple[pd.DataFrame, np.ndarray]] = {}


def design(df: pd.DataFrame) -> np.ndarray:
    """Raw design matrix (float32, columns FULL_COLS) for every row of df; cached per frame."""
    key = id(df)
    hit = _DESIGN_CACHE.get(key)
    if hit is not None and hit[0] is df:
        return hit[1]
    T = df["T"].to_numpy(float)
    cols = {
        "k": df["k"].to_numpy(float), "k_sqrtT": df["k"].to_numpy(float) / np.sqrt(T), "T": T,
        "baseline_atm_iv": df["baseline_atm_iv"].to_numpy(float),
        "smile_a": df["smile_a"].to_numpy(float), "smile_b": df["smile_b"].to_numpy(float),
        "smile_c": df["smile_c"].to_numpy(float), "rv_24h": df["rv_24h"].to_numpy(float),
        "rr25": df["rr25"].to_numpy(float), "direction_sign": df["direction_sign"].to_numpy(float),
        "is_eth": (df["currency"] == "ETH").to_numpy(float),
        "miss_baseline": df["baseline_atm_iv"].isna().to_numpy(float),
        "miss_rr25": df["rr25"].isna().to_numpy(float), "miss_rv": df["rv_24h"].isna().to_numpy(float),
    }
    X = np.empty((len(df), len(FULL_COLS)), np.float32)
    for j, c in enumerate(FULL_COLS):
        X[:, j] = cols[c]
    _DESIGN_CACHE.clear()
    _DESIGN_CACHE[key] = (df, X)
    return X


def register_design(df: pd.DataFrame, X: np.ndarray) -> None:
    """Use a design matrix built from another frame with the same rows (lets callers drop the
    input columns afterwards to save memory)."""
    if len(X) != len(df):
        raise ValueError("design matrix and frame differ in length")
    _DESIGN_CACHE.clear()
    _DESIGN_CACHE[id(df)] = (df, X)


@dataclass
class Standardizer:
    """Column scaling fitted on training rows only."""
    mean: np.ndarray = field(default=None)
    std: np.ndarray = field(default=None)

    def fit(self, X: np.ndarray) -> "Standardizer":
        self.mean = np.nanmean(X, axis=0).astype(np.float32)
        sd = np.nanstd(X, axis=0).astype(np.float32)
        self.mean = np.where(np.isfinite(self.mean), self.mean, 0.0).astype(np.float32)
        self.std = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0).astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mean) / self.std
        Z = np.where(np.isfinite(Z), Z, 0.0)
        return np.clip(Z, -CLIP, CLIP).astype(np.float32)

    def transform_rows(self, X: np.ndarray, lo: int, hi: int, idx: list[int]) -> np.ndarray:
        """transform(X[lo:hi, idx]) built CHUNK rows at a time: one float32 output array and
        no full-size temporaries. X may be a read-only memmap."""
        out = np.empty((hi - lo, len(idx)), np.float32)
        for i in range(lo, hi, CHUNK):
            j = min(i + CHUNK, hi)
            out[i - lo:j - lo] = self.transform(X[i:j][:, idx])
        return out


CHUNK = 262_144                # rows per chunk in chunked scaling, ridge sums and prediction


def col_index(cols: list[str]) -> list[int]:
    return [FULL_COLS.index(c) for c in cols]


def split_fit_val(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """rows in time order -> (first 90%, last VAL_FRACTION) for MLP training and validation."""
    n_val = max(1, int(round(VAL_FRACTION * len(rows))))
    return rows[:-n_val], rows[-n_val:]


class _Base:
    """Shared target handling. residual=True: y = smile_resid (vp), prediction smile_iv + y_hat.
    residual=False: y = iv (vp), prediction y_hat. Rows without a target are not trained on;
    residual models predict NaN where smile_iv is NaN.

    Two interfaces with the same math:
    - fit(df, train_idx) / predict(df, test_idx): DataFrame rows, any order (used by tests and
      the in-process harness).
    - fit_arrays(X, target, lo, hi) / predict_arrays(X, smile_iv, lo, hi): X the full design
      matrix (FULL_COLS, float32, may be a memmap), target the raw target column (decimal,
      NaN = no target), rows sorted by time, training rows the contiguous slice [lo, hi). Used by
      src/models/step3.py so a fold is a view of a memory-mapped file, not a copy.
    """
    needs_train = True

    def __init__(self, name: str, residual: bool, cols: list[str]):
        self.name, self.residual, self.cols = name, residual, cols
        self.idx = col_index(cols)

    def _target_col(self, df):
        return (df["smile_resid"] if self.residual else df["iv"]).to_numpy(float)

    def fit(self, df, train_idx):
        rows = np.asarray(train_idx, dtype=np.int64)
        rows = rows[np.argsort(df["t"].to_numpy()[rows], kind="stable")]     # time order
        self._fit_rows(design(df), self._target_col(df), rows)

    def fit_arrays(self, X, target, lo: int, hi: int):
        rows = lo + np.flatnonzero(np.isfinite(target[lo:hi]))             # already in time order
        self._fit_rows(X, target, rows)

    def _fit_rows(self, X, target, rows):
        """rows: training candidates in time order; rows without a target are dropped."""
        raise NotImplementedError

    def _scaled(self, X, rows):
        """(Z_span, offsets): the span min(rows)..max(rows) of X scaled in chunks, and the
        offsets of rows in it, so Z_span[offsets] = transform(X[rows]). With rows sorted by time
        in a time-sorted X (fit_arrays) the span is the training window itself, one float32
        copy. In the DataFrame path the span may hold extra rows; they are scaled with the
        training statistics but never indexed."""
        lo, hi = int(rows.min()), int(rows.max()) + 1
        return self.sc.transform_rows(X, lo, hi, self.idx), rows - lo

    def predict(self, df, test_idx):
        base = df["smile_iv"].to_numpy(float)[test_idx] if self.residual else None
        return self._finish(base, self._predict_z(self.sc.transform(design(df)[np.ix_(test_idx, self.idx)])))

    def predict_arrays(self, X, smile_iv, lo: int, hi: int):
        base = np.asarray(smile_iv[lo:hi], float) if self.residual else None
        return self._finish(base, self._predict_z(self.sc.transform_rows(X, lo, hi, self.idx)))

    def _predict_z(self, Z: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _finish(self, base, yhat_vp):
        if self.residual:
            return base + yhat_vp / 100           # NaN where there is no smile
        return yhat_vp / 100


class RidgeModel(_Base):
    """Math: with Z standardized on train, beta = (Z'Z + alpha I)^-1 Z'(y - mean(y)),
    y_hat = mean(y) + Z beta. Fitted on all training rows (no early stopping needed).
    Z'Z and Z'(y - mean y) are summed over row chunks in float64 (same sums, less memory)."""

    def __init__(self, name="smile_ridge", residual=True, cols=FULL_COLS, alpha=RIDGE_ALPHA):
        super().__init__(name, residual, cols)
        self.alpha = alpha

    def _fit_rows(self, X, target, rows):
        rows = rows[np.isfinite(target[rows])]
        self.train_rows = len(rows)
        self.sc = Standardizer().fit(X[np.ix_(rows, self.idx)])
        y = target[rows] * 100
        self.y0 = y.mean()
        d = len(self.idx)
        A, b = self.alpha * np.eye(d), np.zeros(d)
        for i in range(0, len(rows), CHUNK):
            r = rows[i:i + CHUNK]
            Zc = self.sc.transform(X[np.ix_(r, self.idx)]).astype(np.float64)
            A += Zc.T @ Zc
            b += Zc.T @ (y[i:i + CHUNK] - self.y0)
        self.beta = np.linalg.solve(A, b)

    def _predict_z(self, Z):
        return np.concatenate([self.y0 + Z[i:i + CHUNK].astype(np.float64) @ self.beta
                               for i in range(0, len(Z), CHUNK)]) if len(Z) else np.array([])


class MLPModel(_Base):
    """MLP with `hidden` SiLU layers (default HIDDEN; hidden=() is a linear model), Huber loss (delta HUBER_DELTA_VP) on y - mean(y), AdamW.
    Validation = last VAL_FRACTION of the training rows by time; stop after PATIENCE epochs
    without improvement in validation loss, restore the best weights. Seed fixes the initial
    weights and the shuffling."""

    def __init__(self, name: str, residual: bool, cols: list[str], seed: int,
                 hidden: tuple[int, ...] = HIDDEN):
        super().__init__(name, residual, cols)
        self.seed, self.hidden = seed, tuple(hidden)

    def _fit_rows(self, X, target, rows):
        import torch
        rows = rows[np.isfinite(target[rows])]
        fit_rows, val_rows = split_fit_val(rows)
        self.train_rows = len(rows)
        # Scaling stats from the fit rows only (one temporary copy, freed at once).
        self.sc = Standardizer().fit(X[np.ix_(fit_rows, self.idx)])
        yf = target[fit_rows] * 100
        self.y0 = float(yf.mean())
        yf_t = torch.from_numpy((yf - self.y0).astype(np.float32))
        yv_t = torch.from_numpy((target[val_rows] * 100 - self.y0).astype(np.float32))
        del yf
        # Z: the only full-size copy, the scaled span of all training rows. Batches index it
        # with fit_rows, so batch values equal the old Xf_t[b] exactly (same seed -> same fit).
        Z, off = self._scaled(X, rows)
        Z_t = torch.from_numpy(Z)                              # shares memory with Z
        fit_t = torch.from_numpy(off[:len(fit_rows)])
        Xv_t = Z_t[torch.from_numpy(off[len(fit_rows):])]      # 10% copy, evaluated in one pass
        del off
        torch.manual_seed(self.seed)
        layers, d = [], Z.shape[1]
        for h in self.hidden:
            layers += [torch.nn.Linear(d, h), torch.nn.SiLU()]
            d = h
        layers.append(torch.nn.Linear(d, 1))
        net = torch.nn.Sequential(*layers)
        opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        loss_fn = torch.nn.HuberLoss(delta=HUBER_DELTA_VP)
        gen = torch.Generator().manual_seed(self.seed)
        best, best_state, bad, self.epochs = np.inf, None, 0, 0
        for epoch in range(MAX_EPOCHS):
            net.train()
            perm = torch.randperm(len(fit_t), generator=gen)
            for i in range(0, len(perm), BATCH):
                b = perm[i:i + BATCH]
                opt.zero_grad()
                loss = loss_fn(net(Z_t[fit_t[b]]).squeeze(1), yf_t[b])
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                v = float(loss_fn(net(Xv_t).squeeze(1), yv_t))
            self.epochs = epoch + 1
            if v < best - 1e-6:
                best, bad = v, 0
                best_state = {k: t.clone() for k, t in net.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        net.load_state_dict(best_state)
        self.net, self.val_loss = net, best
        del Z_t, Z, fit_t, Xv_t, yf_t, yv_t, opt, best_state  # free before predict
        import gc
        gc.collect()

    def _predict_z(self, Z):
        import torch
        Zt = torch.from_numpy(Z)
        self.net.eval()
        with torch.no_grad():
            out = np.concatenate([self.net(Zt[i:i + 65536]).squeeze(1).numpy()
                                  for i in range(0, len(Zt), 65536)]) if len(Zt) else np.array([])
        return self.y0 + out.astype(float)


def signature() -> str:
    """Hyperparameters as text, for evaluation checkpoint keys."""
    return repr((CLIP, RIDGE_ALPHA, HIDDEN, HUBER_DELTA_VP, LR, WEIGHT_DECAY, BATCH, MAX_EPOCHS,
                 PATIENCE, VAL_FRACTION, SEEDS, FULL_COLS, NO_SMILE_COLS))


def ablation_signature() -> str:
    """Hyperparameters of the ablation models: the MLP settings with no hidden layers."""
    return repr(("huberlin", (), HUBER_DELTA_VP, LR, WEIGHT_DECAY, BATCH, MAX_EPOCHS, PATIENCE,
                 VAL_FRACTION, SEEDS, FULL_COLS))


def ablation_models() -> list:
    """Phase 2 ablation, added after the step 3 results: smile + linear correction trained
    exactly like smile_mlp (Huber loss, AdamW, early stopping, same seeds) but with no hidden
    layers. Math: y_hat = y0 + w'z + b, minimizing mean Huber_delta(y - y_hat). smile_mlp vs
    this isolates the nonlinearity; this vs smile_ridge isolates the loss (and optimizer)."""
    return [MLPModel(f"smile_huberlin_s{s}", True, FULL_COLS, s, hidden=()) for s in SEEDS]


def all_models() -> list:
    """Every Phase 2 step 3 model besides the two column benchmarks."""
    ms = [RidgeModel()]
    ms += [MLPModel(f"smile_mlp_s{s}", True, FULL_COLS, s) for s in SEEDS]
    ms += [MLPModel(f"mlp_only_s{s}", False, NO_SMILE_COLS, s) for s in SEEDS]
    return ms
