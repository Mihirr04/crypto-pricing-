"""Phase 3 evaluation harness (no model here): per-fold PR-AUC, precision and recall at fixed
score thresholds, lift over the fold's base rate, all with standard errors clustered by 60 s
time window.

Inputs per fold: y (0/1 toxic label of that fold's table), score (any real score, higher = more
toxic, e.g. a predicted probability), t (ms). Rows with NaN y or score are ignored.

Math (G = number of clusters, clusters g = floor(t / CLUSTER_MS), clock-aligned windows; every
order and every sweep has a single t, so it lies in exactly one cluster):
- Precision, recall and base rate are ratios R = sum a_i / sum b_i (precision a = y f, b = f;
  recall a = y f, b = y; base rate a = y, b = 1; f = 1[score >= threshold]). Cluster-robust SE by
  linearisation: SE^2 = G / (G - 1) * sum_g (a_g - R b_g)^2 / (sum b)^2.
- Lift = precision / base rate = (A / B) / (C / D), A = sum y f, B = sum f, C = sum y, D = n.
  ln lift has cluster influence u_g = a_g / A - b_g / B - c_g / C + d_g / D, so
  SE(lift) = lift * sqrt(G / (G - 1) * sum_g u_g^2) (delta method).
- PR-AUC = average precision: AP = sum over distinct score levels, highest first, of
  (recall gain) x (precision at that level); tied scores form one block (no order dependence).
  SE by cluster bootstrap: resample G clusters with replacement (n_boot times), AP with the
  resampled cluster counts as row weights, SE = standard deviation of the bootstrap APs.
- Top fraction q: flag the ceil(q n) highest scores, ties broken at random (fixed seed). A
  constant score then flags a random q of rows: precision = base rate, recall = q, lift = 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CLUSTER_MS = 60_000
THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6)
TOP_FRACTIONS = (0.1, 0.2)
N_BOOT = 200


def clusters(t_ms: np.ndarray, width_ms: int = CLUSTER_MS) -> np.ndarray:
    """Dense cluster index 0..G-1 of floor(t / width)."""
    return pd.factorize(np.asarray(t_ms, np.int64) // width_ms, sort=True)[0]


def average_precision(y: np.ndarray, score: np.ndarray, w: np.ndarray | None = None) -> float:
    """Weighted average precision; tied scores are one block. NaN if there is no positive."""
    y = np.asarray(y, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    o = np.argsort(-np.asarray(score, float), kind="stable")
    s, tp_w, fp_w = np.asarray(score, float)[o], (y * w)[o], ((1 - y) * w)[o]
    last = np.r_[s[1:] != s[:-1], True]                  # last row of each tie block
    tp, fp = np.cumsum(tp_w)[last], np.cumsum(fp_w)[last]
    pos = tp[-1] if len(tp) else 0.0
    if pos <= 0:
        return float("nan")
    prec = tp / np.maximum(tp + fp, 1e-300)
    d_rec = np.diff(np.r_[0.0, tp]) / pos
    return float(np.sum(d_rec * prec))


def ratio_se(a: np.ndarray, b: np.ndarray, cl: np.ndarray) -> tuple[float, float]:
    """(R, cluster-robust SE) of R = sum a / sum b."""
    A, B = a.sum(), b.sum()
    if B <= 0:
        return float("nan"), float("nan")
    R = A / B
    ag, bg = np.bincount(cl, a), np.bincount(cl, b)
    G = len(ag)
    if G < 2:
        return float(R), float("nan")
    return float(R), float(np.sqrt(G / (G - 1) * np.sum((ag - R * bg) ** 2)) / B)


def lift_se(y: np.ndarray, f: np.ndarray, cl: np.ndarray) -> tuple[float, float]:
    """(lift, cluster-robust SE) of precision / base rate, delta method on ln lift."""
    A, B, C, D = (y * f).sum(), f.sum(), y.sum(), float(len(y))
    if min(A, B, C) <= 0:
        return float("nan"), float("nan")
    lift = (A / B) / (C / D)
    u = (np.bincount(cl, y * f) / A - np.bincount(cl, f) / B - np.bincount(cl, y) / C
         + np.bincount(cl, np.ones_like(y)) / D)
    G = len(u)
    return float(lift), float(lift * np.sqrt(G / (G - 1) * np.sum(u ** 2))) if G > 1 else float("nan")


def _ap_sorted(tp_w: np.ndarray, fp_w: np.ndarray, last: np.ndarray) -> float:
    """AP from per-row weighted positives/negatives already in descending-score order."""
    tp, fp = np.cumsum(tp_w)[last], np.cumsum(fp_w)[last]
    pos = tp[-1] if len(tp) else 0.0
    if pos <= 0:
        return float("nan")
    return float(np.sum(np.diff(np.r_[0.0, tp]) / pos * tp / np.maximum(tp + fp, 1e-300)))


def bootstrap_ap_se(y: np.ndarray, score: np.ndarray, cl: np.ndarray, n_boot: int = N_BOOT,
                    seed: int = 0) -> float:
    """SE of average precision by resampling clusters with replacement. The score order does not
    change between draws, so rows are sorted once and only the weights change."""
    G = int(cl.max()) + 1
    o = np.argsort(-np.asarray(score, float), kind="stable")
    s, y_o, cl_o = np.asarray(score, float)[o], np.asarray(y, float)[o], cl[o]
    last = np.r_[s[1:] != s[:-1], True]
    rng = np.random.default_rng(seed)
    aps = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)[cl_o]
        aps[b] = _ap_sorted(y_o * w, (1 - y_o) * w, last)
    return float(np.nanstd(aps, ddof=1))


def bootstrap_ap_diff(y: np.ndarray, s1: np.ndarray, s2: np.ndarray, cl: np.ndarray,
                      n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
    """(AP(s1) - AP(s2), paired cluster-bootstrap SE). Each draw resamples clusters once and
    scores both models on the same weighted sample, so shared label noise cancels."""
    y = np.asarray(y, float)
    G = int(cl.max()) + 1
    prep = []
    for sc in (s1, s2):
        o = np.argsort(-np.asarray(sc, float), kind="stable")
        ss = np.asarray(sc, float)[o]
        prep.append((o, np.r_[ss[1:] != ss[:-1], True]))
    rng = np.random.default_rng(seed)
    d = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)[cl]
        a = [_ap_sorted((y * w)[o], ((1 - y) * w)[o], last) for o, last in prep]
        d[b] = a[0] - a[1]
    point = average_precision(y, s1) - average_precision(y, s2)
    return float(point), float(np.nanstd(d, ddof=1))


def top_fraction_flags(score: np.ndarray, q: float, seed: int = 0) -> np.ndarray:
    """1.0 for the ceil(q n) highest scores (ties broken at random, fixed seed), else 0.0."""
    n = len(score)
    k = int(np.ceil(q * n))
    tie = np.random.default_rng(seed).random(n)
    o = np.lexsort((tie, -np.asarray(score, float)))
    f = np.zeros(n)
    f[o[:k]] = 1.0
    return f


def evaluate_fold(y, score, t_ms, thresholds=THRESHOLDS, n_boot: int = N_BOOT, seed: int = 0,
                  top_fractions=TOP_FRACTIONS) -> dict:
    """All metrics for one fold. Returns a flat dict (metric and metric_se keys)."""
    y, score, t = np.asarray(y, float), np.asarray(score, float), np.asarray(t_ms, np.int64)
    ok = np.isfinite(y) & np.isfinite(score)
    y, score, t = y[ok], score[ok], t[ok]
    cl = clusters(t)
    out = {"n": int(len(y)), "clusters": int(cl.max()) + 1 if len(cl) else 0}
    out["base_rate"], out["base_rate_se"] = ratio_se(y, np.ones_like(y), cl)
    out["pr_auc"] = average_precision(y, score)
    out["pr_auc_se"] = bootstrap_ap_se(y, score, cl, n_boot, seed) if n_boot else float("nan")
    out["pr_auc_lift"] = out["pr_auc"] / out["base_rate"]       # AP of a random score = base rate
    for thr in thresholds:
        f = (score >= thr).astype(float)
        out[f"flag_share@{thr}"] = f.mean()
        out[f"precision@{thr}"], out[f"precision@{thr}_se"] = ratio_se(y * f, f, cl)
        out[f"recall@{thr}"], out[f"recall@{thr}_se"] = ratio_se(y * f, y, cl)
        out[f"lift@{thr}"], out[f"lift@{thr}_se"] = lift_se(y, f, cl)
    for q in top_fractions:
        f = top_fraction_flags(score, q, seed)
        tag = f"top{int(round(q * 100))}"
        out[f"precision@{tag}"], out[f"precision@{tag}_se"] = ratio_se(y * f, f, cl)
        out[f"recall@{tag}"], out[f"recall@{tag}_se"] = ratio_se(y * f, y, cl)
        out[f"lift@{tag}"], out[f"lift@{tag}_se"] = lift_se(y, f, cl)
    return out


def evaluate(df: pd.DataFrame, y_col: str, score_col: str, fold_col: str = "fold", t_col: str = "t",
             thresholds=THRESHOLDS, n_boot: int = N_BOOT, top_fractions=TOP_FRACTIONS) -> pd.DataFrame:
    """One row per fold plus 'pooled' (all test rows together; clusters are global 60 s windows,
    so the pooled SE also accounts for windows shared across currencies)."""
    rows = []
    for f, g in df.groupby(fold_col, sort=True):
        rows.append({"fold": f, **evaluate_fold(g[y_col], g[score_col], g[t_col], thresholds, n_boot,
                                                top_fractions=top_fractions)})
    rows.append({"fold": "pooled", **evaluate_fold(df[y_col], df[score_col], df[t_col], thresholds, n_boot,
                                                   top_fractions=top_fractions)})
    return pd.DataFrame(rows)
