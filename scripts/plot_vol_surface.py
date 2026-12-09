"""Vol surface from the latest full cleaned snapshot per currency: plots and tables in results/.

Usage, from the repo root:
    .venv\\Scripts\\python.exe -m scripts.plot_vol_surface [--date 2026-12-09]

"Latest full snapshot": the latest ok collector run of the day whose cleaned row count is at least
FULL_SHARE of that currency's median cleaned rows per run (guards against a partial run).
Writes results/vol_smile.png, vol_atm_term.png, vol_rr_bf.png, vol_surface_heatmap.png,
vol_surface_metrics.csv (per expiry) and vol_calendar_violations.csv. Read-only on the database.
"""
import argparse
import datetime as dt

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from src.clean.filters import clean_quotes, load_day  # noqa: E402
from src.db.connection import REPO_ROOT  # noqa: E402
from src.pricing import surface as sf  # noqa: E402

FULL_SHARE = 0.9
K_GRID_CAL = np.round(np.arange(-1.0, 1.0001, 0.05), 4)  # calendar check grid, log-moneyness
K_GRID_MAP = np.round(np.arange(-1.0, 1.0001, 0.01), 4)  # heatmap grid

# Palette (dataviz reference instance): categorical slots 1-2, blue sequential ramp.
CCY_COLOR = {"BTC": "#257de0", "ETH": "#f47230"}
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
BLUE_ORDINAL = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]  # from step 250
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
RESULTS = REPO_ROOT / "results"


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_xlabel(xlabel, color=TEXT2)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2)


def pick_snapshot(clean: pd.DataFrame) -> pd.DataFrame:
    """Latest run per currency with cleaned rows >= FULL_SHARE * median cleaned rows per run."""
    out = []
    for ccy, g in clean.groupby("currency"):
        sizes = g.groupby("run_id").size()
        full = sizes[sizes >= FULL_SHARE * sizes.median()]
        run = g[g["run_id"].isin(full.index)].groupby("run_id")["exchange_ts"].max().idxmax()
        out.append(g[g["run_id"] == run])
    return pd.concat(out, ignore_index=True)


def ramp(n: int) -> list[str]:
    """n ordinal colors sampled along the blue ramp (light = short expiry)."""
    cmap = LinearSegmentedColormap.from_list("b", BLUE_ORDINAL)
    return [matplotlib.colors.to_hex(cmap(x)) for x in np.linspace(0, 1, n)]


def plot_smiles(snap: pd.DataFrame) -> None:
    ccys = sorted(snap["currency"].unique())
    fig, axes = plt.subplots(1, len(ccys), figsize=(6.5 * len(ccys), 4.6), sharey=True)
    for ax, ccy in zip(np.atleast_1d(axes), ccys):
        g = snap[snap["currency"] == ccy]
        expiries = sorted(g["expiry"].unique())
        for color, e in zip(ramp(len(expiries)), expiries):
            ge = g[g["expiry"] == e].sort_values("log_moneyness")
            days = ge["T"].median() * 365
            ax.plot(ge["log_moneyness"], ge["mid_iv"] * 100, color=color, lw=1.6,
                    marker="o", ms=2.5, label=f"{pd.Timestamp(e):%d%b%y} ({days:.0f}d)")
        ax.axvline(0, color="#bbbbbb", lw=0.8)
        ts = g["exchange_ts"].max()
        style(ax, f"{ccy} smile, mid IV (snapshot {ts:%Y-%m-%d %H:%M} UTC)",
              "log-moneyness k = ln(K/F)", "mid IV (vol points)")
        ax.legend(fontsize=7, frameon=False, ncol=2, title="expiry (days)", title_fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / "vol_smile.png", dpi=150)
    plt.close(fig)


def plot_term(metrics: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for ccy, m in metrics.groupby("currency"):
        m = m.dropna(subset=["atm_iv"])
        ax.plot(m["T"] * 365, m["atm_iv"] * 100, color=CCY_COLOR[ccy], lw=2, marker="o", ms=5,
                label=ccy)
        last = m.iloc[-1]
        ax.annotate(ccy, (last["T"] * 365, last["atm_iv"] * 100), xytext=(6, 0),
                    textcoords="offset points", va="center", color=TEXT, fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 7, 30, 90, 180, 365])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    style(ax, "ATM-forward IV term structure (k = 0, linear in k)", "days to expiry (log scale)",
          "ATM IV (vol points)")
    fig.tight_layout()
    fig.savefig(RESULTS / "vol_atm_term.png", dpi=150)
    plt.close(fig)


def plot_rr_bf(metrics: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, col, title in ((axes[0], "rr25", "25-delta risk reversal: IV(25C) - IV(25P)"),
                           (axes[1], "bf25", "25-delta butterfly: (IV(25C)+IV(25P))/2 - ATM IV")):
        for ccy, m in metrics.groupby("currency"):
            m = m.dropna(subset=[col])
            ax.plot(m["T"] * 365, m[col] * 100, color=CCY_COLOR[ccy], lw=2, marker="o", ms=5,
                    label=ccy)
        ax.axhline(0, color="#999999", lw=0.9)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 7, 30, 90, 180, 365])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        style(ax, title, "days to expiry (log scale)", "vol points")
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "vol_rr_bf.png", dpi=150)
    plt.close(fig)


def plot_heatmap(snap: pd.DataFrame) -> None:
    ccys = sorted(snap["currency"].unique())
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig, axes = plt.subplots(1, len(ccys), figsize=(6.5 * len(ccys), 4.6))
    for ax, ccy in zip(np.atleast_1d(axes), ccys):
        grid = sf.total_variance_grid(snap[snap["currency"] == ccy], K_GRID_MAP)
        piv = grid.pivot(index="expiry", columns="k", values="mid_iv").sort_index()
        days = grid.groupby("expiry")["T"].first().sort_index() * 365
        kc = piv.columns.to_numpy(dtype=float)
        x_edges = np.concatenate([kc - 0.005, [kc[-1] + 0.005]])  # cell edges around the 0.01 grid
        mesh = ax.pcolormesh(x_edges, np.arange(len(piv) + 1), piv.to_numpy() * 100, cmap=cmap)
        ax.set_yticks(np.arange(len(piv)) + 0.5)
        ax.set_yticklabels([f"{pd.Timestamp(e):%d%b%y} ({d:.0f}d)" for e, d in zip(piv.index, days)],
                           fontsize=7)
        style(ax, f"{ccy} mid IV surface (blank = not quoted after cleaning)",
              "log-moneyness k = ln(K/F)", "expiry (rows not to scale in T)")
        ax.grid(False)
        cb = fig.colorbar(mesh, ax=ax)
        cb.set_label("mid IV (vol points)", color=TEXT2)
    fig.tight_layout()
    fig.savefig(RESULTS / "vol_surface_heatmap.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--date", type=dt.date.fromisoformat,
                    default=dt.datetime.now(dt.timezone.utc).date(), help="UTC date, default today")
    args = ap.parse_args()

    clean, _ = clean_quotes(load_day(args.date))
    snap = pick_snapshot(clean)

    metrics, viols = [], []
    for ccy, g in snap.groupby("currency"):
        m = sf.expiry_metrics(g)
        m.insert(0, "currency", ccy)
        m.insert(1, "run_id", g["run_id"].iloc[0])
        m.insert(2, "snapshot_ts", g["exchange_ts"].max())
        metrics.append(m)
        v = sf.calendar_violations(sf.total_variance_grid(g, K_GRID_CAL))
        v.insert(0, "currency", ccy)
        viols.append(v)
    metrics = pd.concat(metrics, ignore_index=True)
    viols = pd.concat(viols, ignore_index=True)

    plot_smiles(snap)
    plot_term(metrics)
    plot_rr_bf(metrics)
    plot_heatmap(snap)
    metrics.to_csv(RESULTS / "vol_surface_metrics.csv", index=False, float_format="%.6g")
    viols.to_csv(RESULTS / "vol_calendar_violations.csv", index=False, float_format="%.6g")

    pd.set_option("display.width", 220)
    show = metrics.assign(days=metrics["T"] * 365, expiry=metrics["expiry"].dt.strftime("%Y-%m-%d"),
                          **{c: metrics[c] * 100 for c in ("atm_iv", "iv_25c", "iv_25p", "rr25", "bf25")})
    print(show[["currency", "run_id", "expiry", "days", "n", "k_min", "k_max",
                "atm_iv", "iv_25c", "iv_25p", "rr25", "bf25"]].round(3).to_string(index=False))
    n_checked = {ccy: int(sf.total_variance_grid(g, K_GRID_CAL).dropna(subset=["w_mid"])
                          .groupby("k").size().sub(1).clip(lower=0).sum())
                 for ccy, g in snap.groupby("currency")}
    print("\ncalendar pairs checked:", n_checked)
    print("calendar violations:", len(viols))
    if len(viols):
        print(viols.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
