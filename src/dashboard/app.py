"""Read-only dashboard over saved results: vol surface snapshots, Phase 2 models, Phase 4 grid.

    .venv\\Scripts\\python.exe -m uvicorn src.dashboard.app:app --port 8000
    (then open http://127.0.0.1:8000)

Reads only files already written by the pipeline: data/dashboard/surface_snapshots.parquet
(src.dashboard.export), results/phase2_*.csv and results/phase4_*.csv. No database access, no
model fitting, no replay. Charts are server-rendered matplotlib PNGs (inline base64), each next
to a table with the same numbers. Units: vols in vol points (vp), P&L in thousands of USD.
"""
from __future__ import annotations

import base64
import html
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import HTMLResponse  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from src.db.connection import REPO_ROOT  # noqa: E402
from src.pricing import surface as sf  # noqa: E402

RESULTS = REPO_ROOT / "results"
SNAPSHOTS = REPO_ROOT / "data" / "dashboard" / "surface_snapshots.parquet"

# The project's chart palette (scripts/plot_vol_surface.py): categorical slots in fixed order,
# a blue ordinal ramp for expiries (light = short), and a two-pole diverging pair for P&L sign.
SERIES = ["#257de0", "#f47230", "#2a9d5c", "#8a5cd6"]
POS, NEG = "#257de0", "#f47230"
BLUE_ORDINAL = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
PNL_LINES = ["spread", "adverse", "fees", "hedging", "funding", "residual"]
RES_SPLIT = ["res_model_gap", "res_delta", "res_gamma", "res_theta", "res_vega", "res_vega_convexity",
             "res_basis", "res_settlement", "res_unexplained"]

app = FastAPI(title="Crypto options pricing and market making (read-only)")

CSS = """body{font-family:system-ui,sans-serif;color:#191919;margin:24px auto;max-width:1150px;padding:0 16px}
nav a{margin-right:16px}table{border-collapse:collapse;font-size:13px;margin:8px 0 20px}
td,th{border-bottom:1px solid #e6e6e6;padding:3px 8px;text-align:right}th{color:#666}
td:first-child,th:first-child{text-align:left}tr.sel td{font-weight:600;background:#eef5fd}
.note{color:#666;font-size:13px;max-width:900px}img{max-width:100%}form{margin:8px 0 16px}"""


# ---- helpers ----

def page(title: str, body: str) -> HTMLResponse:
    nav = ('<nav><a href="/">Home</a><a href="/surface">Vol surface</a>'
           '<a href="/phase2">Phase 2 models</a><a href="/phase4">Phase 4 market making</a></nav>')
    return HTMLResponse(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
                        f"<style>{CSS}</style></head><body>{nav}<h1>{html.escape(title)}</h1>{body}</body></html>")


def read_csv(name: str) -> pd.DataFrame:
    p = RESULTS / name
    if not p.exists():
        raise HTTPException(404, f"missing saved result {name}; run the pipeline step that writes it")
    return pd.read_csv(p)


def png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return f'<img alt="chart" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_xlabel(xlabel, color=TEXT2)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TEXT2)


def table(df: pd.DataFrame, highlight: pd.Series | None = None) -> str:
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for i, (_, r) in enumerate(df.iterrows()):
        cls = ' class="sel"' if highlight is not None and bool(highlight.iloc[i]) else ""
        cells = "".join(f"<td>{html.escape(fmt(v))}</td>" for v in r)
        rows.append(f"<tr{cls}>{cells}</tr>")
    return f"<table><tr>{head}</tr>{''.join(rows)}</table>"


def fmt(v) -> str:
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return ""
        return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:,.3g}" if abs(v) < 1 else f"{v:,.2f}"
    return str(v)


# ---- pages ----

@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return page("Crypto options pricing and market making", """
<p class="note">Read-only views of saved results (development data only; the Phase 4 final test,
2026-12-11 to 2026-12-31, is pre-registered and pending).</p>
<ul><li><a href="/surface">Vol surface</a>: smiles, ATM term structure, 25-delta risk reversal and
butterfly for a chosen cleaned quote snapshot (2026-11-28 to 2026-12-09).</li>
<li><a href="/phase2">Phase 2 model comparison</a>: walk-forward IV errors, and the benchmark against
Deribit's strictly-prior mark.</li>
<li><a href="/phase4">Phase 4 grid and P&amp;L decomposition</a>: iteration 2 grid, the frozen
configuration, and the P&amp;L lines of any run.</li></ul>""")


def load_snapshots() -> pd.DataFrame:
    if not SNAPSHOTS.exists():
        raise HTTPException(404, "no exported snapshots; run: python -m src.dashboard.export")
    return pd.read_parquet(SNAPSHOTS)


@app.get("/surface", response_class=HTMLResponse)
def surface(ccy: str = "BTC", run_id: str | None = None) -> HTMLResponse:
    """run_id empty or missing: the latest snapshot of the currency."""
    df = load_snapshots()
    d = df[df["currency"] == ccy]
    if d.empty:
        raise HTTPException(404, f"no snapshots for {ccy}")
    runs = d.groupby("run_id")["snapshot_ts"].max().sort_values()
    if not run_id:
        run_id = int(runs.index[-1])
    elif not run_id.isdigit() or int(run_id) not in runs.index:
        raise HTTPException(404, f"run_id {run_id} is not a {ccy} snapshot")
    run_id = int(run_id)
    snap = d[d["run_id"] == run_id]
    ts = runs[run_id]
    opts = "".join(f'<option value="{r}"{" selected" if r == run_id else ""}>'
                   f'{pd.Timestamp(t):%Y-%m-%d %H:%M} UTC (run {r})</option>' for r, t in runs.items())
    ccy_opts = "".join(f'<option{" selected" if c == ccy else ""}>{c}</option>'
                       for c in sorted(df["currency"].unique()))
    form = (f'<form method="get">Currency <select name="ccy" onchange="this.form.run_id.value=\'\';'
            f'this.form.submit()">{ccy_opts}</select> Snapshot <select name="run_id">{opts}</select> '
            f'<button>Show</button></form>')
    metrics = sf.expiry_metrics(snap)

    fig, ax = plt.subplots(figsize=(9, 4.6))
    expiries = sorted(snap["expiry"].unique())
    cmap = LinearSegmentedColormap.from_list("b", BLUE_ORDINAL)
    for x, e in zip(np.linspace(0, 1, len(expiries)), expiries):
        g = snap[snap["expiry"] == e].sort_values("log_moneyness")
        ax.plot(g["log_moneyness"], g["mid_iv"] * 100, color=cmap(x), lw=2, marker="o", ms=3,
                label=f"{pd.Timestamp(e):%d%b%y} ({g['T'].median() * 365:.0f}d)")
    ax.axvline(0, color="#bbbbbb", lw=0.8)
    style(ax, f"{ccy} smiles, mid IV of clean OTM quotes", "log-moneyness k = ln(K/F)", "IV (vp)")
    ax.legend(fontsize=7, ncol=2, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    smile = png(fig)

    m = metrics.dropna(subset=["atm_iv"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, col, title in ((axes[0], "atm_iv", "ATM-forward IV (vp)"), (axes[1], "rr25", "RR25 = IV(25C) - IV(25P) (vp)"),
                           (axes[2], "bf25", "BF25 (vp)")):
        mm = metrics.dropna(subset=[col])
        ax.plot(mm["T"] * 365, mm[col] * 100, color=SERIES[0], lw=2, marker="o", ms=5)
        if col != "atm_iv":
            ax.axhline(0, color="#bbbbbb", lw=0.8)
        ax.set_xscale("log")
        style(ax, title, "days to expiry (log scale)", "vp")
    term = png(fig)
    tab = m.assign(expiry=m["expiry"].astype(str).str[:10], days=m["T"] * 365,
                   **{c: m[c] * 100 for c in ("atm_iv", "iv_25c", "iv_25p", "rr25", "bf25")})
    tab = tab[["expiry", "days", "n", "atm_iv", "iv_25c", "iv_25p", "rr25", "bf25"]]
    note = (f'<p class="note">Snapshot {pd.Timestamp(ts):%Y-%m-%d %H:%M:%S} UTC, {len(snap)} clean quotes '
            "(Phase 1 filters: valid two-sided quote, T >= 1 day, OTM, |k|/sqrt(T) <= 1.5, spread and "
            "parity checks). IVs are our Black-76 mid IVs off Deribit's underlying_price. Linear "
            "interpolation, no extrapolation; ATM is k = 0.</p>")
    return page(f"Vol surface: {ccy}", form + note + smile + term + "<h2>Per expiry (vp)</h2>" + table(tab))


@app.get("/phase2", response_class=HTMLResponse)
def phase2() -> HTMLResponse:
    ov = read_csv("phase2_eval_overall_seedagg.csv")
    ov = ov[["model", "mae_vp", "mae_vp_seed_std", "medae_vp", "bias_vp", "mae_coin", "mae_usd", "n", "seeds"]]
    body = ('<p class="note">Walk-forward by calendar month (expanding, 1-day embargo), 13 test months '
            "2025-12 to 2026-12-09, the 2,551,029 trades where every model has a prediction. Error = "
            "predicted IV - trade IV. MLP rows: mean over seeds 0 to 2 (seed std shown). smile_mlp_guard "
            "was designed after seeing December 2026, so it is not out of sample.</p>"
            "<h2>Phase 2 models, all test months</h2>" + table(ov))
    p = RESULTS / "phase2_vs_mark_overall.csv"
    if p.exists():
        vm = pd.read_csv(p).iloc[0]
        names = ["trailing_smile", "smile_mlp", "smile_mlp_guard", "mark_prior", "mark_at_t"]
        t = pd.DataFrame({"predictor": names,
                          "MAE (vp)": [vm[f"mae_{n}"] for n in names],
                          "median (vp)": [vm[f"medae_{n}"] for n in names],
                          "bias (vp)": [vm[f"bias_{n}"] for n in names],
                          "MAE (coin)": [vm[f"mae_coin_{n}"] for n in names],
                          "gain vs mark_prior (vp)": [vm.get(f"gain_{n}_vs_mark", np.nan) for n in names],
                          "day-clustered SE": [vm.get(f"se_{n}_vs_mark", np.nan) for n in names]})
        body += ("<h2>Benchmark: Deribit's strictly-prior mark</h2><p class='note'>mark_prior = Deribit mark IV "
                 "of the latest same-strike trade strictly before the trade, at most 1 h old. mark_at_t is the "
                 f"mark in the trade's own record (a reference, not a predictor). {int(vm['n']):,} trades with a "
                 "prior mark. Gain = |e_mark| - |e_model|; negative means the mark is better.</p>" + table(t))
        bm = pd.read_csv(RESULTS / "phase2_vs_mark_by_month.csv")
        fig, ax = plt.subplots(figsize=(9, 4))
        for c, (n, lab) in zip(SERIES, (("trailing_smile", "trailing smile"), ("smile_mlp", "smile + MLP"),
                                        ("mark_prior", "Deribit prior mark"))):
            ax.plot(bm["month"].astype(str), bm[f"mae_{n}"], color=c, lw=2, marker="o", ms=5, label=lab)
        style(ax, "MAE by test month (vp); December 2026 is 1 to 9 Dec", "test month", "MAE (vp)")
        ax.tick_params(axis="x", rotation=45)
        ax.legend(frameon=False)
        body += png(fig) + table(bm[["month", "n", "mae_trailing_smile", "mae_smile_mlp", "mae_mark_prior",
                                     "gain_smile_mlp_vs_mark", "se_smile_mlp_vs_mark"]])
    return page("Phase 2: model comparison", body)


def phase4_runs() -> pd.DataFrame:
    """All saved Phase 4 runs with their P&L lines (USD), one row per run, labelled by stage."""
    parts = []
    for stage, f in (("base", "phase4_base_summary.csv"), ("iteration 1", "phase4_iter1_summary.csv"),
                     ("iteration 2 grid", "phase4_iter2_grid.csv")):
        p = RESULTS / f
        if not p.exists():
            continue
        d = pd.read_csv(p)
        if "name" not in d.columns:
            d["name"] = d["strategy"] + "_" + d["overlay"]
        d.insert(0, "stage", stage)
        parts.append(d)
    if not parts:
        raise HTTPException(404, "no saved Phase 4 results")
    out = pd.concat(parts, ignore_index=True)
    out["key"] = out["stage"].str.replace(" ", "_") + ":" + out["name"]
    return out


@app.get("/phase4", response_class=HTMLResponse)
def phase4(run: str | None = None) -> HTMLResponse:
    runs = phase4_runs()
    grid = runs[runs["stage"] == "iteration 2 grid"]
    sel = grid[grid["selected"].astype(bool)] if "selected" in grid else grid.iloc[:0]
    if run is None:
        run = sel["key"].iloc[0] if len(sel) else runs["key"].iloc[-1]
    if run not in set(runs["key"]):
        raise HTTPException(404, f"unknown run {run}")
    r = runs[runs["key"] == run].iloc[0]
    opts = "".join(f'<option value="{html.escape(k)}"{" selected" if k == run else ""}>{html.escape(k)}</option>'
                   for k in runs["key"])
    form = f'<form method="get">Run <select name="run">{opts}</select> <button>Show</button></form>'

    lines = PNL_LINES + ["total"]
    vals = np.array([float(r.get(c, np.nan)) if pd.notna(r.get(c, np.nan)) else 0.0 for c in lines]) / 1000
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(lines))[::-1]
    ax.barh(y, vals, color=[POS if v >= 0 else NEG for v in vals], height=0.6)
    ax.set_yticks(y, lines)
    ax.axvline(0, color="#bbbbbb", lw=0.8)
    span = max(np.abs(vals).max(), 1e-9)
    for yi, v in zip(y, vals):
        ax.annotate(f"{v:,.0f}k", (v, yi), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points",
                    ha="left" if v >= 0 else "right", va="center", fontsize=9, color=TEXT)
    ax.set_xlim(-1.25 * span, 1.25 * span)
    style(ax, f"P&L decomposition, {run} (thousands USD)", "thousands USD", "")
    chart = png(fig)
    dec = pd.DataFrame({"line": lines, "thousands USD": vals})
    split = ""
    if all(c in r.index and pd.notna(r[c]) for c in RES_SPLIT):
        split = "<h3>Residual split (thousands USD)</h3>" + table(pd.DataFrame(
            {"line": [c[4:] for c in RES_SPLIT], "thousands USD": [r[c] / 1000 for c in RES_SPLIT]}))
    note = ("<p class='note'>Development months 2025-12 to 2026-10. Total = spread + adverse + fees + "
            "hedging + funding + residual (funding is not modelled in the base run). Fills assume first in "
            "queue at our price (no queue model, 100% haircut). Base and iteration 1: half-spread 1 vp, "
            "Standard fees. Highlighted grid row: the frozen configuration (config/phase4_frozen.json); its "
            "Standard-fee twin is the row above it.</p>")
    g = grid.copy()
    for c in ("total", "quoting", "hedging", "residual", "funding", "total_dec_sep"):
        g[c] = g[c] / 1000
    g["total_oct"] = g["total_oct"] / 1000
    gt = g[["strategy", "overlay", "h_vp", "fee", "fills", "total", "quoting", "hedging", "residual", "funding",
            "total_dec_sep", "total_oct", "eligible", "selected"]]
    return page("Phase 4: market-making replay", form + note + chart + table(dec) + split +
                "<h2>Iteration 2 grid (thousands USD)</h2>" + table(gt, gt["selected"].astype(bool)))


def main() -> None:
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
