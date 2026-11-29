"""Data quality audit of the 12-month backfill (options trades, dated futures and perpetual 1s bars).

Run from the repo root:
    .venv\\Scripts\\python.exe -m src.clean.audit [--start 2025-11-28 --end 2026-11-27]

Writes results/audit_metrics.json and results/audit_*.png; docs/data_audit.md is written from them.
All days are UTC. Read-only on the database. The perpetual trade_seq check makes one
history.deribit.com request per day per perpetual (cached in results/audit_perp_seq.json).

trade_seq completeness test (perpetuals). trade_seq is assigned by the exchange, +1 per trade
on an instrument. With s(d) = trade_seq of the first trade at or after 00:00 UTC on day d:
    s(d+1) - s(d) = number of trades the history API served for day d
holds if and only if no trade is missing inside day d or across either midnight.
"""
import argparse
import datetime as dt
import json
import math
import pathlib
import re
from collections import defaultdict
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from src.collect.backfill import DAY_MS, day_start_ms  # noqa: E402
from src.collect.deribit_client import HISTORY_URL, DeribitClient, RequestStats  # noqa: E402
from src.db.connection import connect  # noqa: E402

RESULTS = pathlib.Path("results")
LOGS = pathlib.Path("logs")
COLORS = {"BTC": "#257de0", "ETH": "#f47230"}  # validated categorical slots 1 and 2 (dataviz default)
JOBS = ("backfill_option_trades", "backfill_futures_bars", "backfill_perp_bars")

# Thresholds (pass/fail). Chosen before looking at the results; see docs/data_audit.md.
TH = {
    "option_seq_gap_rate_max": 0.001,     # missing seqs / observed trades, per currency
    "perp_return_outlier_abs": 0.02,      # |log return| between consecutive 1s bars flagged above 2%
    "perp_return_outliers_max": 10,       # per currency per year
    "perp_staleness_p99_max_s": 10,       # 99th pct gap between consecutive perp bars, seconds
    "basis_abs_max": 0.10,                # |F/perp - 1| in the same second flagged above 10%
    "basis_outlier_share_max": 0.0001,    # share of same-second pairs above that
    "iv_null_rate_max": 0.01,             # option trades without iv
}

LOG_RE = re.compile(r"^\S+ \S+ \w+ (\d{4}-\d\d-\d\d) (BTC|ETH) (backfill_\w+)\s+(\w+)\s+rows=(\d+)\s+"
                    r"requests=(\d+) errors=(\d+) (.*)$")
NOTE_TRADES_RE = re.compile(r"(\d+) (?:unique )?trades")
NOTE_GAPS_RE = re.compile(r"seq_gaps=(\d+)")


def utc_day(ms: int) -> dt.date:
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).date()


def parse_logs() -> dict[tuple[str, str, str], dict[str, int]]:
    """Last 'ok' log line per (day, currency, job): trades served and within-day seq gaps."""
    out: dict[tuple[str, str, str], dict[str, int]] = {}
    for f in sorted(LOGS.glob("backfill_*.log")):
        for line in f.read_text(encoding="utf-8").splitlines():
            m = LOG_RE.match(line)
            if not m or m.group(4) != "ok":
                continue
            day, cur, job, note = m.group(1), m.group(2), m.group(3), m.group(8)
            t, g = NOTE_TRADES_RE.search(note), NOTE_GAPS_RE.search(note)
            out[(day, cur, job)] = {"trades": int(t.group(1)) if t else -1,
                                    "seq_gaps": int(g.group(1)) if g else -1}
    return out


def q(conn, sql: str, *params) -> list[tuple]:
    return conn.execute(sql, params).fetchall()


def perp_first_seqs(start: dt.date, end: dt.date) -> dict[str, dict[str, int | None]]:
    """trade_seq of the first trade at or after 00:00 UTC, days start..end+1, per perpetual. Cached."""
    cache_path = RESULTS / "audit_perp_seq.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    client, stats = DeribitClient(base_url=HISTORY_URL, timeout_s=60.0, max_retries=5,
                                  min_interval_s=0.2, retry_seen_400=True), RequestStats()
    n_days = (end - start).days + 2
    for cur in ("BTC", "ETH"):
        name = f"{cur}-PERPETUAL"
        cache.setdefault(name, {})
        for k in range(n_days):
            day = (start + dt.timedelta(days=k)).isoformat()
            if day in cache[name]:
                continue
            ms = day_start_ms(dt.date.fromisoformat(day))
            res, _ = client.get("get_last_trades_by_instrument_and_time", stats, instrument_name=name,
                                start_timestamp=ms, end_timestamp=ms + DAY_MS - 1, count=1, sorting="asc")
            cache[name][day] = res["trades"][0]["trade_seq"] if res["trades"] else None
        cache_path.write_text(json.dumps(cache, indent=0))
    return cache


def step_changes(series: list[tuple[dt.date, float]], window: int = 14) -> list[dict[str, Any]]:
    """Largest ratios of geomean(next `window` days) / geomean(previous `window` days).

    Geometric means peak exactly at a clean step (medians tie for several days around it) and
    damp single-day spikes on the log scale. Days with zero count are skipped.
    """
    vals = [(d, v) for d, v in series if v > 0]
    logs_ = [math.log(v) for _, v in vals]
    out = []
    for i in range(window, len(vals) - window + 1):
        before = math.exp(sum(logs_[i - window:i]) / window)
        after = math.exp(sum(logs_[i:i + window]) / window)
        out.append({"day": vals[i][0].isoformat(), "ratio": after / before,
                    "geomean_before": before, "geomean_after": after})
    out.sort(key=lambda r: -max(r["ratio"], 1 / r["ratio"]))
    picked: list[dict[str, Any]] = []
    for r in out:  # keep the top 3 that are at least `window` days apart
        d = dt.date.fromisoformat(r["day"])
        if all(abs((d - dt.date.fromisoformat(p["day"])).days) >= window for p in picked):
            picked.append(r)
        if len(picked) == 3:
            break
    return picked


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=dt.date.fromisoformat, default=dt.date(2025, 11, 28))
    ap.add_argument("--end", type=dt.date.fromisoformat, default=dt.date(2026, 11, 27))
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    lo, hi = day_start_ms(args.start), day_start_ms(args.end) + DAY_MS - 1
    n_days = (args.end - args.start).days + 1
    M: dict[str, Any] = {"window": [args.start.isoformat(), args.end.isoformat()], "thresholds": TH}
    logs = parse_logs()

    with connect() as conn:
        conn.execute("SET TIME ZONE 'UTC'")

        # 1. Coverage of backfill runs
        M["runs"] = [dict(zip(("job", "currency", "status", "days", "truncated"), r)) for r in q(conn, """
            SELECT job, currency, status, count(*), count(*) FILTER (WHERE trades_truncated)
            FROM collector_runs WHERE job LIKE 'backfill%%' AND scheduled_ts_ms BETWEEN %s AND %s
            GROUP BY 1, 2, 3 ORDER BY 1, 2, 3""", lo, hi)]

        # 2. Daily trade counts
        daily: dict[str, dict[str, dict[dt.date, int]]] = defaultdict(lambda: defaultdict(dict))
        for d, cur, n in q(conn, """
            SELECT (t.exchange_ts_ms / 86400000), i.base_currency, count(*)
            FROM trades t JOIN instruments i USING (instrument_id)
            WHERE i.kind = 'option' AND t.exchange_ts_ms BETWEEN %s AND %s GROUP BY 1, 2""", lo, hi):
            daily["options"][cur][dt.date(1970, 1, 1) + dt.timedelta(days=int(d))] = n
        for d, cur, perp, n, vol in q(conn, """
            SELECT (b.bar_start_ms / 86400000), i.base_currency, i.settlement_period = 'perpetual',
                   sum(b.n_trades), sum(b.volume_usd)
            FROM futures_bars_1s b JOIN instruments i USING (instrument_id)
            WHERE b.bar_start_ms BETWEEN %s AND %s GROUP BY 1, 2, 3""", lo, hi):
            day = dt.date(1970, 1, 1) + dt.timedelta(days=int(d))
            daily["perpetual" if perp else "dated_futures"][cur][day] = int(n)
            if perp:
                daily["perp_volume_usd"][cur][day] = float(vol)
        M["daily_summary"] = {
            kind: {cur: {"days_with_data": len(v), "min": min(v.values()), "median": sorted(v.values())[len(v) // 2],
                         "max": max(v.values()), "total": sum(v.values())} for cur, v in by_cur.items()}
            for kind, by_cur in daily.items()}

        # 3. Option trades: seq gaps, duplicates, lifetime, composition
        opt = {}
        for cur, n, gaps, dup_seq, after_exp, before_create, block, combo, liq, iv_null, buys, buy_amt, amt, bad_px in q(conn, """
            WITH o AS (
                SELECT t.*, i.base_currency AS cur, i.expiration_ts_ms, i.creation_ts_ms,
                       t.trade_seq - lag(t.trade_seq) OVER (PARTITION BY t.instrument_id ORDER BY t.trade_seq) AS dseq
                FROM trades t JOIN instruments i USING (instrument_id)
                WHERE i.kind = 'option' AND t.exchange_ts_ms BETWEEN %s AND %s)
            SELECT cur, count(*), coalesce(sum(dseq - 1) FILTER (WHERE dseq > 1), 0),
                   count(*) FILTER (WHERE dseq = 0),
                   count(*) FILTER (WHERE exchange_ts_ms > expiration_ts_ms),
                   count(*) FILTER (WHERE exchange_ts_ms < creation_ts_ms),
                   count(*) FILTER (WHERE block_trade_id IS NOT NULL),
                   count(*) FILTER (WHERE combo_id IS NOT NULL),
                   count(*) FILTER (WHERE liquidation IS NOT NULL),
                   count(*) FILTER (WHERE iv_pct IS NULL),
                   count(*) FILTER (WHERE direction = 'buy'),
                   coalesce(sum(amount) FILTER (WHERE direction = 'buy'), 0), sum(amount),
                   count(*) FILTER (WHERE price <= 0 OR amount <= 0)
            FROM o GROUP BY cur ORDER BY cur""", lo, hi):
            opt[cur] = {"trades": n, "seq_missing": int(gaps), "seq_gap_rate": gaps / n,
                        "duplicate_seq": dup_seq, "after_expiry": after_exp, "before_creation": before_create,
                        "block_share": block / n, "combo_share": combo / n, "liquidation_share": liq / n,
                        "iv_null_rate": iv_null / n, "buy_share_count": buys / n,
                        "buy_share_amount": float(buy_amt) / float(amt), "nonpositive_price_or_amount": bad_px}
        M["options"] = opt
        # Where do the option seq gaps sit: how many instruments, largest single jumps
        M["options_seq_gap_detail"] = [dict(zip(("currency", "instruments_with_gaps", "max_jump", "jumps_gt_1"), r))
                                       for r in q(conn, """
            WITH o AS (
                SELECT i.base_currency AS cur, t.instrument_id,
                       t.trade_seq - lag(t.trade_seq) OVER (PARTITION BY t.instrument_id ORDER BY t.trade_seq) AS dseq
                FROM trades t JOIN instruments i USING (instrument_id)
                WHERE i.kind = 'option' AND t.exchange_ts_ms BETWEEN %s AND %s)
            SELECT cur, count(DISTINCT instrument_id) FILTER (WHERE dseq > 1), max(dseq), count(*) FILTER (WHERE dseq > 1)
            FROM o GROUP BY cur ORDER BY cur""", lo, hi)]

        # 4. Perpetual bars: price sanity, return outliers, staleness, coverage
        perp = {}
        for cur, bars, nonpos, outl, max_abs, p50, p90, p99, p999, gmax in q(conn, """
            WITH p AS (
                SELECT i.base_currency AS cur, b.bar_start_ms, b.last_price,
                       ln(b.last_price / lag(b.last_price) OVER w) AS r,
                       (b.bar_start_ms - lag(b.bar_start_ms) OVER w) / 1000.0 AS gap_s
                FROM futures_bars_1s b JOIN instruments i USING (instrument_id)
                WHERE i.settlement_period = 'perpetual' AND b.bar_start_ms BETWEEN %s AND %s AND b.last_price > 0
                WINDOW w AS (PARTITION BY b.instrument_id ORDER BY b.bar_start_ms))
            SELECT cur, count(*),
                   (SELECT count(*) FROM futures_bars_1s b2 WHERE b2.last_price <= 0),
                   count(*) FILTER (WHERE abs(r) > %s), max(abs(r)),
                   percentile_cont(0.5) WITHIN GROUP (ORDER BY gap_s),
                   percentile_cont(0.9) WITHIN GROUP (ORDER BY gap_s),
                   percentile_cont(0.99) WITHIN GROUP (ORDER BY gap_s),
                   percentile_cont(0.999) WITHIN GROUP (ORDER BY gap_s), max(gap_s)
            FROM p GROUP BY cur ORDER BY cur""", lo, hi, TH["perp_return_outlier_abs"]):
            perp[cur] = {"bars": bars, "second_coverage": bars / (n_days * 86400), "nonpositive_price_all_bars": nonpos,
                         "return_outliers": outl, "max_abs_log_return": max_abs,
                         "staleness_s": {"p50": p50, "p90": p90, "p99": p99, "p999": p999, "max": gmax}}
        M["perp"] = perp
        M["perp_top_moves"] = [dict(zip(("currency", "bar_start_utc", "log_return", "price", "prev_price", "gap_s"),
                                         (r[0], r[1].isoformat(), r[2], r[3], r[4], r[5]))) for r in q(conn, """
            WITH p AS (
                SELECT i.base_currency AS cur, b.bar_start_ms, b.last_price, lag(b.last_price) OVER w AS prev,
                       (b.bar_start_ms - lag(b.bar_start_ms) OVER w) / 1000.0 AS gap_s
                FROM futures_bars_1s b JOIN instruments i USING (instrument_id)
                WHERE i.settlement_period = 'perpetual' AND b.bar_start_ms BETWEEN %s AND %s
                WINDOW w AS (PARTITION BY b.instrument_id ORDER BY b.bar_start_ms))
            SELECT cur, to_timestamp(bar_start_ms / 1000.0), ln(last_price / prev), last_price, prev, gap_s
            FROM p WHERE prev IS NOT NULL ORDER BY abs(ln(last_price / prev)) DESC LIMIT 6""", lo, hi)]
        M["perp_coverage_by_month"] = [dict(zip(("currency", "month", "second_coverage"), (r[0], r[1], float(r[2]))))
                                       for r in q(conn, """
            SELECT i.base_currency, to_char(to_timestamp(b.bar_start_ms / 1000.0), 'YYYY-MM'),
                   count(*) / (count(DISTINCT b.bar_start_ms / 86400000) * 86400.0)
            FROM futures_bars_1s b JOIN instruments i USING (instrument_id)
            WHERE i.settlement_period = 'perpetual' AND b.bar_start_ms BETWEEN %s AND %s
            GROUP BY 1, 2 ORDER BY 1, 2""", lo, hi)]

        # 5. Dated futures vs perpetual in the same second
        M["basis"] = [dict(zip(("currency", "pairs", "median_basis", "p01", "p99", "outliers", "max_abs"), r))
                      for r in q(conn, """
            SELECT i.base_currency, count(*),
                   percentile_cont(0.5) WITHIN GROUP (ORDER BY f.last_price / p.last_price - 1),
                   percentile_cont(0.01) WITHIN GROUP (ORDER BY f.last_price / p.last_price - 1),
                   percentile_cont(0.99) WITHIN GROUP (ORDER BY f.last_price / p.last_price - 1),
                   count(*) FILTER (WHERE abs(f.last_price / p.last_price - 1) > %s),
                   max(abs(f.last_price / p.last_price - 1))
            FROM futures_bars_1s f
            JOIN instruments i ON i.instrument_id = f.instrument_id AND i.kind = 'future' AND i.settlement_period <> 'perpetual'
            JOIN instruments pi ON pi.instrument_name = i.base_currency || '-PERPETUAL'
            JOIN futures_bars_1s p ON p.instrument_id = pi.instrument_id AND p.bar_start_ms = f.bar_start_ms
            WHERE f.bar_start_ms BETWEEN %s AND %s
            GROUP BY 1 ORDER BY 1""", TH["basis_abs_max"], lo, hi)]
        # Dated-future staleness: gap between consecutive bars of the same instrument
        M["dated_staleness_s"] = [dict(zip(("currency", "p50", "p90", "p99", "max"), r)) for r in q(conn, """
            WITH g AS (
                SELECT i.base_currency AS cur,
                       (b.bar_start_ms - lag(b.bar_start_ms) OVER (PARTITION BY b.instrument_id ORDER BY b.bar_start_ms)) / 1000.0 AS s
                FROM futures_bars_1s b JOIN instruments i USING (instrument_id)
                WHERE i.settlement_period <> 'perpetual' AND b.bar_start_ms BETWEEN %s AND %s)
            SELECT cur, percentile_cont(0.5) WITHIN GROUP (ORDER BY s), percentile_cont(0.9) WITHIN GROUP (ORDER BY s),
                   percentile_cont(0.99) WITHIN GROUP (ORDER BY s), max(s) FROM g GROUP BY cur ORDER BY cur""", lo, hi)]

        # 5b. No-trade windows: perpetual gaps > 10 min, classified halt vs perp-only lull
        M["perp_no_trade_windows"] = no_trade_windows(conn, lo, hi)
        # Options traded after their expiration timestamp
        M["options_after_expiry_detail"] = [dict(zip(("instrument", "trade_utc", "s_after_expiry"), (r[0], r[1].isoformat(), r[2])))
                                            for r in q(conn, """
            SELECT i.instrument_name, to_timestamp(t.exchange_ts_ms / 1000.0), (t.exchange_ts_ms - i.expiration_ts_ms) / 1000.0
            FROM trades t JOIN instruments i USING (instrument_id)
            WHERE i.kind = 'option' AND t.exchange_ts_ms > i.expiration_ts_ms AND t.exchange_ts_ms BETWEEN %s AND %s
            ORDER BY 2""", lo, hi)]
        # Independent source: live-API perpetual trades (collector), trade_seq contiguity
        M["live_perp_seq"] = [dict(zip(("instrument", "trades", "seq_span", "distinct_seq", "from_utc", "to_utc"),
                                       (r[0], r[1], r[2], r[3], r[4].isoformat(), r[5].isoformat()))) for r in q(conn, """
            SELECT i.instrument_name, count(*), max(trade_seq) - min(trade_seq) + 1, count(DISTINCT trade_seq),
                   to_timestamp(min(exchange_ts_ms) / 1000.0), to_timestamp(max(exchange_ts_ms) / 1000.0)
            FROM trades t JOIN instruments i USING (instrument_id) WHERE i.settlement_period = 'perpetual'
            GROUP BY 1 ORDER BY 1""")]

        # 6. Table sizes
        M["tables"] = [dict(zip(("table", "rows", "bytes"), r)) for r in q(conn, """
            SELECT c.relname, c.reltuples::bigint, pg_total_relation_size(c.oid)
            FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = 'public' AND c.relkind = 'r' ORDER BY 3 DESC""")]
        exact = {t: q(conn, f"SELECT count(*) FROM {t}")[0][0] for t in (r["table"] for r in M["tables"])}
        for r in M["tables"]:
            r["rows"] = exact[r["table"]]
        M["database_bytes"] = q(conn, "SELECT pg_database_size(current_database())")[0][0]

    # 7. Within-day seq gaps from the backfill logs (collector_runs has no note column)
    M["log_seq_gaps"] = {}
    for job in ("backfill_futures_bars", "backfill_perp_bars"):
        for cur in ("BTC", "ETH"):
            rows = [v for (d, c, j), v in logs.items() if j == job and c == cur
                    and args.start.isoformat() <= d <= args.end.isoformat()]
            M["log_seq_gaps"][f"{job} {cur}"] = {"days_logged": len(rows),
                                                 "days_with_gaps": sum(r["seq_gaps"] > 0 for r in rows),
                                                 "total_gaps": sum(max(r["seq_gaps"], 0) for r in rows)}

    # 8. Perpetual trade_seq completeness across days and midnights (API)
    seqs = perp_first_seqs(args.start, args.end)
    perp_seq = {}
    for cur in ("BTC", "ETH"):
        s = seqs[f"{cur}-PERPETUAL"]
        rows = []
        for k in range(n_days):
            d, d1 = args.start + dt.timedelta(days=k), args.start + dt.timedelta(days=k + 1)
            served = logs.get((d.isoformat(), cur, "backfill_perp_bars"), {}).get("trades")
            a, b_ = s.get(d.isoformat()), s.get(d1.isoformat())
            rows.append({"day": d.isoformat(), "seq_advance": None if a is None or b_ is None else b_ - a,
                         "served": served})
        complete = [r for r in rows if r["seq_advance"] is not None and r["served"] is not None]
        mism = [r for r in complete if r["seq_advance"] != r["served"]]
        running, run_max = 0, 0
        for r in complete:  # boundary misattribution cancels on adjacent days; real loss accumulates
            running += r["seq_advance"] - r["served"]
            run_max = max(run_max, abs(running))
        perp_seq[cur] = {"days_checked": len(complete), "days_mismatch": len(mism),
                         "cumulative_unexplained": running, "max_abs_running": run_max,
                         "trades_served": sum(r["served"] for r in complete),
                         "missing_trades_total": sum(r["seq_advance"] - r["served"] for r in mism),
                         "worst": sorted(mism, key=lambda r: -abs(r["seq_advance"] - r["served"]))[:5],
                         "daily": rows}
    M["perp_seq_check"] = {cur: {k: v for k, v in d.items() if k != "daily"} for cur, d in perp_seq.items()}

    # 9. Step changes in perpetual activity, and mean trade size
    M["perp_step_changes"] = {}
    M["perp_monthly"] = {}
    for cur in ("BTC", "ETH"):
        cnt = sorted(daily["perpetual"][cur].items())
        M["perp_step_changes"][cur] = step_changes([(d, float(v)) for d, v in cnt])
        months: dict[str, list] = defaultdict(lambda: [0, 0.0, 0])
        for d, n in cnt:
            m = months[d.strftime("%Y-%m")]
            m[0] += n
            m[1] += daily["perp_volume_usd"][cur][d]
            m[2] += 1
        M["perp_monthly"][cur] = {k: {"trades_per_day": v[0] / v[2], "usd_volume_per_day": v[1] / v[2],
                                      "usd_per_trade": v[1] / v[0]} for k, v in sorted(months.items())}

    # 10. Plots
    plot_daily(daily, args)
    plot_perp(perp_seq, daily, args)
    (RESULTS / "audit_metrics.json").write_text(json.dumps(M, indent=1, default=str))
    print(json.dumps({k: v for k, v in M.items() if k not in ("daily_summary",)}, indent=1, default=str))
    return 0


HALT_SHARE = 0.8  # a perp gap is an exchange-wide halt if all markets were silent for >= 80% of it


def no_trade_windows(conn, lo: int, hi: int, min_gap_ms: int = 600_000) -> list[dict[str, Any]]:
    """Perpetual gaps longer than min_gap_ms, each with the longest stretch inside it in which NO
    market traded (any option, any future, both currencies). silent_share = that stretch / gap.
    silent_share >= HALT_SHARE: exchange-wide halt. Lower: only the perpetual was quiet."""
    out = []
    for cur, a, b_ in q(conn, """
        WITH g AS (SELECT i.base_currency AS cur, b.bar_start_ms,
                   b.bar_start_ms - lag(b.bar_start_ms) OVER (PARTITION BY b.instrument_id ORDER BY b.bar_start_ms) AS gap
                   FROM futures_bars_1s b JOIN instruments i USING (instrument_id)
                   WHERE i.settlement_period = 'perpetual' AND b.bar_start_ms BETWEEN %s AND %s)
        SELECT cur, bar_start_ms - gap, bar_start_ms FROM g WHERE gap > %s ORDER BY 2""", lo, hi, min_gap_ms):
        a_end = a + 1000  # the last bar before the gap covers [a, a + 1000)
        ts = sorted({r[0] for r in q(conn, """
            SELECT exchange_ts_ms FROM trades WHERE exchange_ts_ms > %s AND exchange_ts_ms < %s
            UNION SELECT bar_start_ms FROM futures_bars_1s WHERE bar_start_ms >= %s AND bar_start_ms < %s""",
            a_end, b_, a_end, b_)})
        edges = [a_end, *ts, b_]
        silent = max(y - x for x, y in zip(edges, edges[1:]))
        start = dt.datetime.fromtimestamp(a_end / 1000, dt.timezone.utc)
        out.append({"currency": cur, "start_utc": start.isoformat(), "weekday": start.strftime("%a"),
                    "minutes": (b_ - a_end) / 60000, "other_market_events_inside": len(ts),
                    "silent_share": silent / (b_ - a_end), "halt": silent / (b_ - a_end) >= HALT_SHARE})
    return out


def style(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color="#191919")
    ax.set_ylabel(ylabel, color="#666666")
    ax.set_yscale("log")
    ax.grid(True, which="major", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors="#666666")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))


def label_end(ax, xs, ys, cur: str) -> None:
    ax.annotate(cur, (xs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=9, color="#191919")


def plot_daily(daily, args) -> None:
    panels = [("options", "Option trades per day (trades table)"),
              ("dated_futures", "Dated futures on-book trades per day (sum of 1s bars)"),
              ("perpetual", "Perpetual on-book trades per day (sum of 1s bars)")]
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    for ax, (kind, title) in zip(axes, panels):
        for cur in ("BTC", "ETH"):
            pts = sorted(daily[kind][cur].items())
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            ax.plot(xs, ys, color=COLORS[cur], linewidth=1.5, label=cur)
            label_end(ax, xs, ys, cur)
        style(ax, title, "trades/day (log)")
        ax.legend(frameon=False, loc="upper left")
    axes[-1].set_xlabel(f"UTC day, {args.start} to {args.end}", color="#666666")
    fig.tight_layout()
    fig.savefig(RESULTS / "audit_daily_trades.png", dpi=130, facecolor="white")
    plt.close(fig)


def plot_perp(perp_seq, daily, args) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax = axes[0]
    for cur in ("BTC", "ETH"):
        rows = [r for r in perp_seq[cur]["daily"] if r["seq_advance"] is not None]
        xs = [dt.date.fromisoformat(r["day"]) for r in rows]
        ys = [r["seq_advance"] for r in rows]
        ax.plot(xs, ys, color=COLORS[cur], linewidth=1.5, label=f"{cur} trade_seq advance")
        label_end(ax, xs, ys, cur)
    style(ax, "Perpetual trade_seq advance per day (exchange-assigned, independent of what history served)",
          "seq/day (log)")
    ax.legend(frameon=False, loc="upper left")
    ax = axes[1]
    for cur in ("BTC", "ETH"):
        pts = sorted(daily["perpetual"][cur].items())
        xs = [p[0] for p in pts]
        ys = [daily["perp_volume_usd"][cur][d] / n for d, n in pts]
        ax.plot(xs, ys, color=COLORS[cur], linewidth=1.5, label=cur)
        label_end(ax, xs, ys, cur)
    style(ax, "Perpetual mean on-book trade size", "USD per trade (log)")
    ax.legend(frameon=False, loc="lower left")
    axes[-1].set_xlabel(f"UTC day, {args.start} to {args.end}", color="#666666")
    fig.tight_layout()
    fig.savefig(RESULTS / "audit_perp_seq.png", dpi=130, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
