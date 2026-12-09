"""One-line collector status, printed at the start of every Claude Code session.

Run from the repo root:
    .venv\\Scripts\\python.exe -m src.collect.status          # plain line
    .venv\\Scripts\\python.exe -m src.collect.status --hook   # JSON for a SessionStart hook

Reports, per currency, the age of the last 'quotes' run with status 'ok' and the 5-minute slots
missed in the last 24 h. Prints a WARNING line if either age exceeds MAX_AGE_MIN or the database
cannot be reached. Same slot definitions as src/collect/health.py, but no alert and no log file.

Read-only: one read-only transaction, two SELECTs; connect timeout 2 s. Connection errors are
reported as exception type plus the first line of the message, with the password and any
URL credentials masked (see redact). Always exits 0, so a hook never blocks the session.
"""
import json
import re
import sys
import time

import psycopg
from psycopg.conninfo import conninfo_to_dict

from src.db.connection import get_conninfo

MAX_ERR_CHARS = 200
_URL_CREDS = re.compile(r"(\w+://[^:/@\s]*):[^@\s]*@")  # scheme://user:password@ -> scheme://user:***@


def redact(msg: str, conninfo: str | None) -> str:
    """First line of msg, at most MAX_ERR_CHARS, with the conninfo password and URL passwords masked."""
    try:
        password = conninfo_to_dict(conninfo).get("password") if conninfo else None
    except Exception:  # unparsable conninfo: fall back to the URL pattern only
        password = None
    if password:
        msg = msg.replace(password, "***")
    msg = _URL_CREDS.sub(r"\1:***@", msg)
    first = msg.strip().splitlines()[0] if msg.strip() else ""
    return first[:MAX_ERR_CHARS]

SLOT_MS = 300_000  # 5-minute grid, as src.collect.collector.SLOT_MS (not imported: keeps startup fast)
WINDOW_MS = 86_400_000
MAX_AGE_MIN = 15
CURRENCIES = ("BTC", "ETH")


def due_slots(lo_ms: int, now: int) -> int:
    """Number of slot starts s on the 5-minute grid with lo_ms <= s and s + SLOT_MS <= now."""
    first = -(-lo_ms // SLOT_MS) * SLOT_MS  # first grid point at or after lo_ms
    last = (now - SLOT_MS) // SLOT_MS * SLOT_MS  # last grid point whose slot has ended
    return 0 if last < first else (last - first) // SLOT_MS + 1


def status_line(now: int, conninfo: str) -> tuple[bool, str]:
    """Return (healthy, line)."""
    with psycopg.connect(conninfo, connect_timeout=2,
                         options="-c default_transaction_read_only=on") as conn:
        first = conn.execute("SELECT min(scheduled_ts_ms) FROM collector_runs WHERE job = 'quotes'").fetchone()[0]
        lo = max(now - WINDOW_MS, first if first is not None else now)
        rows = conn.execute(
            "SELECT currency, max(finished_ts_ms), "
            "count(DISTINCT scheduled_ts_ms) FILTER (WHERE scheduled_ts_ms >= %s AND scheduled_ts_ms + %s <= %s) "
            "FROM collector_runs WHERE job = 'quotes' AND status = 'ok' GROUP BY currency",
            (lo, SLOT_MS, now)).fetchall()
    last_ok = {c: (t, n) for c, t, n in rows}
    due = due_slots(lo, now)
    ages = {c: (now - last_ok[c][0]) / 60_000 if c in last_ok else None for c in CURRENCIES}
    healthy = all(a is not None and a <= MAX_AGE_MIN for a in ages.values())
    parts = []
    for c in CURRENCIES:
        age = "never" if ages[c] is None else f"{ages[c]:.1f} min ago"
        missed = due - (last_ok[c][1] if c in last_ok else 0)
        parts.append(f"{c} last ok quotes {age}, missed {missed}/{due} slots in 24h")
    line = "Collector: " + "; ".join(parts)
    if not healthy:
        line = f"WARNING: collector not running (no ok quotes run in the last {MAX_AGE_MIN} min). " + line
    return healthy, line


def main(argv: list[str] | None = None) -> int:
    hook = "--hook" in (sys.argv[1:] if argv is None else argv)
    conninfo = None
    try:
        conninfo = get_conninfo()
        _, line = status_line(int(time.time() * 1000), conninfo)
    except Exception as exc:  # message may contain DATABASE_URL parts: masked by redact
        line = ("WARNING: collector status unavailable, database unreachable "
                f"({type(exc).__name__}: {redact(str(exc), conninfo)})")
    if hook:
        print(json.dumps({"systemMessage": line,
                          "hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": line}}))
    else:
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
