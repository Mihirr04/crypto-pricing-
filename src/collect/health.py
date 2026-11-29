"""Collector health check: is the live option-quote collection running?

Scheduled every 15 minutes (task \\CryptoPricing\\CollectorHealth). Run manually from the repo root:
    .venv\\Scripts\\python.exe -m src.collect.health

- Alert (Windows notification) if, for either currency, no 'quotes' run finished with status 'ok'
  in the last MAX_AGE_MIN minutes, or if the database cannot be reached.
- Every check appends one line to logs/health_YYYYMMDD.log (UTC) with the age of the last good
  run and the missed 5-minute slots per UTC day for yesterday and today.

Missed slots for UTC day D: expected = 5-minute slot starts s with
max(D 00:00, first quotes slot ever) <= s and s + 5 min <= now (the slot in progress is not yet
due); missed = expected - slots with an 'ok' quotes run. Exit code 0 = healthy, 1 = alert.
"""
import datetime as dt
import logging
import subprocess
import sys

from src.collect.collector import SLOT_MS, setup_logging, slot_start
from src.collect.deribit_client import now_ms
from src.db.connection import connect

MAX_AGE_MIN = 15
CURRENCIES = ("BTC", "ETH")
DAY_MS = 86_400_000

log = logging.getLogger("collector")


def expected_slots(day_ms: int, first_slot_ms: int, now: int) -> int:
    """Number of 5-minute slots in UTC day [day_ms, day_ms + 1 day) that should have run by now."""
    lo = max(day_ms, slot_start(first_slot_ms + SLOT_MS - 1))  # first full slot at or after first_slot_ms
    hi = min(day_ms + DAY_MS, now - SLOT_MS + 1)                # s + SLOT_MS <= now  <=>  s < now - SLOT_MS + 1
    return 0 if hi <= lo else (hi - lo + SLOT_MS - 1) // SLOT_MS


def notify(title: str, message: str) -> None:
    """Windows toast notification via the WinRT API in Windows PowerShell (no extra packages)."""
    esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("'", "''")
    script = (
        "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null;"
        "[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null;"
        "$x = New-Object Windows.Data.Xml.Dom.XmlDocument;"
        f"$x.LoadXml('<toast scenario=\"reminder\"><visual><binding template=\"ToastGeneric\"><text>{esc(title)}</text>"
        f"<text>{esc(message)}</text></binding></visual><actions><action content=\"Dismiss\" arguments=\"dismiss\" "
        "activationType=\"system\"/></actions></toast>');"
        "$app = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe';"
        "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($app).Show("
        "[Windows.UI.Notifications.ToastNotification]::new($x))"
    )
    subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                   check=False, timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def check(now: int) -> tuple[bool, str]:
    """Return (healthy, one-line summary)."""
    with connect() as conn:
        last_ok = dict(conn.execute(
            "SELECT currency, max(finished_ts_ms) FROM collector_runs "
            "WHERE job = 'quotes' AND status = 'ok' GROUP BY currency").fetchall())
        first = conn.execute("SELECT min(scheduled_ts_ms) FROM collector_runs WHERE job = 'quotes'").fetchone()[0]
        today = now - now % DAY_MS
        ok_slots = dict(((d, c), n) for d, c, n in conn.execute(
            "SELECT scheduled_ts_ms - scheduled_ts_ms %% %s, currency, count(DISTINCT scheduled_ts_ms) "
            "FROM collector_runs WHERE job = 'quotes' AND status = 'ok' AND scheduled_ts_ms >= %s "
            "AND scheduled_ts_ms + %s <= %s GROUP BY 1, 2", (DAY_MS, today - DAY_MS, SLOT_MS, now)).fetchall())
    ages = {c: (now - last_ok[c]) / 60000 if last_ok.get(c) else None for c in CURRENCIES}
    healthy = all(a is not None and a <= MAX_AGE_MIN for a in ages.values())
    parts = []
    for day in (today - DAY_MS, today):
        exp = expected_slots(day, first, now) if first is not None else 0
        missed = "/".join(str(exp - ok_slots.get((day, c), 0)) for c in CURRENCIES)
        parts.append(f"{dt.datetime.fromtimestamp(day / 1000, dt.timezone.utc).date()} {missed} of {exp}")
    age_txt = " ".join(f"{c}={'none' if a is None else f'{a:.1f}m'}" for c, a in ages.items())
    line = (f"{'OK' if healthy else 'ALERT'} last ok quotes run: {age_txt} | "
            f"missed slots (BTC/ETH of expected): {', '.join(parts)}")
    return healthy, line


def main() -> int:
    setup_logging("health")
    try:
        healthy, line = check(now_ms())
    except Exception as exc:  # database down is itself an alert
        healthy, line = False, f"ALERT health check failed: {type(exc).__name__}: {exc}"
    log.log(logging.INFO if healthy else logging.ERROR, line)
    if not healthy:
        notify("Deribit collector: no option quotes",
               f"No successful quotes run in the last {MAX_AGE_MIN} min. {line[:180]}")
    return 0 if healthy else 1


if __name__ == "__main__":
    sys.exit(main())
