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

Hourly: every check also logs one 'HOUR' line per UTC hour completed since the last logged hour
(state in logs/health_state.json; at most the last HOURLY_LOOKBACK hours, so the first check after
a long sleep reports the whole night). Same missed-slot definition per hour. If any newly logged
hour misses more than MISSED_ALERT_SHARE of its expected slots for either currency, one
notification is sent. Each hour is therefore logged and alerted at most once.
"""
import datetime as dt
import json
import logging
import os
import smtplib
import subprocess
import sys
from email.message import EmailMessage

import requests
from dotenv import load_dotenv

from src.collect.collector import SLOT_MS, setup_logging, slot_start
from src.collect.deribit_client import now_ms
from src.db.connection import REPO_ROOT, connect

MAX_AGE_MIN = 15
CURRENCIES = ("BTC", "ETH")
DAY_MS = 86_400_000
HOUR_MS = 3_600_000
HOURLY_LOOKBACK = 24
MISSED_ALERT_SHARE = 0.10   # alert above 10% missed in an hour: 2 or more of 12 slots
STATE_PATH = REPO_ROOT / "logs" / "health_state.json"

log = logging.getLogger("collector")


def expected_in(start_ms: int, length_ms: int, first_slot_ms: int, now: int) -> int:
    """Number of 5-minute slots s in [start_ms, start_ms + length_ms) that should have run by now:
    s at or after the first full slot of collection, and s + 5 min <= now."""
    lo = max(start_ms, slot_start(first_slot_ms + SLOT_MS - 1))  # first full slot at or after first_slot_ms
    hi = min(start_ms + length_ms, now - SLOT_MS + 1)              # s + SLOT_MS <= now  <=>  s < now - SLOT_MS + 1
    return 0 if hi <= lo else (hi - lo + SLOT_MS - 1) // SLOT_MS


def expected_slots(day_ms: int, first_slot_ms: int, now: int) -> int:
    """Number of 5-minute slots in UTC day [day_ms, day_ms + 1 day) that should have run by now."""
    return expected_in(day_ms, DAY_MS, first_slot_ms, now)


def hours_to_log(last_logged_ms: int | None, now: int) -> list[int]:
    """Starts of completed UTC hours (h + 1 h <= now) after last_logged_ms, at most the last
    HOURLY_LOOKBACK of them, oldest first."""
    last_done = now - now % HOUR_MS - HOUR_MS
    lo = last_done - (HOURLY_LOOKBACK - 1) * HOUR_MS
    if last_logged_ms is not None:
        lo = max(lo, last_logged_ms + HOUR_MS)
    return list(range(lo, last_done + 1, HOUR_MS))


def hour_lines(hours: list[int], ok: dict[tuple[int, str], int], first_slot_ms: int,
               now: int) -> tuple[list[str], list[str]]:
    """(log lines, alert fragments) for the given hours. ok[(hour, currency)] = slots with an ok
    quotes run. An alert fragment is produced when missed / expected > MISSED_ALERT_SHARE."""
    lines, alerts = [], []
    for h in hours:
        exp = expected_in(h, HOUR_MS, first_slot_ms, now)
        if exp == 0:
            continue
        label = dt.datetime.fromtimestamp(h / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:00Z")
        parts = []
        for c in CURRENCIES:
            missed = exp - ok.get((h, c), 0)
            parts.append(f"{c} {missed}/{exp}")
            if missed / exp > MISSED_ALERT_SHARE:
                alerts.append(f"{label} {c} {missed}/{exp}")
        lines.append(f"HOUR {label} missed quote slots: {' '.join(parts)}")
    return lines, alerts


def load_last_logged(path=None) -> int | None:
    try:
        return int(json.loads((path or STATE_PATH).read_text())["last_hour_logged_ms"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_last_logged(hour_ms: int, path=None) -> None:
    (path or STATE_PATH).write_text(json.dumps({"last_hour_logged_ms": hour_ms}))


def hourly_check(conn, now: int, last_logged_ms: int | None) -> tuple[list[str], list[str], int | None]:
    """(log lines, alert fragments, newest hour logged) for hours completed since last_logged_ms."""
    hours = hours_to_log(last_logged_ms, now)
    first = conn.execute("SELECT min(scheduled_ts_ms) FROM collector_runs WHERE job = 'quotes'").fetchone()[0]
    if not hours or first is None:
        return [], [], last_logged_ms
    ok = dict(((hr, c), n) for hr, c, n in conn.execute(
        "SELECT scheduled_ts_ms - scheduled_ts_ms %% %s, currency, count(DISTINCT scheduled_ts_ms) "
        "FROM collector_runs WHERE job = 'quotes' AND status = 'ok' AND scheduled_ts_ms >= %s "
        "AND scheduled_ts_ms < %s GROUP BY 1, 2", (HOUR_MS, hours[0], hours[-1] + HOUR_MS)).fetchall())
    lines, alerts = hour_lines(hours, ok, first, now)
    return lines, alerts, hours[-1]


def notify(title: str, message: str, platform: str | None = None) -> None:
    """Send an alert on every configured channel. Never raises (a failed channel is logged).

    - Always: an ERROR log line (the log is the record on every platform).
    - Windows: a toast notification (_windows_toast).
    - Optional, any platform, configured in .env (read with python-dotenv):
      HEALTH_WEBHOOK_URL: POST JSON {"title", "message", "text"} (works with ntfy, Slack and most
      chat webhooks; "text" is title and message joined);
      HEALTH_SMTP_HOST, HEALTH_SMTP_PORT (default 587, STARTTLS), HEALTH_SMTP_USER,
      HEALTH_SMTP_PASSWORD, HEALTH_EMAIL_FROM, HEALTH_EMAIL_TO: one plain-text email.
    On Linux with neither configured, the log line is the only alert.
    """
    platform = platform or sys.platform
    log.error("ALERT NOTIFY %s: %s", title, message)
    load_dotenv(REPO_ROOT / ".env")
    channels = []
    if platform == "win32":
        channels.append(("windows toast", lambda: _windows_toast(title, message)))
    if os.getenv("HEALTH_WEBHOOK_URL"):
        channels.append(("webhook", lambda: _webhook(os.environ["HEALTH_WEBHOOK_URL"], title, message)))
    if os.getenv("HEALTH_SMTP_HOST") and os.getenv("HEALTH_EMAIL_TO"):
        channels.append(("email", lambda: _email(title, message)))
    for name, send in channels:
        try:
            send()
        except Exception as exc:  # an alert channel must never crash the health check
            log.error("alert channel %s failed: %s", name, type(exc).__name__)


def _webhook(url: str, title: str, message: str) -> None:
    requests.post(url, json={"title": title, "message": message, "text": f"{title}: {message}"},
                  timeout=10).raise_for_status()


def _email(title: str, message: str) -> None:
    msg = EmailMessage()
    to = os.environ["HEALTH_EMAIL_TO"]
    msg["Subject"], msg["From"], msg["To"] = title, os.getenv("HEALTH_EMAIL_FROM", to), to
    msg.set_content(message)
    with smtplib.SMTP(os.environ["HEALTH_SMTP_HOST"], int(os.getenv("HEALTH_SMTP_PORT", "587")), timeout=15) as smtp:
        smtp.starttls()
        if os.getenv("HEALTH_SMTP_USER"):
            smtp.login(os.environ["HEALTH_SMTP_USER"], os.getenv("HEALTH_SMTP_PASSWORD", ""))
        smtp.send_message(msg)


def _windows_toast(title: str, message: str) -> None:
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


def hourly(now: int) -> list[str]:
    """Log HOUR lines for newly completed hours, advance the state file, return alert fragments.
    A failure is logged and returns no alerts (the age check above already covers a dead database)."""
    try:
        with connect() as conn:
            lines, alerts, newest = hourly_check(conn, now, load_last_logged())
    except Exception as exc:
        log.error("hourly check failed: %s: %s", type(exc).__name__, exc)
        return []
    for ln in lines:
        log.info(ln)
    if newest is not None:
        save_last_logged(newest)
    return alerts


def main() -> int:
    setup_logging("health")
    now = now_ms()
    try:
        healthy, line = check(now)
    except Exception as exc:  # database down is itself an alert
        healthy, line = False, f"ALERT health check failed: {type(exc).__name__}: {exc}"
    log.log(logging.INFO if healthy else logging.ERROR, line)
    if not healthy:
        notify("Deribit collector: no option quotes",
               f"No successful quotes run in the last {MAX_AGE_MIN} min. {line[:180]}")
    alerts = hourly(now)
    if alerts:
        log.error("ALERT %d currency-hour(s) with more than %.0f%% of quote slots missed: %s",
                  len(alerts), 100 * MISSED_ALERT_SHARE, "; ".join(alerts))
        notify("Deribit collector: missed slots",
               f"{len(alerts)} currency-hour(s) above {100 * MISSED_ALERT_SHARE:.0f}% missed. "
               f"Latest: {'; '.join(alerts[-3:])}")
    return 0 if healthy and not alerts else 1


if __name__ == "__main__":
    sys.exit(main())
