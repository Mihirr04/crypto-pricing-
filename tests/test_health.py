"""Unit tests for the collector health check. No database, network or notifications."""
import pytest

from src.collect import health as h

DAY = h.DAY_MS
MIN = 60_000
D0 = 1_795_910_400_000  # 2026-11-29 00:00 UTC


def test_expected_slots_full_day_and_partial_day() -> None:
    assert h.expected_slots(D0, D0 - DAY, D0 + 2 * DAY) == 288        # complete day
    assert h.expected_slots(D0, D0 - DAY, D0 + 10 * MIN) == 2          # 00:00 and 00:05 are due
    assert h.expected_slots(D0, D0 - DAY, D0 + 9 * MIN) == 1           # 00:05 slot still in progress
    assert h.expected_slots(D0, D0 - DAY, D0 + 5 * MIN) == 1           # boundary: s + 5 min <= now


def test_expected_slots_starts_at_first_collected_slot() -> None:
    first = D0 + 5 * 3600_000 + 55 * MIN                               # collector started 05:55
    assert h.expected_slots(D0, first, D0 + 2 * DAY) == 217            # 05:55 to 24:00, as on 2026-11-28
    assert h.expected_slots(D0 - DAY, first, D0 + 2 * DAY) == 0        # day before collection began
    assert h.expected_slots(D0, D0 + 3 * MIN, D0 + 2 * DAY) == 287     # unaligned start: next full slot


def test_main_alerts_and_notifies_only_when_unhealthy(monkeypatch) -> None:
    sent: list = []
    monkeypatch.setattr(h, "setup_logging", lambda prefix: None)
    monkeypatch.setattr(h, "notify", lambda title, msg: sent.append(title))
    monkeypatch.setattr(h, "hourly", lambda now: [])

    monkeypatch.setattr(h, "check", lambda now: (True, "OK"))
    assert h.main() == 0 and sent == []

    monkeypatch.setattr(h, "check", lambda now: (False, "ALERT last ok quotes run: BTC=17.0m ETH=17.0m"))
    assert h.main() == 1 and len(sent) == 1


def test_main_alerts_when_database_unreachable(monkeypatch) -> None:
    sent: list = []
    monkeypatch.setattr(h, "setup_logging", lambda prefix: None)
    monkeypatch.setattr(h, "notify", lambda title, msg: sent.append(msg))
    monkeypatch.setattr(h, "hourly", lambda now: [])

    def down(now):
        raise ConnectionError("connection refused")

    monkeypatch.setattr(h, "check", down)
    assert h.main() == 1 and "ConnectionError" in sent[0]


H = h.HOUR_MS


def test_expected_in_one_hour() -> None:
    assert h.expected_in(D0, H, D0 - DAY, D0 + 2 * H) == 12
    assert h.expected_in(D0, H, D0 + 30 * MIN, D0 + 2 * H) == 6        # collection began 00:30
    assert h.expected_in(D0, H, D0 - DAY, D0 + 30 * MIN) == 6          # 00:00 .. 00:25 due


def test_hours_to_log_resumes_after_state_and_caps_lookback() -> None:
    now = D0 + 5 * H + 7 * MIN                                          # 05:07: last completed hour 04:00
    assert h.hours_to_log(D0 + 2 * H, now) == [D0 + 3 * H, D0 + 4 * H]
    assert h.hours_to_log(D0 + 4 * H, now) == []                        # already logged: no repeat
    assert len(h.hours_to_log(None, now)) == h.HOURLY_LOOKBACK          # no state: last 24 hours
    assert h.hours_to_log(None, now)[-1] == D0 + 4 * H
    assert len(h.hours_to_log(D0 - 10 * DAY, now)) == h.HOURLY_LOOKBACK  # long sleep: capped


def test_hour_lines_alert_above_ten_percent_only() -> None:
    now = D0 + 3 * H
    ok = {(D0, "BTC"): 12, (D0, "ETH"): 11,                             # 1/12 = 8.3%: no alert
          (D0 + H, "BTC"): 10, (D0 + H, "ETH"): 12}                     # 2/12 = 16.7%: alert
    lines, alerts = h.hour_lines([D0, D0 + H, D0 + 2 * H], ok, D0 - DAY, now)
    assert len(lines) == 3
    assert "BTC 0/12 ETH 1/12" in lines[0]
    assert alerts[0] == "2026-11-29 01:00Z BTC 2/12"
    assert alerts[1:] == ["2026-11-29 02:00Z BTC 12/12", "2026-11-29 02:00Z ETH 12/12"]  # machine asleep


def test_hour_lines_skip_hours_before_collection() -> None:
    lines, alerts = h.hour_lines([D0], {}, D0 + 2 * H, D0 + 3 * H)
    assert lines == [] and alerts == []


def test_state_roundtrip_and_corrupt_state(tmp_path) -> None:
    p = tmp_path / "state.json"
    assert h.load_last_logged(p) is None
    h.save_last_logged(D0, p)
    assert h.load_last_logged(p) == D0
    p.write_text("not json")
    assert h.load_last_logged(p) is None


def test_main_alerts_on_missed_hours(monkeypatch) -> None:
    sent: list = []
    monkeypatch.setattr(h, "setup_logging", lambda prefix: None)
    monkeypatch.setattr(h, "notify", lambda title, msg: sent.append(title))
    monkeypatch.setattr(h, "check", lambda now: (True, "OK"))
    monkeypatch.setattr(h, "hourly", lambda now: ["2026-11-29 01:00Z BTC 2/12"])
    assert h.main() == 1 and sent == ["Deribit collector: missed slots"]


# ---- cross-platform alert ----

CHANNEL_VARS = ("HEALTH_WEBHOOK_URL", "HEALTH_SMTP_HOST", "HEALTH_EMAIL_TO")


@pytest.fixture
def no_channels(monkeypatch):
    monkeypatch.setattr(h, "load_dotenv", lambda *a, **k: None)
    for v in CHANNEL_VARS:
        monkeypatch.delenv(v, raising=False)
    calls = {"toast": 0, "post": [], "smtp": 0}
    monkeypatch.setattr(h, "_windows_toast", lambda t, m: calls.__setitem__("toast", calls["toast"] + 1))
    monkeypatch.setattr(h.subprocess, "run", lambda *a, **k: pytest.fail("no subprocess on Linux"))
    return calls


def test_notify_linux_logs_only_and_never_runs_powershell(no_channels, caplog):
    h.notify("T", "M", platform="linux")
    assert no_channels["toast"] == 0
    assert any("ALERT NOTIFY T: M" in r.getMessage() for r in caplog.records)


def test_notify_windows_uses_toast(no_channels):
    h.notify("T", "M", platform="win32")
    assert no_channels["toast"] == 1


def test_notify_webhook_payload(no_channels, monkeypatch):
    sent = []

    class Resp:
        def raise_for_status(self):
            return None

    monkeypatch.setenv("HEALTH_WEBHOOK_URL", "https://example.invalid/hook")
    monkeypatch.setattr(h.requests, "post", lambda url, json, timeout: sent.append((url, json)) or Resp())
    h.notify("T", "M", platform="linux")
    assert sent == [("https://example.invalid/hook", {"title": "T", "message": "M", "text": "T: M"})]


def test_notify_failing_channel_is_logged_not_raised(no_channels, monkeypatch, caplog):
    monkeypatch.setenv("HEALTH_WEBHOOK_URL", "https://example.invalid/hook")

    def boom(*a, **k):
        raise ConnectionError("down")

    monkeypatch.setattr(h.requests, "post", boom)
    h.notify("T", "M", platform="linux")                      # must not raise
    assert any("alert channel webhook failed: ConnectionError" in r.getMessage() for r in caplog.records)


def test_notify_email(no_channels, monkeypatch):
    sent = []

    class FakeSMTP:
        def __init__(self, host, port, timeout):
            sent.append((host, port))

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def starttls(self):
            pass

        def login(self, u, p):
            sent.append(("login", u))

        def send_message(self, msg):
            sent.append((msg["Subject"], msg["To"]))

    monkeypatch.setenv("HEALTH_SMTP_HOST", "smtp.example.invalid")
    monkeypatch.setenv("HEALTH_EMAIL_TO", "ops@example.invalid")
    monkeypatch.setattr(h.smtplib, "SMTP", FakeSMTP)
    h.notify("T", "M", platform="linux")
    assert sent == [("smtp.example.invalid", 587), ("T", "ops@example.invalid")]
