"""Unit tests for the collector health check. No database, network or notifications."""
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

    monkeypatch.setattr(h, "check", lambda now: (True, "OK"))
    assert h.main() == 0 and sent == []

    monkeypatch.setattr(h, "check", lambda now: (False, "ALERT last ok quotes run: BTC=17.0m ETH=17.0m"))
    assert h.main() == 1 and len(sent) == 1


def test_main_alerts_when_database_unreachable(monkeypatch) -> None:
    sent: list = []
    monkeypatch.setattr(h, "setup_logging", lambda prefix: None)
    monkeypatch.setattr(h, "notify", lambda title, msg: sent.append(msg))

    def down(now):
        raise ConnectionError("connection refused")

    monkeypatch.setattr(h, "check", down)
    assert h.main() == 1 and "ConnectionError" in sent[0]
