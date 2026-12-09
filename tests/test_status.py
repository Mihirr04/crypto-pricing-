"""src/collect/status.py: slot counting and the WARNING line. No database access."""
from src.collect import status as st

S = st.SLOT_MS


def test_due_slots_counts_only_ended_slots_from_first_grid_point() -> None:
    assert st.due_slots(0, 3 * S) == 3                 # slots 0, S, 2S ended; 3S has not started
    assert st.due_slots(1, 3 * S) == 2                 # lo just after 0: first grid point is S
    assert st.due_slots(0, 3 * S - 1) == 2             # slot 2S still in progress
    assert st.due_slots(5 * S, 3 * S) == 0


class FakeConn:
    def __init__(self, first, rows):
        self.results = [[(first,)], rows]
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def execute(self, sql, params=None):
        rows = self.results.pop(0)
        class R:
            def fetchone(self_inner): return rows[0]
            def fetchall(self_inner): return rows
        return R()


def _line(monkeypatch, now, first, rows):
    monkeypatch.setattr(st.psycopg, "connect", lambda *a, **k: FakeConn(first, rows))
    return st.status_line(now, "")


def test_status_line_healthy(monkeypatch) -> None:
    now = 1_000 * 86_400_000
    ok, line = _line(monkeypatch, now, 0, [("BTC", now - 120_000, 280), ("ETH", now - 60_000, 288)])
    assert ok and not line.startswith("WARNING")
    assert "BTC last ok quotes 2.0 min ago, missed 8/288" in line and "ETH" in line


def test_status_line_warns_when_stale_or_missing(monkeypatch) -> None:
    now = 1_000 * 86_400_000
    ok, line = _line(monkeypatch, now, 0, [("BTC", now - 16 * 60_000, 100)])   # ETH has no ok run
    assert not ok and line.startswith("WARNING")
    assert "ETH last ok quotes never, missed 288/288" in line


def test_main_hides_connection_error_message(monkeypatch, capsys) -> None:
    def boom(): raise RuntimeError("postgresql://user:secret@host")
    monkeypatch.setattr(st, "get_conninfo", boom)
    assert st.main(["--hook"]) == 0
    out = capsys.readouterr().out
    assert "WARNING" in out and "secret" not in out and "RuntimeError" in out


def test_main_shows_redacted_reason(monkeypatch, capsys) -> None:
    ci = "postgresql://postgres:s3cr3t@localhost:5432/deribi"
    def fail(*a, **k):
        raise st.psycopg.OperationalError(
            'connection to server at "::1" failed: FATAL:  database "deribi" does not exist '
            "(password s3cr3t)\nMultiple connection attempts failed.")
    monkeypatch.setattr(st, "get_conninfo", lambda: ci)
    monkeypatch.setattr(st.psycopg, "connect", fail)
    st.main([])
    out = capsys.readouterr().out
    assert 'OperationalError: connection to server at "::1" failed' in out
    assert 'database "deribi" does not exist' in out
    assert "s3cr3t" not in out and "Multiple" not in out


def test_redact_masks_password_and_url_credentials() -> None:
    ci = "postgresql://u:pw123@h/db"
    assert st.redact("bad pw123 here", ci) == "bad *** here"
    assert st.redact("see postgresql://a:zzz@h/db", None) == "see postgresql://a:***@h/db"
    assert st.redact("line1\nline2", ci) == "line1"
    assert len(st.redact("x" * 500, ci)) == st.MAX_ERR_CHARS
    assert st.redact("", ci) == ""
