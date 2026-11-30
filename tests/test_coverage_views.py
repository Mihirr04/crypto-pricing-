"""Invariants of the quote coverage views against the live database. Skipped if it is unreachable.

The views and src/collect/health.py compute missed slots independently; these tests check that
they agree and that the gap grouping is consistent with the per-slot data.
"""
import pytest

from src.collect import health as h

try:
    from src.db.connection import connect
    _conn = connect()
except Exception:  # no database (e.g. CI): skip
    _conn = None

pytestmark = pytest.mark.skipif(_conn is None, reason="database not reachable")


@pytest.fixture(scope="module")
def conn():
    with _conn:
        _conn.execute("BEGIN ISOLATION LEVEL REPEATABLE READ")  # one snapshot, one now() for all queries
        yield _conn
        _conn.rollback()


def test_gap_slots_equal_daily_missed(conn) -> None:
    by_daily = dict(conn.execute("SELECT currency, sum(missed_slots) FROM quote_coverage_daily GROUP BY 1").fetchall())
    by_gaps = dict(conn.execute("SELECT currency, sum(n_slots) FROM quote_gaps GROUP BY 1").fetchall())
    assert {k: int(v) for k, v in by_daily.items()} == {k: int(by_gaps.get(k, 0)) for k in by_daily}


def test_gaps_are_maximal_and_contain_no_covered_slot(conn) -> None:
    gaps = conn.execute("SELECT currency, gap_start_ms, gap_end_ms, n_slots FROM quote_gaps "
                        "ORDER BY currency, gap_start_ms").fetchall()
    for cur, a, b, n in gaps:
        assert (b - a) // 300_000 == n  # contiguous: every slot inside is missed
        covered_inside = conn.execute(
            "SELECT count(*) FROM quote_slots WHERE currency = %s AND covered AND slot_ms >= %s AND slot_ms < %s",
            (cur, a, b)).fetchone()[0]
        assert covered_inside == 0
    for (c1, _, end1, _), (c2, start2, _, _) in zip(gaps, gaps[1:]):
        if c1 == c2:
            assert start2 > end1  # separated by at least one covered slot, else they would be one gap


def test_daily_due_slots_match_health_check(conn) -> None:
    now = int(conn.execute("SELECT (extract(epoch FROM now()) * 1000)::bigint").fetchone()[0])
    first = conn.execute("SELECT min(scheduled_ts_ms) FROM collector_runs WHERE job = 'quotes'").fetchone()[0]
    rows = conn.execute("SELECT DISTINCT day_utc, due_slots FROM quote_coverage_daily").fetchall()
    for day, due in rows:
        day_ms = int(conn.execute("SELECT (extract(epoch FROM %s::timestamp AT TIME ZONE 'UTC') * 1000)::bigint",
                                  (day,)).fetchone()[0])
        assert due == h.expected_slots(day_ms, first, now)
