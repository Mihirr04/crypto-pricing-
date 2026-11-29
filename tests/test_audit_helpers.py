"""Unit tests for the audit's pure helpers. No database or network access."""
import datetime as dt

from src.clean import audit as a


def test_log_regex_parses_each_job_format() -> None:
    lines = {
        "2026-11-28 18:16:23Z INFO 2026-11-27 BTC backfill_perp_bars     ok      rows=50572   requests=773 "
        "errors=0 BTC-PERPETUAL, 770011 trades, seq_gaps=0": (770011, 0),
        "2026-11-28 08:51:21Z INFO 2026-02-05 BTC backfill_futures_bars  partial rows=70269   requests=273 "
        "errors=0 7 dated futures, 270665 trades, seq_gaps=4": None,  # not ok: ignored
        "2026-11-28 08:52:23Z INFO 2026-02-04 BTC backfill_option_trades ok      rows=23736   requests=24 "
        "errors=0 23736 unique trades, 23736 new, 0 skipped": (23736, -1),
    }
    for line, want in lines.items():
        m = a.LOG_RE.match(line)
        assert m is not None
        if want is None:
            assert m.group(4) != "ok"
            continue
        note = m.group(8)
        assert int(a.NOTE_TRADES_RE.search(note).group(1)) == want[0]
        g = a.NOTE_GAPS_RE.search(note)
        assert (int(g.group(1)) if g else -1) == want[1]


def test_step_changes_finds_the_jump_day() -> None:
    start = dt.date(2026, 1, 1)
    series = [(start + dt.timedelta(days=k), 100.0 if k < 40 else 2000.0) for k in range(80)]
    top = a.step_changes(series, window=14)[0]
    assert top["day"] == "2026-02-10" and abs(top["ratio"] - 20.0) < 1e-9
