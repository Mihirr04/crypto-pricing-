r"""Quote coverage report: total and daily coverage of the 5-minute quote snapshots, and every gap.

Run from the repo root:
    .venv\Scripts\python.exe -m src.collect.coverage

Reads the views quote_coverage_daily and quote_gaps (src/db/schema.sql). Coverage is partial by
design: the laptop collector stops while the machine sleeps (docs/data_notes.md).
"""
import sys

from src.db.connection import connect


def main() -> int:
    with connect() as conn:
        total = conn.execute(
            "SELECT currency, sum(due_slots), sum(covered_slots), "
            "round(100.0 * sum(covered_slots) / sum(due_slots), 2), min(day_utc), max(day_utc) "
            "FROM quote_coverage_daily GROUP BY currency ORDER BY currency").fetchall()
        daily = conn.execute("SELECT * FROM quote_coverage_daily ORDER BY day_utc, currency").fetchall()
        gaps = conn.execute(
            "SELECT currency, gap_start_utc, gap_end_utc, n_slots, ongoing FROM quote_gaps "
            "ORDER BY gap_start_ms, currency").fetchall()
    print("Total quote coverage (5-minute slots, UTC):")
    for cur, due, cov, pct, d0, d1 in total:
        print(f"  {cur}: {cov}/{due} slots = {pct}% ({d0} to {d1})")
    print("\nDaily:  day         cur  due  covered  missed  coverage%")
    for day, cur, due, cov, miss, pct in daily:
        print(f"        {day}  {cur}  {due:>3}  {cov:>7}  {miss:>6}  {pct:>8}")
    print(f"\nGaps ({len(gaps)}), end exclusive:")
    for cur, a, b, n, ongoing in gaps:
        print(f"  {cur} {a:%Y-%m-%d %H:%M} to {b:%Y-%m-%d %H:%M} UTC  {n:>4} slots{'  (ongoing)' if ongoing else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
