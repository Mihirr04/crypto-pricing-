"""Create all tables from schema.sql. Idempotent (CREATE ... IF NOT EXISTS).

Run from the repo root:
    .venv\\Scripts\\python.exe -m src.db.apply_schema
"""
from pathlib import Path

from src.db.connection import connect

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def main() -> None:
    sql = SCHEMA_PATH.read_text()
    # psycopg 3 runs a multi-statement script in one execute() when no parameters are passed.
    with connect() as conn:
        conn.execute(sql)
        tables = conn.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public' ORDER BY table_name"
        ).fetchall()
    print("Tables:", ", ".join(t[0] for t in tables))


if __name__ == "__main__":
    main()
