"""Check that DATABASE_URL in .env connects to PostgreSQL. Prints server version, never the URL.

Run from the repo root:
    .venv\\Scripts\\python.exe src\\db\\check_connection.py
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv(Path(__file__).resolve().parents[2] / ".env")


def main() -> int:
    url = os.getenv("DATABASE_URL")
    if not url:
        print("DATABASE_URL not set in .env")
        return 1
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            version = conn.execute(text("SHOW server_version")).scalar()
            db = conn.execute(text("SELECT current_database()")).scalar()
        print(f"OK: connected to '{db}' on PostgreSQL {version}")
        return 0
    except Exception as exc:  # report the error type only, so no credentials leak into logs
        print(f"FAILED: {type(exc).__name__}")
        return 1
    finally:
        engine.dispose()


if __name__ == "__main__":
    sys.exit(main())
