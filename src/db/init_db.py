"""One-time local setup: create the `deribit` database and write DATABASE_URL to .env.

Run interactively from the repo root:
    .venv\\Scripts\\python.exe src\\db\\init_db.py

The password is read with getpass (not echoed) and never printed.
"""
from getpass import getpass
from pathlib import Path
from urllib.parse import quote_plus

import psycopg
from psycopg import sql

HOST = "localhost"
PORT = 5432
USER = "postgres"
DB_NAME = "deribit"
ENV_PATH = Path(__file__).resolve().parents[2] / ".env"


def create_database(password: str) -> None:
    """Create DB_NAME if missing. CREATE DATABASE cannot run inside a transaction, so autocommit."""
    with psycopg.connect(
        host=HOST, port=PORT, user=USER, password=password, dbname="postgres", autocommit=True
    ) as conn:
        exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (DB_NAME,)).fetchone()
        if exists:
            print(f"Database '{DB_NAME}' already exists.")
        else:
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(DB_NAME)))
            print(f"Created database '{DB_NAME}'.")


def write_env(password: str) -> None:
    """Write DATABASE_URL to .env, replacing any existing DATABASE_URL line and keeping other lines."""
    # SQLAlchemy URL form with the psycopg (v3) driver. Password is URL-encoded.
    url = f"postgresql+psycopg://{USER}:{quote_plus(password)}@{HOST}:{PORT}/{DB_NAME}"
    lines = ENV_PATH.read_text().splitlines() if ENV_PATH.exists() else []
    lines = [ln for ln in lines if not ln.startswith("DATABASE_URL=")]
    lines.append(f"DATABASE_URL={url}")
    ENV_PATH.write_text("\n".join(lines) + "\n")
    print(f"Wrote DATABASE_URL to {ENV_PATH}")


if __name__ == "__main__":
    pw = getpass(f"Password for PostgreSQL user '{USER}': ")
    create_database(pw)
    write_env(pw)
