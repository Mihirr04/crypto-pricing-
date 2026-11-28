"""Database connection helpers. Reads DATABASE_URL from .env; never prints it."""
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]


def get_conninfo() -> str:
    """Return a libpq connection string for psycopg.

    .env stores the SQLAlchemy form 'postgresql+psycopg://...'. psycopg itself needs plain
    'postgresql://...', so the driver suffix is stripped.
    """
    load_dotenv(REPO_ROOT / ".env")
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL not set in .env")
    return url.replace("postgresql+psycopg://", "postgresql://", 1)


def connect() -> psycopg.Connection:
    """Open a new psycopg connection (autocommit off; caller commits)."""
    return psycopg.connect(get_conninfo())
