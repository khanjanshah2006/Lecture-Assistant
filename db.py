"""SQLite setup: two tables, courses and documents. Plain sqlite3, raw SQL."""

import os
import sqlite3
from datetime import datetime, timezone

DATA_DIR = "data"
# Forward slashes always, even on Windows: stored_path (built from this) is
# saved into Chroma metadata and read back later by a different process -
# possibly a Linux container - so it must stay a valid path on either OS.
UPLOADS_DIR = f"{DATA_DIR}/uploads"
DB_PATH = os.path.join(DATA_DIR, "lecture.db")
os.makedirs(UPLOADS_DIR, exist_ok=True)


def get_connection():
    """Open a fresh connection. SQLite connections are cheap to open and are
    not safe to share across threads, so each request/background task gets
    its own rather than one shared connection."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # lets us read columns by name: row["id"]
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def init_db():
    conn = get_connection()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS courses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                course_id INTEGER NOT NULL REFERENCES courses(id),
                doc_type TEXT NOT NULL,             -- 'audio' or 'pdf'
                filename TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'processing',  -- processing|ready|failed
                error_message TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()
