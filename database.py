"""SQLite persistence shared by account and document services."""

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

try:
    from ChatBot.config import BASE_DIR
except ImportError:  # pragma: no cover
    from config import BASE_DIR

DATABASE_PATH = Path(os.getenv("APP_DATABASE_PATH", Path(BASE_DIR) / "data" / "app.sqlite3"))


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database() -> None:
    """Create account and document tables before API requests are served."""
    with get_connection() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id),
                filename TEXT NOT NULL,
                file_path TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('processing', 'ready', 'failed')),
                error TEXT,
                created_at TEXT NOT NULL,
                UNIQUE (user_id, sha256)
            );
            CREATE INDEX IF NOT EXISTS documents_by_user_created
                ON documents(user_id, created_at DESC);
            """
        )
        connection.commit()


def delete_user_account(user_id: str) -> bool:
    """Remove a user's chat sessions and account row in one transaction."""
    with get_connection() as connection:
        history_table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'chat_sessions'"
        ).fetchone()
        if history_table:
            connection.execute("DELETE FROM chat_sessions WHERE user_id = ?", (user_id,))
        cursor = connection.execute("DELETE FROM users WHERE id = ?", (user_id,))
        connection.commit()
        return cursor.rowcount > 0
