"""SQLite persistence shared by account and document services."""

import os
import json
import sqlite3
import hashlib
import secrets
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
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
                created_at TEXT NOT NULL,
                email_verified INTEGER NOT NULL DEFAULT 0 CHECK (email_verified IN (0, 1))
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
            CREATE TABLE IF NOT EXISTS chat_sessions (
                user_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                messages TEXT NOT NULL,
                PRIMARY KEY (user_id, session_id)
            );
            """
        )
        user_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(users)").fetchall()
        }
        if "email_verified" not in user_columns:
            connection.execute(
                "ALTER TABLE users ADD COLUMN email_verified "
                "INTEGER NOT NULL DEFAULT 0 CHECK (email_verified IN (0, 1))"
            )
            # Existing accounts predate verification, so preserve their access.
            connection.execute("UPDATE users SET email_verified = 1")

        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS email_verification_tokens (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                token_hash TEXT NOT NULL UNIQUE,
                expires_at TEXT NOT NULL,
                used_at TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS email_verification_tokens_by_hash
                ON email_verification_tokens(token_hash);
            """
        )
        connection.commit()


def create_verification_token(user_id: str, ttl_hours: int = 24) -> str:
    """Store only a token hash and return the raw token for delivery."""
    raw_token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    now = datetime.now(timezone.utc)
    created_at = now.isoformat(timespec="seconds")
    expires_at = (now + timedelta(hours=ttl_hours)).isoformat(timespec="seconds")

    with get_connection() as connection:
        connection.execute(
            "UPDATE email_verification_tokens SET used_at = ? "
            "WHERE user_id = ? AND used_at IS NULL",
            (created_at, user_id),
        )
        connection.execute(
            "INSERT INTO email_verification_tokens "
            "(id, user_id, token_hash, expires_at, used_at, created_at) "
            "VALUES (?, ?, ?, ?, NULL, ?)",
            (secrets.token_urlsafe(32), user_id, token_hash, expires_at, created_at),
        )
        connection.commit()
    return raw_token


def consume_verification_token(raw_token: str) -> str | None:
    """Consume a valid token once and mark its user as verified."""
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT user_id FROM email_verification_tokens "
            "WHERE token_hash = ? AND used_at IS NULL AND expires_at > ?",
            (token_hash, now),
        ).fetchone()
        if row is None:
            connection.rollback()
            return None

        cursor = connection.execute(
            "UPDATE email_verification_tokens SET used_at = ? "
            "WHERE token_hash = ? AND used_at IS NULL AND expires_at > ?",
            (now, token_hash, now),
        )
        if cursor.rowcount != 1:
            connection.rollback()
            return None

        connection.execute(
            "UPDATE users SET email_verified = 1 WHERE id = ?",
            (row["user_id"],),
        )
        connection.commit()
    return row["user_id"]


def is_email_verified(user_id: str) -> bool:
    """Return whether a user account has verified its email."""
    with get_connection() as connection:
        row = connection.execute(
            "SELECT email_verified FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    return bool(row and row["email_verified"])


def get_user_by_email(email: str) -> dict | None:
    """Return a user's identity by normalized email address."""
    with get_connection() as connection:
        row = connection.execute(
            "SELECT id, email FROM users WHERE email = ? COLLATE NOCASE",
            (email.strip(),),
        ).fetchone()
    return {"id": row["id"], "email": row["email"]} if row else None


def set_email_verified(user_id: str, verified: bool = True) -> bool:
    """Set a user's email verification state."""
    with get_connection() as connection:
        cursor = connection.execute(
            "UPDATE users SET email_verified = ? WHERE id = ?",
            (int(bool(verified)), user_id),
        )
        connection.commit()
    return cursor.rowcount > 0


def get_user_sessions(user_id: str) -> dict[str, list[str]]:
    """Return all chat sessions for a user."""
    with get_connection() as connection:
        rows = connection.execute(
            "SELECT session_id, messages FROM chat_sessions WHERE user_id = ?",
            (user_id,),
        ).fetchall()
    return {row["session_id"]: json.loads(row["messages"]) for row in rows}


def get_session(user_id: str, session_id: str) -> list[str] | None:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT messages FROM chat_sessions WHERE user_id = ? AND session_id = ?",
            (user_id, session_id),
        ).fetchone()
    return json.loads(row["messages"]) if row else None


def save_session(user_id: str, session_id: str, messages: list[str]) -> None:
    with get_connection() as connection:
        connection.execute(
            "REPLACE INTO chat_sessions (user_id, session_id, messages) VALUES (?, ?, ?)",
            (user_id, session_id, json.dumps(messages)),
        )
        connection.commit()


def delete_session(user_id: str, session_id: str) -> bool:
    with get_connection() as connection:
        cursor = connection.execute(
            "DELETE FROM chat_sessions WHERE user_id = ? AND session_id = ?",
            (user_id, session_id),
        )
        connection.commit()
    return cursor.rowcount > 0


def delete_all_sessions(user_id: str) -> int:
    with get_connection() as connection:
        cursor = connection.execute(
            "DELETE FROM chat_sessions WHERE user_id = ?",
            (user_id,),
        )
        connection.commit()
    return cursor.rowcount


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
