import hashlib
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

@pytest.fixture
def database(tmp_path, monkeypatch):
    from ChatBot import database

    path = tmp_path / "app.sqlite3"
    monkeypatch.setattr(database, "DATABASE_PATH", path)
    return database


def create_user(database, user_id="user-1", email="user@example.com"):
    with database.get_connection() as connection:
        connection.execute(
            "INSERT INTO users (id, email, password_hash, created_at) "
            "VALUES (?, ?, ?, ?)",
            (user_id, email, "hash", "2026-01-01T00:00:00+00:00"),
        )
        connection.commit()


def test_fresh_database_has_verification_schema(database):
    database_path = database.DATABASE_PATH
    database.initialize_database()

    with sqlite3.connect(database_path) as connection:
        columns = {
            row[1]: row[2]
            for row in connection.execute("PRAGMA table_info(users)").fetchall()
        }
        table = connection.execute(
            "SELECT 1 FROM sqlite_master "
            "WHERE type = 'table' AND name = 'email_verification_tokens'"
        ).fetchone()
        index = connection.execute(
            "SELECT 1 FROM sqlite_master "
            "WHERE type = 'index' AND name = 'email_verification_tokens_by_hash'"
        ).fetchone()

    assert columns["email_verified"] == "INTEGER"
    assert table
    assert index


def test_upgrade_marks_existing_users_verified(database):
    database_path = database.DATABASE_PATH
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            "CREATE TABLE users ("
            "id TEXT PRIMARY KEY, "
            "email TEXT NOT NULL UNIQUE COLLATE NOCASE, "
            "password_hash TEXT NOT NULL, "
            "created_at TEXT NOT NULL)"
        )
        connection.executemany(
            "INSERT INTO users (id, email, password_hash, created_at) "
            "VALUES (?, ?, ?, ?)",
            [
                ("old-1", "one@example.com", "hash", "2025-01-01"),
                ("old-2", "two@example.com", "hash", "2025-01-01"),
            ],
        )

    database.initialize_database()

    with sqlite3.connect(database_path) as connection:
        rows = connection.execute(
            "SELECT id, email_verified FROM users ORDER BY id"
        ).fetchall()
        column = connection.execute(
            "SELECT 1 FROM pragma_table_info('users') "
            "WHERE name = 'email_verified'"
        ).fetchone()

    assert column
    assert rows == [("old-1", 1), ("old-2", 1)]


def test_token_works_once_and_reuse_fails(database):
    database.initialize_database()
    create_user(database)

    raw_token = database.create_verification_token("user-1")

    assert database.consume_verification_token(raw_token) == "user-1"
    assert database.is_email_verified("user-1")
    assert database.set_email_verified("user-1", verified=False)
    assert not database.is_email_verified("user-1")
    assert database.consume_verification_token(raw_token) is None


def test_expired_and_unknown_tokens_fail(database):
    database.initialize_database()
    create_user(database)
    raw_token = database.create_verification_token("user-1")
    past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(
        timespec="seconds"
    )
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()

    with database.get_connection() as connection:
        connection.execute(
            "UPDATE email_verification_tokens SET expires_at = ? "
            "WHERE token_hash = ?",
            (past, token_hash),
        )
        connection.commit()

    assert database.consume_verification_token(raw_token) is None
    assert database.consume_verification_token("unknown-token") is None
    assert not database.is_email_verified("user-1")


def test_new_token_invalidates_older_token(database):
    database.initialize_database()
    create_user(database)
    older_token = database.create_verification_token("user-1")
    newer_token = database.create_verification_token("user-1")

    assert database.consume_verification_token(older_token) is None
    assert database.consume_verification_token(newer_token) == "user-1"


def test_raw_token_is_not_stored(database):
    database.initialize_database()
    create_user(database)
    raw_token = database.create_verification_token("user-1")

    with database.get_connection() as connection:
        rows = connection.execute(
            "SELECT token_hash FROM email_verification_tokens"
        ).fetchall()

    assert raw_token not in [row["token_hash"] for row in rows]
    assert raw_token not in str(rows)


def test_account_deletion_removes_verification_tokens(database):
    database.initialize_database()
    create_user(database)
    database.create_verification_token("user-1")

    assert database.delete_user_account("user-1")

    with database.get_connection() as connection:
        user = connection.execute(
            "SELECT 1 FROM users WHERE id = ?", ("user-1",)
        ).fetchone()
        tokens = connection.execute(
            "SELECT 1 FROM email_verification_tokens WHERE user_id = ?",
            ("user-1",),
        ).fetchall()

    assert user is None
    assert tokens == []
