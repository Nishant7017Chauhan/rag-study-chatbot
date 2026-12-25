"""Compatibility wrappers for the default SQLite repository."""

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


def _repository():
    try:
        from ChatBot.repositories.sqlite_repository import SQLiteRepository
    except ImportError:  # pragma: no cover
        from repositories.sqlite_repository import SQLiteRepository
    return SQLiteRepository()


def initialize_database() -> None:
    _repository().initialize_database()


def create_verification_token(user_id: str, ttl_hours: int = 24) -> str:
    return _repository().create_verification_token(user_id, ttl_hours)


def consume_verification_token(raw_token: str) -> str | None:
    return _repository().consume_verification_token(raw_token)


def is_email_verified(user_id: str) -> bool:
    return _repository().is_email_verified(user_id)


def get_user_by_email(email: str) -> dict | None:
    return _repository().get_user_by_email(email)


def set_email_verified(user_id: str, verified: bool = True) -> bool:
    return _repository().set_email_verified(user_id, verified)


def get_user_sessions(user_id: str) -> dict[str, list[str]]:
    return _repository().get_user_sessions(user_id)


def get_session(user_id: str, session_id: str) -> list[str] | None:
    return _repository().get_session(user_id, session_id)


def save_session(user_id: str, session_id: str, messages: list[str]) -> None:
    _repository().save_session(user_id, session_id, messages)


def delete_session(user_id: str, session_id: str) -> bool:
    return _repository().delete_session(user_id, session_id)


def delete_all_sessions(user_id: str) -> int:
    return _repository().delete_all_sessions(user_id)


def delete_user_account(user_id: str) -> bool:
    return _repository().delete_user_account(user_id)
