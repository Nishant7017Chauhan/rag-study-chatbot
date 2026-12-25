import hashlib
import json
import os
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Iterator

try:
    from ChatBot import database
except ImportError:  # pragma: no cover
    import database

from .interfaces import (
    DocumentQuotaExceeded,
    DocumentTransaction,
    Repository,
)


class SQLiteDocumentTransaction(DocumentTransaction):
    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection

    def get_all_documents_for_cleanup(self) -> list[dict]:
        rows = self._connection.execute(
            "SELECT id, file_path FROM documents"
        ).fetchall()
        return [dict(row) for row in rows]

    def mark_processing_documents_failed(self) -> int:
        cursor = self._connection.execute(
            "UPDATE documents SET status = 'failed', "
            "error = 'Processing was interrupted by an application restart.' "
            "WHERE status = 'processing'"
        )
        return cursor.rowcount


class SQLiteRepository(Repository):
    def initialize_database(self) -> None:
        with database.get_connection() as connection:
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
                row["name"]
                for row in connection.execute("PRAGMA table_info(users)").fetchall()
            }
            if "email_verified" not in user_columns:
                connection.execute(
                    "ALTER TABLE users ADD COLUMN email_verified "
                    "INTEGER NOT NULL DEFAULT 0 CHECK (email_verified IN (0, 1))"
                )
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

    def create_user(
        self, user_id: str, email: str, password_hash: str, created_at: str
    ) -> bool:
        try:
            with database.get_connection() as connection:
                connection.execute(
                    "INSERT INTO users "
                    "(id, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                    (user_id, email, password_hash, created_at),
                )
                connection.commit()
        except sqlite3.IntegrityError as exc:
            if "UNIQUE constraint failed: users.email" in str(exc):
                return False
            raise
        return True

    def get_user_credentials(self, email: str) -> dict | None:
        with database.get_connection() as connection:
            user = connection.execute(
                "SELECT id, email, password_hash FROM users "
                "WHERE email = ? COLLATE NOCASE",
                (email.strip(),),
            ).fetchone()
        return dict(user) if user else None

    def get_user_by_id(self, user_id: str) -> dict | None:
        with database.get_connection() as connection:
            user = connection.execute(
                "SELECT id, email, email_verified FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
        return dict(user) if user else None

    def get_user_by_email(self, email: str) -> dict | None:
        with database.get_connection() as connection:
            row = connection.execute(
                "SELECT id, email FROM users WHERE email = ? COLLATE NOCASE",
                (email.strip(),),
            ).fetchone()
        return {"id": row["id"], "email": row["email"]} if row else None

    def is_email_verified(self, user_id: str) -> bool:
        with database.get_connection() as connection:
            row = connection.execute(
                "SELECT email_verified FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
        return bool(row and row["email_verified"])

    def set_email_verified(self, user_id: str, verified: bool = True) -> bool:
        with database.get_connection() as connection:
            cursor = connection.execute(
                "UPDATE users SET email_verified = ? WHERE id = ?",
                (int(bool(verified)), user_id),
            )
            connection.commit()
        return cursor.rowcount > 0

    def create_verification_token(self, user_id: str, ttl_hours: int = 24) -> str:
        raw_token = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
        now = datetime.now(timezone.utc)
        created_at = now.isoformat(timespec="seconds")
        expires_at = (now + timedelta(hours=ttl_hours)).isoformat(timespec="seconds")

        with database.get_connection() as connection:
            connection.execute(
                "UPDATE email_verification_tokens SET used_at = ? "
                "WHERE user_id = ? AND used_at IS NULL",
                (created_at, user_id),
            )
            connection.execute(
                "INSERT INTO email_verification_tokens "
                "(id, user_id, token_hash, expires_at, used_at, created_at) "
                "VALUES (?, ?, ?, ?, NULL, ?)",
                (
                    secrets.token_urlsafe(32),
                    user_id,
                    token_hash,
                    expires_at,
                    created_at,
                ),
            )
            connection.commit()
        return raw_token

    def consume_verification_token(self, raw_token: str) -> str | None:
        token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")

        with database.get_connection() as connection:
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

    def get_user_sessions(self, user_id: str) -> dict[str, list[str]]:
        with database.get_connection() as connection:
            rows = connection.execute(
                "SELECT session_id, messages FROM chat_sessions WHERE user_id = ?",
                (user_id,),
            ).fetchall()
        return {
            row["session_id"]: json.loads(row["messages"]) for row in rows
        }

    def get_session(self, user_id: str, session_id: str) -> list[str] | None:
        with database.get_connection() as connection:
            row = connection.execute(
                "SELECT messages FROM chat_sessions "
                "WHERE user_id = ? AND session_id = ?",
                (user_id, session_id),
            ).fetchone()
        return json.loads(row["messages"]) if row else None

    def save_session(
        self, user_id: str, session_id: str, messages: list[str]
    ) -> None:
        with database.get_connection() as connection:
            connection.execute(
                "REPLACE INTO chat_sessions (user_id, session_id, messages) "
                "VALUES (?, ?, ?)",
                (user_id, session_id, json.dumps(messages)),
            )
            connection.commit()

    def delete_session(self, user_id: str, session_id: str) -> bool:
        with database.get_connection() as connection:
            cursor = connection.execute(
                "DELETE FROM chat_sessions WHERE user_id = ? AND session_id = ?",
                (user_id, session_id),
            )
            connection.commit()
        return cursor.rowcount > 0

    def delete_all_sessions(self, user_id: str) -> int:
        with database.get_connection() as connection:
            cursor = connection.execute(
                "DELETE FROM chat_sessions WHERE user_id = ?",
                (user_id,),
            )
            connection.commit()
        return cursor.rowcount

    def save_failed_document(
        self,
        document_id: str,
        user_id: str,
        filename: str,
        size: int,
        reason: str,
        created_at: str,
    ) -> None:
        with database.get_connection() as connection:
            connection.execute(
                "INSERT INTO documents "
                "(id, user_id, filename, file_path, file_size, sha256, status, "
                "error, created_at) "
                "VALUES (?, ?, ?, '', ?, ?, 'failed', ?, ?)",
                (
                    document_id,
                    user_id,
                    filename,
                    size,
                    f"rejected:{uuid.uuid4().hex}",
                    reason[:500],
                    created_at,
                ),
            )
            connection.commit()

    def register_staged_uploads(
        self,
        staged_files: list[dict],
        max_docs_per_user: int,
        max_user_storage_bytes: int,
    ) -> tuple[list[dict], list[dict]]:
        results = []
        queued = []
        moved_paths: list[os.PathLike] = []
        try:
            with database.get_connection() as connection:
                connection.execute("BEGIN IMMEDIATE")
                usage = connection.execute(
                    "SELECT COUNT(*) AS document_count, "
                    "COALESCE(SUM(file_size), 0) AS storage_bytes "
                    "FROM documents WHERE user_id = ? AND file_path <> ''",
                    (staged_files[0]["user_id"],),
                ).fetchone()
                document_count = usage["document_count"]
                storage_bytes = usage["storage_bytes"]
                for staged in staged_files:
                    existing = connection.execute(
                        "SELECT id, filename, file_size, status, error, created_at "
                        "FROM documents WHERE user_id = ? AND sha256 = ?",
                        (staged["user_id"], staged["sha256"]),
                    ).fetchone()
                    if existing:
                        results.append(
                            {
                                "id": existing["id"],
                                "filename": existing["filename"],
                                "size": existing["file_size"],
                                "status": existing["status"],
                                "error": existing["error"],
                                "created_at": existing["created_at"],
                                "duplicate": True,
                            }
                        )
                        continue

                    if document_count >= max_docs_per_user:
                        raise DocumentQuotaExceeded(
                            429,
                            (
                                f"You have reached the {max_docs_per_user}-document limit. "
                                "Delete a document before uploading more."
                            ),
                        )
                    if storage_bytes + staged["file_size"] > max_user_storage_bytes:
                        raise DocumentQuotaExceeded(
                            413,
                            (
                                f"This upload would exceed your "
                                f"{max_user_storage_bytes // (1024 * 1024)} MB total "
                                "storage limit. Delete documents or upload a smaller file."
                            ),
                        )

                    document_id = str(uuid.uuid4())
                    destination = (
                        staged["user_directory"]
                        / f"{document_id}{staged['extension']}"
                    )
                    os.replace(staged["temporary_path"], destination)
                    moved_paths.append(destination)
                    created_at = datetime.now(timezone.utc).isoformat(
                        timespec="milliseconds"
                    )
                    connection.execute(
                        "INSERT INTO documents "
                        "(id, user_id, filename, file_path, file_size, sha256, "
                        "status, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, 'processing', ?)",
                        (
                            document_id,
                            staged["user_id"],
                            staged["filename"],
                            str(destination),
                            staged["file_size"],
                            staged["sha256"],
                            created_at,
                        ),
                    )
                    results.append(
                        {
                            "id": document_id,
                            "filename": staged["filename"],
                            "size": staged["file_size"],
                            "status": "processing",
                            "error": None,
                            "created_at": created_at,
                            "duplicate": False,
                        }
                    )
                    queued.append(
                        {
                            "id": document_id,
                            "user_id": staged["user_id"],
                            "filename": staged["filename"],
                            "path": str(destination),
                        }
                    )
                    document_count += 1
                    storage_bytes += staged["file_size"]
                connection.commit()
        except Exception:
            for path in moved_paths:
                os.unlink(path) if os.path.exists(path) else None
            raise
        finally:
            for staged in staged_files:
                staged["temporary_path"].unlink(missing_ok=True)
        return results, queued

    def document_exists(self, document_id: str, user_id: str) -> bool:
        with database.get_connection() as connection:
            row = connection.execute(
                "SELECT 1 FROM documents WHERE id = ? AND user_id = ?",
                (document_id, user_id),
            ).fetchone()
        return row is not None

    def set_document_status(
        self,
        document_id: str,
        user_id: str,
        status: str,
        error: str | None = None,
    ) -> None:
        with database.get_connection() as connection:
            connection.execute(
                "UPDATE documents SET status = ?, error = ? "
                "WHERE id = ? AND user_id = ?",
                (status, error, document_id, user_id),
            )
            connection.commit()

    def list_user_documents(self, user_id: str) -> list[dict]:
        with database.get_connection() as connection:
            rows = connection.execute(
                "SELECT id, filename, file_size, status, error, created_at "
                "FROM documents WHERE user_id = ? "
                "ORDER BY created_at DESC, rowid DESC",
                (user_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_document_for_delete(
        self, document_id: str, user_id: str
    ) -> dict | None:
        with database.get_connection() as connection:
            row = connection.execute(
                "SELECT id, user_id, file_path FROM documents "
                "WHERE id = ? AND user_id = ?",
                (document_id, user_id),
            ).fetchone()
        return dict(row) if row else None

    def delete_document(self, document_id: str, user_id: str) -> None:
        with database.get_connection() as connection:
            connection.execute(
                "DELETE FROM documents WHERE id = ? AND user_id = ?",
                (document_id, user_id),
            )
            connection.commit()

    def get_all_user_documents(self, user_id: str) -> list[dict]:
        with database.get_connection() as connection:
            rows = connection.execute(
                "SELECT id, user_id, file_path FROM documents WHERE user_id = ?",
                (user_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    @contextmanager
    def begin_document_transaction(self) -> Iterator[DocumentTransaction]:
        with database.get_connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            yield SQLiteDocumentTransaction(connection)
            connection.commit()

    def delete_user_account(self, user_id: str) -> bool:
        with database.get_connection() as connection:
            history_table = connection.execute(
                "SELECT 1 FROM sqlite_master "
                "WHERE type = 'table' AND name = 'chat_sessions'"
            ).fetchone()
            if history_table:
                connection.execute(
                    "DELETE FROM chat_sessions WHERE user_id = ?", (user_id,)
                )
            cursor = connection.execute(
                "DELETE FROM users WHERE id = ?", (user_id,)
            )
            connection.commit()
        return cursor.rowcount > 0

    def delete_all_user_data(self, user_id: str) -> bool:
        with database.get_connection() as connection:
            connection.execute(
                "DELETE FROM documents WHERE user_id = ?", (user_id,)
            )
            connection.execute(
                "DELETE FROM chat_sessions WHERE user_id = ?", (user_id,)
            )
            cursor = connection.execute(
                "DELETE FROM users WHERE id = ?", (user_id,)
            )
            connection.commit()
        return cursor.rowcount > 0
