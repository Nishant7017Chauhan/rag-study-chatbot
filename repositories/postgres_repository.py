import hashlib
import json
import logging
import os
import secrets
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Iterator

from psycopg.errors import UniqueViolation
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

try:
    from ChatBot.config import get_environment_value
except ImportError:  # pragma: no cover
    from config import get_environment_value

from .interfaces import (
    DocumentQuotaExceeded,
    DocumentTransaction,
    Repository,
)


logger = logging.getLogger(__name__)


def _positive_timeout_seconds(name: str, default: int) -> int:
    raw = get_environment_value(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"{name} must be a positive integer.") from exc
    if value < 1:
        raise RuntimeError(f"{name} must be a positive integer.")
    return value


def _iso_timestamp(value) -> str:
    if isinstance(value, datetime):
        return value.isoformat(timespec="milliseconds")
    return value


class PostgresDocumentTransaction(DocumentTransaction):
    def __init__(self, connection) -> None:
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


class PostgresRepository(Repository):
    def __init__(self, search_path: str | None = None) -> None:
        self._search_path = search_path
        self._pool = None
        self._pool_url = None
        self._reconnect_log_lock = threading.Lock()
        self._last_reconnect_log = 0.0

    def _log_reconnect_failure(self, exc: Exception) -> None:
        now = time.monotonic()
        with self._reconnect_log_lock:
            if now - self._last_reconnect_log < 3:
                return
            self._last_reconnect_log = now

        sqlstate = getattr(exc, "sqlstate", None)
        if sqlstate is None:
            sqlstate = getattr(getattr(exc, "diag", None), "sqlstate", None)
        if sqlstate:
            logger.warning(
                "Postgres reconnect failed error_class=%s sqlstate=%s",
                exc.__class__.__name__,
                sqlstate,
            )
        else:
            logger.warning(
                "Postgres reconnect failed error_class=%s",
                exc.__class__.__name__,
            )

    def _get_pool(self) -> ConnectionPool:
        database_url = get_environment_value("DATABASE_URL")
        if not database_url:
            raise RuntimeError("DATABASE_URL is required")

        if self._pool is not None and database_url == self._pool_url:
            return self._pool

        if self._pool is not None:
            self._pool.close()

        options = "-c statement_timeout=5000"
        if self._search_path:
            options = f"-c search_path={self._search_path} {options}"

        connect_timeout = _positive_timeout_seconds(
            "POSTGRES_CONNECT_TIMEOUT_SECONDS", 8
        )
        pool_timeout = _positive_timeout_seconds(
            "POSTGRES_POOL_TIMEOUT_SECONDS", 60
        )
        pool = ConnectionPool(
            conninfo=database_url,
            min_size=1,
            max_size=3,
            kwargs={
                "autocommit": False,
                "row_factory": dict_row,
                "connect_timeout": connect_timeout,
                "options": options,
            },
            reconnect_failed=self._log_reconnect_failure,
            open=False,
        )
        try:
            pool.open(wait=True, timeout=pool_timeout)
        except Exception as exc:
            logger.error(
                "Postgres pool open failed error_class=%s",
                exc.__class__.__name__,
            )
            raise
        self._pool = pool
        self._pool_url = database_url
        self._pool_timeout = pool_timeout
        return pool

    @contextmanager
    def _connection(self):
        try:
            pool = self._get_pool()
            pool_timeout = getattr(
                self, "_pool_timeout",
                _positive_timeout_seconds("POSTGRES_POOL_TIMEOUT_SECONDS", 60),
            )
            with pool.connection(timeout=pool_timeout) as connection:
                yield connection
        except Exception as exc:
            logger.error(
                "Postgres repository error: %s",
                exc.__class__.__name__,
            )
            raise

    @contextmanager
    def connection(self):
        with self._connection() as connection:
            yield connection

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None
            self._pool_url = None

    def initialize_database(self) -> None:
        # The schema is managed by migrations/postgres/001_init.sql.
        pass

    def validate_database(self) -> None:
        expected_tables = {
            "users",
            "email_verification_tokens",
            "documents",
            "chat_sessions",
            "chunks",
        }
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = current_schema() "
                "AND table_name = ANY(%s::text[])",
                (list(expected_tables),),
            ).fetchall()
            dimension = connection.execute(
                "SELECT format_type(a.atttypid, a.atttypmod) AS type "
                "FROM pg_attribute a "
                "JOIN pg_class c ON c.oid = a.attrelid "
                "JOIN pg_namespace n ON n.oid = c.relnamespace "
                "WHERE n.nspname = current_schema() "
                "AND c.relname = 'chunks' AND a.attname = 'embedding'"
            ).fetchone()

        missing = expected_tables - {row["table_name"] for row in rows}
        if missing:
            raise RuntimeError(
                "Postgres schema is incomplete. Apply "
                "migrations/postgres/001_init.sql as described in "
                "SUPABASE_SETUP.md."
            )
        if not dimension or dimension["type"] != "vector(768)":
            raise RuntimeError(
                "Postgres embedding dimension mismatch: expected vector(768). "
                "Apply migrations/postgres/001_init.sql as described in "
                "SUPABASE_SETUP.md."
            )

    def create_user(
        self, user_id: str, email: str, password_hash: str, created_at: str
    ) -> bool:
        with self._connection() as connection:
            connection.execute(
                "SELECT pg_advisory_xact_lock(hashtext(%s))",
                (email.strip(),),
            )
            existing = connection.execute(
                "SELECT 1 FROM users WHERE LOWER(email) = LOWER(%s)",
                (email.strip(),),
            ).fetchone()
            if existing:
                return False
            try:
                connection.execute(
                    "INSERT INTO users "
                    "(id, email, password_hash, created_at) "
                    "VALUES (%s, %s, %s, %s)",
                    (user_id, email, password_hash, created_at),
                )
            except UniqueViolation as exc:
                if exc.diag.constraint_name == "users_email_key":
                    return False
                raise
        return True

    def get_user_credentials(self, email: str) -> dict | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT id, email, password_hash FROM users "
                "WHERE LOWER(email) = LOWER(%s)",
                (email.strip(),),
            ).fetchone()
        return dict(row) if row else None

    def get_user_by_id(self, user_id: str) -> dict | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT id, email, email_verified FROM users WHERE id = %s",
                (user_id,),
            ).fetchone()
        return dict(row) if row else None

    def get_user_by_email(self, email: str) -> dict | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT id, email FROM users WHERE LOWER(email) = LOWER(%s)",
                (email.strip(),),
            ).fetchone()
        return {"id": row["id"], "email": row["email"]} if row else None

    def is_email_verified(self, user_id: str) -> bool:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT email_verified FROM users WHERE id = %s",
                (user_id,),
            ).fetchone()
        return bool(row and row["email_verified"])

    def set_email_verified(self, user_id: str, verified: bool = True) -> bool:
        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE users SET email_verified = %s WHERE id = %s",
                (bool(verified), user_id),
            )
        return cursor.rowcount > 0

    def create_verification_token(self, user_id: str, ttl_hours: int = 24) -> str:
        raw_token = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
        now = datetime.now(timezone.utc)
        expires_at = now + timedelta(hours=ttl_hours)

        with self._connection() as connection:
            connection.execute(
                "UPDATE email_verification_tokens SET used_at = %s "
                "WHERE user_id = %s AND used_at IS NULL",
                (now, user_id),
            )
            connection.execute(
                "INSERT INTO email_verification_tokens "
                "(id, user_id, token_hash, expires_at, used_at, created_at) "
                "VALUES (%s, %s, %s, %s, NULL, %s)",
                (
                    secrets.token_urlsafe(32),
                    user_id,
                    token_hash,
                    expires_at,
                    now,
                ),
            )
        return raw_token

    def consume_verification_token(self, raw_token: str) -> str | None:
        token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
        now = datetime.now(timezone.utc)

        with self._connection() as connection:
            row = connection.execute(
                "UPDATE email_verification_tokens SET used_at = %s "
                "WHERE token_hash = %s AND used_at IS NULL "
                "AND expires_at > %s RETURNING user_id",
                (now, token_hash, now),
            ).fetchone()
            if row is None:
                return None
            connection.execute(
                "UPDATE users SET email_verified = TRUE WHERE id = %s",
                (row["user_id"],),
            )
        return row["user_id"]

    def get_user_sessions(self, user_id: str) -> dict[str, list[str]]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT session_id, messages FROM chat_sessions "
                "WHERE user_id = %s",
                (user_id,),
            ).fetchall()
        return {
            row["session_id"]: json.loads(row["messages"]) for row in rows
        }

    def get_session(self, user_id: str, session_id: str) -> list[str] | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT messages FROM chat_sessions "
                "WHERE user_id = %s AND session_id = %s",
                (user_id, session_id),
            ).fetchone()
        return json.loads(row["messages"]) if row else None

    def save_session(
        self, user_id: str, session_id: str, messages: list[str]
    ) -> None:
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO chat_sessions (user_id, session_id, messages) "
                "VALUES (%s, %s, %s) "
                "ON CONFLICT (user_id, session_id) DO UPDATE "
                "SET messages = EXCLUDED.messages",
                (user_id, session_id, json.dumps(messages)),
            )

    def delete_session(self, user_id: str, session_id: str) -> bool:
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM chat_sessions "
                "WHERE user_id = %s AND session_id = %s",
                (user_id, session_id),
            )
        return cursor.rowcount > 0

    def delete_all_sessions(self, user_id: str) -> int:
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM chat_sessions WHERE user_id = %s",
                (user_id,),
            )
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
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO documents "
                "(id, user_id, filename, file_path, file_size, sha256, status, "
                "error, created_at) "
                "VALUES (%s, %s, %s, '', %s, %s, 'failed', %s, %s)",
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

    def register_staged_uploads(
        self,
        staged_files: list[dict],
        max_docs_per_user: int,
        max_user_storage_bytes: int,
    ) -> tuple[list[dict], list[dict]]:
        results = []
        queued = []
        moved_paths = []
        try:
            with self._connection() as connection:
                connection.execute(
                    "SELECT pg_advisory_xact_lock(hashtext(%s))",
                    (staged_files[0]["user_id"],),
                )
                usage = connection.execute(
                    "SELECT COUNT(*) AS document_count, "
                    "COALESCE(SUM(file_size), 0) AS storage_bytes "
                    "FROM documents WHERE user_id = %s AND file_path <> ''",
                    (staged_files[0]["user_id"],),
                ).fetchone()
                document_count = usage["document_count"]
                storage_bytes = usage["storage_bytes"]

                for staged in staged_files:
                    existing = connection.execute(
                        "SELECT id, filename, file_size, status, error, created_at "
                        "FROM documents WHERE user_id = %s AND sha256 = %s",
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
                                "created_at": _iso_timestamp(
                                    existing["created_at"]
                                ),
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
                        "VALUES (%s, %s, %s, %s, %s, %s, 'processing', %s)",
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
        except Exception:
            for path in moved_paths:
                os.unlink(path) if os.path.exists(path) else None
            raise
        finally:
            for staged in staged_files:
                staged["temporary_path"].unlink(missing_ok=True)
        return results, queued

    def document_exists(self, document_id: str, user_id: str) -> bool:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT 1 FROM documents WHERE id = %s AND user_id = %s",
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
        with self._connection() as connection:
            connection.execute(
                "UPDATE documents SET status = %s, error = %s "
                "WHERE id = %s AND user_id = %s",
                (status, error, document_id, user_id),
            )

    def list_user_documents(self, user_id: str) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT id, filename, file_size, status, error, created_at "
                "FROM documents WHERE user_id = %s "
                "ORDER BY created_at DESC, id DESC",
                (user_id,),
            ).fetchall()
        result = [dict(row) for row in rows]
        for row in result:
            row["created_at"] = _iso_timestamp(row["created_at"])
        return result

    def get_document_for_delete(
        self, document_id: str, user_id: str
    ) -> dict | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT id, user_id, file_path FROM documents "
                "WHERE id = %s AND user_id = %s",
                (document_id, user_id),
            ).fetchone()
        return dict(row) if row else None

    def delete_document(self, document_id: str, user_id: str) -> None:
        with self._connection() as connection:
            connection.execute(
                "DELETE FROM documents WHERE id = %s AND user_id = %s",
                (document_id, user_id),
            )

    def get_all_user_documents(self, user_id: str) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT id, user_id, file_path FROM documents "
                "WHERE user_id = %s",
                (user_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    @contextmanager
    def begin_document_transaction(self) -> Iterator[DocumentTransaction]:
        with self._connection() as connection:
            connection.execute(
                "LOCK TABLE documents IN SHARE ROW EXCLUSIVE MODE"
            )
            yield PostgresDocumentTransaction(connection)

    def delete_user_account(self, user_id: str) -> bool:
        with self._connection() as connection:
            row = connection.execute(
                "DELETE FROM users WHERE id = %s RETURNING id",
                (user_id,),
            ).fetchone()
        return row is not None

    def delete_all_user_data(self, user_id: str) -> bool:
        # One DELETE cascades documents, sessions, tokens, and chunks.
        return self.delete_user_account(user_id)
