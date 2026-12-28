import uuid
from pathlib import Path

import pytest

from ChatBot.config import get_environment_value
from ChatBot.repositories.interfaces import DocumentQuotaExceeded


CHATBOT_DIR = Path(__file__).resolve().parents[1]
POSTGRES_SCHEMA = CHATBOT_DIR / "migrations" / "postgres" / "001_init.sql"


@pytest.fixture(params=["sqlite", "postgres"])
def repository(request, tmp_path, monkeypatch):
    if request.param == "sqlite":
        from ChatBot import database
        from ChatBot.repositories.sqlite_repository import SQLiteRepository

        monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "app.sqlite3")
        repository = SQLiteRepository()
        repository.initialize_database()
        yield repository
        return

    test_database_url = get_environment_value("TEST_DATABASE_URL")
    if not test_database_url:
        pytest.skip("TEST_DATABASE_URL is not set")
    if test_database_url == get_environment_value("DATABASE_URL"):
        pytest.fail("TEST_DATABASE_URL must not equal DATABASE_URL")

    psycopg = pytest.importorskip("psycopg")
    pytest.importorskip("psycopg_pool")
    from ChatBot.repositories.postgres_repository import PostgresRepository

    schema = f"test_{uuid.uuid4().hex}"
    admin = psycopg.connect(
        test_database_url,
        autocommit=True,
        connect_timeout=5,
    )
    try:
        admin.execute(
            psycopg.sql.SQL("CREATE SCHEMA {}").format(
                psycopg.sql.Identifier(schema)
            )
        )
        admin.execute(
            psycopg.sql.SQL("SET search_path TO {}").format(
                psycopg.sql.Identifier(schema)
            )
        )
        admin.execute(POSTGRES_SCHEMA.read_text(encoding="utf-8"))

        monkeypatch.setenv("DATABASE_URL", test_database_url)
        repo = PostgresRepository(search_path=schema)
        yield repo
        repo.close()
    finally:
        admin.execute(
            psycopg.sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
                psycopg.sql.Identifier(schema)
            )
        )
        admin.close()


def create_user(repository, user_id="user-1", email="user@example.com"):
    assert repository.create_user(
        user_id,
        email,
        "hash",
        "2026-01-01T00:00:00+00:00",
    )


def test_user_contract(repository):
    repository.initialize_database()
    create_user(repository)

    assert not repository.create_user(
        "user-2",
        "USER@example.com",
        "other-hash",
        "2026-01-01T00:00:00+00:00",
    )
    assert repository.get_user_credentials(" USER@example.com ") == {
        "id": "user-1",
        "email": "user@example.com",
        "password_hash": "hash",
    }
    assert repository.get_user_by_id("user-1") == {
        "id": "user-1",
        "email": "user@example.com",
        "email_verified": False,
    }
    assert repository.get_user_by_email("USER@example.com") == {
        "id": "user-1",
        "email": "user@example.com",
    }
    assert repository.set_email_verified("user-1")
    assert repository.is_email_verified("user-1")
    assert not repository.set_email_verified("missing")


def test_verification_token_contract(repository):
    repository.initialize_database()
    create_user(repository)

    older = repository.create_verification_token("user-1")
    newer = repository.create_verification_token("user-1")
    assert repository.consume_verification_token(older) is None
    assert repository.consume_verification_token(newer) == "user-1"
    assert repository.is_email_verified("user-1")
    assert repository.consume_verification_token(newer) is None

    repository.set_email_verified("user-1", verified=False)
    expired = repository.create_verification_token("user-1", ttl_hours=-1)
    assert repository.consume_verification_token(expired) is None
    assert not repository.is_email_verified("user-1")


def test_chat_session_contract(repository):
    repository.initialize_database()
    create_user(repository)

    repository.save_session("user-1", "session-1", ["first"])
    assert repository.get_session("user-1", "session-1") == ["first"]
    assert repository.get_user_sessions("user-1") == {
        "session-1": ["first"]
    }

    repository.save_session("user-1", "session-1", ["updated"])
    assert repository.get_session("user-1", "session-1") == ["updated"]
    assert repository.delete_session("user-1", "session-1")
    assert repository.delete_all_sessions("user-1") == 0


def test_document_contract(repository, tmp_path):
    repository.initialize_database()
    create_user(repository)

    repository.save_failed_document(
        "failed",
        "user-1",
        "failed.txt",
        10,
        "bad upload",
        "2026-01-01T00:00:00+00:00",
    )
    assert repository.document_exists("failed", "user-1")
    assert repository.list_user_documents("user-1")[0]["status"] == "failed"
    repository.set_document_status("failed", "user-1", "ready", "cleared")
    assert repository.get_document_for_delete("failed", "user-1") == {
        "id": "failed",
        "user_id": "user-1",
        "file_path": "",
    }

    user_directory = tmp_path / "user-1"
    user_directory.mkdir()
    temporary = tmp_path / "first.part"
    temporary.write_text("first", encoding="utf-8")
    staged = {
        "user_id": "user-1",
        "user_directory": user_directory,
        "temporary_path": temporary,
        "extension": ".txt",
        "filename": "first.txt",
        "file_size": 5,
        "sha256": "first-hash",
    }
    results, queued = repository.register_staged_uploads(
        [staged],
        max_docs_per_user=2,
        max_user_storage_bytes=100,
    )
    assert results[0]["duplicate"] is False
    assert queued[0]["user_id"] == "user-1"

    duplicate_temporary = tmp_path / "duplicate.part"
    duplicate_temporary.write_text("duplicate", encoding="utf-8")
    duplicate = {
        **staged,
        "temporary_path": duplicate_temporary,
        "filename": "duplicate.txt",
    }
    duplicate_results, duplicate_queued = repository.register_staged_uploads(
        [duplicate],
        max_docs_per_user=2,
        max_user_storage_bytes=100,
    )
    assert duplicate_results[0]["duplicate"] is True
    assert duplicate_queued == []

    repository.delete_document(results[0]["id"], "user-1")
    assert not repository.document_exists(results[0]["id"], "user-1")


def test_document_quota_contract(repository, tmp_path):
    repository.initialize_database()
    create_user(repository)
    user_directory = tmp_path / "user-1"
    user_directory.mkdir()

    staged = []
    for index in range(2):
        temporary = tmp_path / f"{index}.part"
        temporary.write_text(str(index), encoding="utf-8")
        staged.append(
            {
                "user_id": "user-1",
                "user_directory": user_directory,
                "temporary_path": temporary,
                "extension": ".txt",
                "filename": f"{index}.txt",
                "file_size": 1,
                "sha256": f"hash-{index}",
            }
        )

    with pytest.raises(DocumentQuotaExceeded) as exc:
        repository.register_staged_uploads(
            staged,
            max_docs_per_user=1,
            max_user_storage_bytes=100,
        )
    assert exc.value.status_code == 429
    assert repository.list_user_documents("user-1") == []
    assert not list(user_directory.iterdir())


def test_delete_all_user_data_contract(repository, tmp_path):
    repository.initialize_database()
    create_user(repository)
    repository.save_session("user-1", "session-1", ["history"])
    repository.create_verification_token("user-1")

    user_directory = tmp_path / "user-1"
    user_directory.mkdir()
    temporary = tmp_path / "document.part"
    temporary.write_text("document", encoding="utf-8")
    staged = {
        "user_id": "user-1",
        "user_directory": user_directory,
        "temporary_path": temporary,
        "extension": ".txt",
        "filename": "document.txt",
        "file_size": 8,
        "sha256": "document-hash",
    }
    repository.register_staged_uploads(
        [staged],
        max_docs_per_user=2,
        max_user_storage_bytes=100,
    )
    documents = repository.get_all_user_documents("user-1")

    assert repository.delete_all_user_data("user-1")
    assert repository.get_user_by_id("user-1") is None
    assert repository.get_session("user-1", "session-1") is None
    assert repository.get_all_user_documents("user-1") == []
    assert len(documents) == 1
    Path(documents[0]["file_path"]).unlink()
