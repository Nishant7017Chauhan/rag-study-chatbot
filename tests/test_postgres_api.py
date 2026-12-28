import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from ChatBot.config import get_environment_value


CHATBOT_DIR = Path(__file__).resolve().parents[1]
POSTGRES_SCHEMA = CHATBOT_DIR / "migrations" / "postgres" / "001_init.sql"


class FakeEmbeddingModels:
    def embed_content(self, model, contents, config=None):
        texts = [contents] if isinstance(contents, str) else contents
        vector = [0.0] * 768
        vector[0] = 1.0
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=vector) for _ in texts
            ]
        )


@pytest.fixture
def postgres_api(tmp_path, monkeypatch):
    test_database_url = get_environment_value("TEST_DATABASE_URL")
    if not test_database_url:
        pytest.skip("TEST_DATABASE_URL is not set")
    if test_database_url == get_environment_value("DATABASE_URL"):
        pytest.fail("TEST_DATABASE_URL must not equal DATABASE_URL")

    psycopg = pytest.importorskip("psycopg")
    pytest.importorskip("psycopg_pool")

    monkeypatch.delenv("DATABASE_URL", raising=False)
    from ChatBot import api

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
        monkeypatch.setenv("EMBEDDING_DIMENSIONS", "768")
        monkeypatch.setenv("AUTH_SECRET_KEY", "test-secret-key-" + "x" * 32)
        monkeypatch.setenv("REQUIRE_EMAIL_VERIFICATION", "false")
        monkeypatch.setenv("ADMIN_EMAILS", "")

        from ChatBot import (
            auth,
            chatbot,
            document_service,
            knowledge_base,
            pgvector_store,
            retriever,
        )
        from ChatBot.repositories.postgres_repository import PostgresRepository

        repository = PostgresRepository(search_path=schema)
        store = pgvector_store.PgVectorStore(repository)
        fake_client = SimpleNamespace(models=FakeEmbeddingModels())

        monkeypatch.setattr(api, "_repository", repository)
        monkeypatch.setattr(api, "_admin_emails", set())
        monkeypatch.setattr(auth, "_repository", repository)
        monkeypatch.setattr(document_service, "_repository", repository)
        monkeypatch.setattr(document_service, "_vector_store", store)
        monkeypatch.setattr(
            document_service,
            "UPLOAD_DIRECTORY",
            tmp_path / "user_documents",
        )
        monkeypatch.setattr(knowledge_base, "_vector_store", store)
        monkeypatch.setattr(retriever, "_vector_store", store)
        monkeypatch.setattr(pgvector_store, "get_client", lambda: fake_client)
        monkeypatch.setattr(
            pgvector_store.vector_store,
            "DEFAULT_KNOWLEDGE_DIR",
            str(tmp_path / "knowledge"),
        )
        monkeypatch.setattr(
            chatbot,
            "_ask_model",
            lambda prompt: "mocked answer",
        )

        with TestClient(api.app) as client:
            yield client, repository
        repository.close()
    finally:
        admin.execute(
            psycopg.sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
                psycopg.sql.Identifier(schema)
            )
        )
        admin.close()


def test_postgres_api_account_document_and_chat_lifecycle(postgres_api):
    client, repository = postgres_api

    register = client.post(
        "/api/auth/register",
        json={
            "email": "postgres-api@example.com",
            "password": "test-password-123",
        },
    )
    assert register.status_code == 201
    token = register.json()["access_token"]

    login = client.post(
        "/api/auth/login",
        json={
            "email": "postgres-api@example.com",
            "password": "test-password-123",
        },
    )
    assert login.status_code == 200
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

    upload = client.post(
        "/api/documents/upload",
        headers=headers,
        files={"files": ("notes.txt", b"small text document", "text/plain")},
    )
    assert upload.status_code == 202
    document_id = upload.json()["documents"][0]["id"]

    chat = client.post(
        "/chat",
        headers=headers,
        json={"message": "What is in my document?", "session_id": "postgres"},
    )
    assert chat.status_code == 200
    assert chat.json()["reply"] == "mocked answer"

    delete_document = client.delete(
        f"/api/documents/{document_id}",
        headers=headers,
    )
    assert delete_document.status_code == 200
    assert client.delete("/api/auth/me", headers=headers).status_code == 200

    with repository.connection() as connection:
        counts = connection.execute(
            "SELECT "
            "(SELECT COUNT(*) FROM users) AS users, "
            "(SELECT COUNT(*) FROM documents) AS documents, "
            "(SELECT COUNT(*) FROM chunks) AS chunks, "
            "(SELECT COUNT(*) FROM chat_sessions) AS sessions, "
            "(SELECT COUNT(*) FROM email_verification_tokens) AS tokens"
        ).fetchone()
    assert counts == {
        "users": 0,
        "documents": 0,
        "chunks": 0,
        "sessions": 0,
        "tokens": 0,
    }
