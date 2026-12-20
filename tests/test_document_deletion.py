import pytest
from fastapi.testclient import TestClient


class FakeCollection:
    def __init__(self):
        self.records = {}

    def get(self, where, include):
        conditions = where.get("$and", [where])
        ids = [
            record_id
            for record_id, metadata in self.records.items()
            if all(metadata.get(key) == value for condition in conditions for key, value in condition.items())
        ]
        return {"ids": ids}

    def delete(self, ids):
        for record_id in ids:
            self.records.pop(record_id, None)


@pytest.fixture
def deletion_app(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTH_SECRET_KEY", "test-secret-key-" + "x" * 32)
    monkeypatch.setenv("APP_DATABASE_PATH", str(tmp_path / "app.sqlite3"))
    monkeypatch.setenv("ADMIN_EMAILS", "")

    from ChatBot import api, database, document_service, vector_store

    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "app.sqlite3")
    upload_root = tmp_path / "user_documents"
    monkeypatch.setattr(document_service, "UPLOAD_DIRECTORY", upload_root)
    database.initialize_database()
    collection = FakeCollection()
    monkeypatch.setattr(vector_store, "_user_documents_collection", lambda: collection)

    with TestClient(api.app) as client:
        yield client, api, database, upload_root, collection


def register(client, email):
    response = client.post(
        "/api/auth/register",
        json={"email": email, "password": "test-password-123"},
    )
    assert response.status_code == 201
    data = response.json()
    return data["user"], {"Authorization": f"Bearer {data['access_token']}"}


def add_document(database, upload_root, collection, user_id, document_id):
    user_directory = upload_root / user_id
    user_directory.mkdir(parents=True, exist_ok=True)
    file_path = user_directory / f"{document_id}.txt"
    file_path.write_text("test document", encoding="utf-8")
    with database.get_connection() as connection:
        connection.execute(
            "INSERT INTO documents "
            "(id, user_id, filename, file_path, file_size, sha256, status, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, 'ready', 'test')",
            (
                document_id,
                user_id,
                file_path.name,
                str(file_path),
                file_path.stat().st_size,
                document_id,
            ),
        )
        connection.commit()
    collection.records[f"{document_id}:0"] = {
        "document_id": document_id,
        "user_id": user_id,
    }
    return file_path


def test_document_delete_is_owner_only_and_removes_file_and_chunks(deletion_app):
    client, _, database, upload_root, collection = deletion_app
    owner, owner_headers = register(client, "owner@example.com")
    other, other_headers = register(client, "other@example.com")
    document_id = "owner-document"
    file_path = add_document(database, upload_root, collection, owner["id"], document_id)
    collection.records["other-document:0"] = {
        "document_id": "other-document",
        "user_id": other["id"],
    }

    denied = client.delete(f"/api/documents/{document_id}", headers=other_headers)
    assert denied.status_code == 404
    assert file_path.exists()
    assert "owner-document:0" in collection.records

    deleted = client.delete(f"/api/documents/{document_id}", headers=owner_headers)
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": True, "document_id": document_id}
    assert not file_path.exists()
    assert "owner-document:0" not in collection.records
    with database.get_connection() as connection:
        assert connection.execute(
            "SELECT 1 FROM documents WHERE id = ?", (document_id,)
        ).fetchone() is None
    assert "other-document:0" in collection.records


def test_account_delete_removes_documents_chunks_history_and_account(
    deletion_app, monkeypatch
):
    client, _, database, upload_root, collection = deletion_app
    from ChatBot import chatbot

    monkeypatch.setattr(chatbot, "_ask_model", lambda prompt: "mocked answer")
    monkeypatch.setattr(
        chatbot,
        "get_rag_context_with_sources",
        lambda *args, **kwargs: ("retrieved context", []),
    )
    owner, owner_headers = register(client, "owner@example.com")
    other, other_headers = register(client, "other@example.com")
    owner_file = add_document(database, upload_root, collection, owner["id"], "owner-document")
    other_file = add_document(database, upload_root, collection, other["id"], "other-document")
    orphan_file = upload_root / owner["id"] / "orphan.txt"
    orphan_file.write_text("orphan", encoding="utf-8")
    collection.records["orphan-chunk:0"] = {
        "document_id": "orphan-chunk",
        "user_id": owner["id"],
    }
    collection.records["other-document:1"] = {
        "document_id": "other-document",
        "user_id": other["id"],
    }
    chat_response = client.post(
        "/chat",
        headers=owner_headers,
        json={"message": "question", "session_id": "owner-session"},
    )
    assert chat_response.status_code == 200
    with database.get_connection() as connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS chat_sessions ("
            "user_id TEXT NOT NULL, session_id TEXT NOT NULL, messages TEXT NOT NULL, "
            "PRIMARY KEY (user_id, session_id))"
        )
        connection.executemany(
            "INSERT INTO chat_sessions (user_id, session_id, messages) VALUES (?, ?, ?)",
            [
                (other["id"], "other-session", '["other history"]'),
            ],
        )
        connection.commit()

    response = client.delete("/api/auth/me", headers=owner_headers)
    assert response.status_code == 200
    assert response.json() == {"deleted": True}
    assert not owner_file.exists()
    assert not orphan_file.exists()
    assert not (upload_root / owner["id"]).exists()
    assert other_file.exists()
    assert client.get("/api/auth/me", headers=owner_headers).status_code == 401
    assert client.get("/api/auth/me", headers=other_headers).status_code == 200
    assert "owner-document:0" not in collection.records
    assert "orphan-chunk:0" not in collection.records
    assert "other-document:0" in collection.records
    assert "other-document:1" in collection.records
    with database.get_connection() as connection:
        assert connection.execute(
            "SELECT 1 FROM users WHERE id = ?", (owner["id"],)
        ).fetchone() is None
        assert connection.execute(
            "SELECT 1 FROM documents WHERE user_id = ?", (owner["id"],)
        ).fetchone() is None
        assert connection.execute(
            "SELECT 1 FROM chat_sessions WHERE user_id = ?", (owner["id"],)
        ).fetchone() is None
        assert connection.execute(
            "SELECT 1 FROM chat_sessions WHERE user_id = ?", (other["id"],)
        ).fetchone() is not None
