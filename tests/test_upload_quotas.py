import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def quota_app(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTH_SECRET_KEY", "test-secret-key-" + "x" * 32)
    monkeypatch.setenv("APP_DATABASE_PATH", str(tmp_path / "app.sqlite3"))
    monkeypatch.setenv("ADMIN_EMAILS", "")

    from ChatBot import api, database, document_service

    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "app.sqlite3")
    upload_root = tmp_path / "user_documents"
    monkeypatch.setattr(document_service, "UPLOAD_DIRECTORY", upload_root)
    monkeypatch.setattr(document_service, "_process_document", lambda *args: None)
    database.initialize_database()

    with TestClient(api.app) as client:
        yield client, api, database, document_service, upload_root


def register(client, email):
    response = client.post(
        "/api/auth/register",
        json={"email": email, "password": "test-password-123"},
    )
    assert response.status_code == 201
    data = response.json()
    return data["user"], {"Authorization": f"Bearer {data['access_token']}"}


def upload(client, headers, filename, content):
    return client.post(
        "/api/documents/upload",
        headers=headers,
        files={"files": (filename, content, "text/plain")},
    )


def test_document_limit_is_per_user_and_duplicate_does_not_consume_quota(quota_app):
    client, api, database, document_service, _ = quota_app
    document_service.MAX_DOCS_PER_USER = 1
    api.MAX_DOCS_PER_USER = 1
    owner, owner_headers = register(client, "owner@example.com")
    other, other_headers = register(client, "other@example.com")

    limits = client.get("/api/documents/supported-types").json()
    assert limits["max_docs_per_user"] == 1
    assert limits["max_user_storage_mb"] == api.MAX_USER_STORAGE_MB

    first = upload(client, owner_headers, "first.txt", b"same content")
    assert first.status_code == 202

    duplicate = upload(client, owner_headers, "duplicate.txt", b"same content")
    assert duplicate.status_code == 202
    assert duplicate.json()["documents"][0]["duplicate"] is True

    limited = upload(client, owner_headers, "second.txt", b"different content")
    assert limited.status_code == 429
    assert "1-document limit" in limited.json()["detail"]

    other_first = upload(client, other_headers, "other.txt", b"other user's content")
    assert other_first.status_code == 202
    with database.get_connection() as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM documents WHERE user_id = ? AND file_path <> ''",
            (owner["id"],),
        ).fetchone()[0] == 1
        assert connection.execute(
            "SELECT COUNT(*) FROM documents WHERE user_id = ? AND file_path <> ''",
            (other["id"],),
        ).fetchone()[0] == 1


def test_storage_limit_uses_aggregate_file_bytes_and_preserves_existing_upload(quota_app):
    client, _, database, document_service, upload_root = quota_app
    document_service.MAX_DOCS_PER_USER = 10
    document_service.MAX_USER_STORAGE_MB = 1
    document_service.MAX_USER_STORAGE_BYTES = 1024 * 1024
    user, headers = register(client, "storage@example.com")

    first = upload(client, headers, "first.txt", b"a" * (600 * 1024))
    assert first.status_code == 202

    over_limit = upload(client, headers, "second.txt", b"b" * (500 * 1024))
    assert over_limit.status_code == 413
    assert "1 MB total storage limit" in over_limit.json()["detail"]
    with database.get_connection() as connection:
        rows = connection.execute(
            "SELECT filename, file_size FROM documents WHERE user_id = ? AND file_path <> ''",
            (user["id"],),
        ).fetchall()
    assert [(row["filename"], row["file_size"]) for row in rows] == [
        ("first.txt", 600 * 1024)
    ]
    assert len(list((upload_root / user["id"]).iterdir())) == 1


def test_batch_quota_rejection_rolls_back_all_new_files(quota_app):
    client, _, database, document_service, upload_root = quota_app
    document_service.MAX_DOCS_PER_USER = 1
    user, headers = register(client, "batch@example.com")

    response = client.post(
        "/api/documents/upload",
        headers=headers,
        files=[
            ("files", ("first.txt", b"first", "text/plain")),
            ("files", ("second.txt", b"second", "text/plain")),
        ],
    )

    assert response.status_code == 429
    with database.get_connection() as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM documents WHERE user_id = ? AND file_path <> ''",
            (user["id"],),
        ).fetchone()[0] == 0
    user_directory = upload_root / user["id"]
    assert not list(user_directory.iterdir())
