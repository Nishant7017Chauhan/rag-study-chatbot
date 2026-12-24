from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTH_SECRET_KEY", "test-secret-key-" + "x" * 32)
    monkeypatch.setenv("APP_DATABASE_PATH", str(tmp_path / "app.sqlite3"))
    monkeypatch.setenv("ADMIN_EMAILS", "")

    from ChatBot import api, database

    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "app.sqlite3")
    database.initialize_database()

    with TestClient(api.app) as test_client:
        yield test_client, api


def register(client, email):
    response = client.post(
        "/api/auth/register",
        json={"email": email, "password": "test-password-123"},
    )
    assert response.status_code == 201
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def test_admin_emails_load_from_dotenv(api_client, monkeypatch, tmp_path):
    _, api = api_client
    monkeypatch.delenv("ADMIN_EMAILS")
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        'ADMIN_EMAILS="Admin@example.com, ops@example.com"\n',
        encoding="utf-8",
    )

    assert api._load_admin_emails(dotenv_path) == {
        "admin@example.com",
        "ops@example.com",
    }


def test_ingest_openapi_advertises_bearer_auth(api_client):
    _, api = api_client
    schema = api.app.openapi()
    bearer_schemes = {
        name
        for name, scheme in schema.get("components", {}).get("securitySchemes", {}).items()
        if scheme.get("type") == "http" and scheme.get("scheme") == "bearer"
    }

    assert bearer_schemes
    requirements = schema["paths"]["/ingest"]["post"].get("security", [])
    assert any(bearer_schemes.intersection(requirement) for requirement in requirements)


def test_ingest_requires_admin_and_runs_for_admin(api_client, monkeypatch):
    client, api = api_client
    monkeypatch.setattr(api, "_admin_emails", {"admin@example.com"})
    build_index = Mock(return_value=["chunk"])
    monkeypatch.setattr(api, "build_index", build_index)

    assert client.post("/ingest").status_code == 401

    non_admin = register(client, "user@example.com")
    assert client.post("/ingest", headers=non_admin).status_code == 403
    build_index.assert_not_called()

    admin = register(client, "admin@example.com")
    response = client.post("/ingest", headers=admin)
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "chunks_indexed": 1}
    build_index.assert_called_once_with(force=True)


def test_ingest_requires_verified_admin(api_client, monkeypatch):
    client, api = api_client
    from ChatBot import auth, database

    monkeypatch.setattr(api, "_admin_emails", {"admin@example.com"})
    build_index = Mock(return_value=["chunk"])
    monkeypatch.setattr(api, "build_index", build_index)
    user = auth.create_user("admin@example.com", "test-password-123")
    headers = {
        "Authorization": f"Bearer {auth.create_access_token(user['id'])}"
    }

    assert client.post("/ingest", headers=headers).status_code == 403
    build_index.assert_not_called()

    assert database.set_email_verified(user["id"])
    response = client.post("/ingest", headers=headers)
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "chunks_indexed": 1}
    build_index.assert_called_once_with(force=True)


def test_ingest_rejects_an_overlapping_run(api_client, monkeypatch):
    client, api = api_client
    monkeypatch.setattr(api, "_admin_emails", {"admin@example.com"})
    build_index = Mock()
    monkeypatch.setattr(api, "build_index", build_index)
    admin = register(client, "admin@example.com")

    assert api._ingest_lock.acquire(blocking=False)
    try:
        response = client.post("/ingest", headers=admin)
    finally:
        api._ingest_lock.release()

    assert response.status_code == 409
    assert response.json()["detail"] == "Ingest is already running."
    build_index.assert_not_called()


def test_ingest_releases_lock_after_failure(api_client, monkeypatch):
    client, api = api_client
    monkeypatch.setattr(api, "_admin_emails", {"admin@example.com"})
    monkeypatch.setattr(api, "build_index", Mock(side_effect=RuntimeError("index failed")))
    admin = register(client, "admin@example.com")

    response = client.post("/ingest", headers=admin)
    assert response.status_code == 500
    assert api._ingest_lock.acquire(blocking=False)
    api._ingest_lock.release()
