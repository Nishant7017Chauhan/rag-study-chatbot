import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Keep test accounts separate from the developer's local SQLite database.
    monkeypatch.setenv("AUTH_SECRET_KEY", "test-secret-key-" + "x" * 32)
    monkeypatch.setenv("APP_DATABASE_PATH", str(tmp_path / "app.sqlite3"))
    monkeypatch.setenv("ADMIN_EMAILS", "")

    from ChatBot import api, database

    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "app.sqlite3")
    database.initialize_database()

    def fake_chat_once(
        message, history, user_id, return_sources=False, return_citations=False
    ):
        updated_history = [*history, f"User: {message}", "Assistant: test reply"]
        if return_citations:
            return (
                "test reply",
                updated_history,
                ["sample.pdf, page 2"],
                [{"filename": "sample.pdf", "page_number": 2, "slide_number": None}],
            )
        if return_sources:
            return "test reply", updated_history, []
        return "test reply", updated_history

    monkeypatch.setattr(api, "chat_once", fake_chat_once)
    with TestClient(api.app) as test_client:
        yield test_client


def register(client, email):
    response = client.post(
        "/api/auth/register",
        json={"email": email, "password": "test-password-123"},
    )
    assert response.status_code == 201
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def test_history_routes_require_authentication(client):
    protected_routes = (
        ("GET", "/history"),
        ("GET", "/history/private-session"),
        ("DELETE", "/history"),
        ("DELETE", "/history/private-session"),
        ("DELETE", "/chat/private-session"),
    )
    for method, path in protected_routes:
        response = client.request(method, path)
        assert response.status_code == 401


def test_user_cannot_read_or_delete_another_users_session(client):
    owner_headers = register(client, "owner@example.com")
    other_headers = register(client, "other@example.com")
    session_id = "private-session"

    response = client.post(
        "/chat",
        headers=owner_headers,
        json={"message": "private message", "session_id": session_id},
    )
    assert response.status_code == 200
    assert response.json()["citations"] == [
        {"filename": "sample.pdf", "page_number": 2, "slide_number": None}
    ]

    assert client.get("/history", headers=other_headers).json() == []
    assert client.get(
        f"/history/{session_id}", headers=other_headers
    ).status_code == 404

    deleted = client.delete(f"/history/{session_id}", headers=other_headers)
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is False

    cleared = client.delete(f"/chat/{session_id}", headers=other_headers)
    assert cleared.status_code == 200
    assert cleared.json()["cleared"] is False

    owner_history = client.get(
        f"/history/{session_id}", headers=owner_headers
    )
    assert owner_history.status_code == 200
    assert owner_history.json()["messages"] == [
        "User: private message",
        "Assistant: test reply",
    ]
