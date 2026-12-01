import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def auth_app(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTH_SECRET_KEY", "test-secret-key-" + "x" * 32)
    monkeypatch.setenv("APP_DATABASE_PATH", str(tmp_path / "app.sqlite3"))

    from ChatBot import api, auth, database

    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "app.sqlite3")
    database.initialize_database()

    with TestClient(api.app) as client:
        yield client, api, auth


def test_registration_enforces_minimum_password_length(auth_app):
    client, _, auth = auth_app
    response = client.post(
        "/api/auth/register",
        json={"email": "short@example.com", "password": "short7"},
    )
    assert response.status_code == 422
    with pytest.raises(ValueError, match="at least 8 characters"):
        auth.create_user("short@example.com", "short7")


def test_failed_login_error_is_generic_for_known_and_unknown_email(auth_app):
    client, _, _ = auth_app
    registered = client.post(
        "/api/auth/register",
        json={"email": "known@example.com", "password": "correct-password"},
    )
    assert registered.status_code == 201

    known_email = client.post(
        "/api/auth/login",
        json={"email": "known@example.com", "password": "incorrect-password"},
    )
    unknown_email = client.post(
        "/api/auth/login",
        json={"email": "unknown@example.com", "password": "incorrect-password"},
    )

    assert known_email.status_code == unknown_email.status_code == 401
    assert known_email.json()["detail"] == unknown_email.json()["detail"]
    assert known_email.json()["detail"] == "Invalid email or password."


def test_login_rate_limit_applies_to_ip_and_email(auth_app):
    client, api, auth = auth_app
    for index in range(5):
        response = client.post(
            "/api/auth/login",
            json={
                "email": f"ip-{index}@example.com",
                "password": "incorrect-password",
            },
        )
        assert response.status_code == 401

    blocked_by_ip = client.post(
        "/api/auth/login",
        json={"email": "another@example.com", "password": "incorrect-password"},
    )
    assert blocked_by_ip.status_code == 429

    auth._auth_attempts.clear()
    auth._last_auth_attempt_cleanup = 0.0
    email = "shared@example.com"
    for index in range(5):
        remote_address = (f"198.51.100.{index + 1}", 12345)
        with TestClient(api.app, client=remote_address) as remote_client:
            response = remote_client.post(
                "/api/auth/login",
                json={"email": email, "password": "incorrect-password"},
            )
        assert response.status_code == 401

    with TestClient(api.app, client=("198.51.100.20", 12345)) as remote_client:
        blocked_by_email = remote_client.post(
            "/api/auth/login",
            json={"email": email, "password": "incorrect-password"},
        )
    assert blocked_by_email.status_code == 429


def test_registration_rate_limit_blocks_sixth_attempt(auth_app):
    client, _, _ = auth_app
    for index in range(5):
        response = client.post(
            "/api/auth/register",
            json={"email": f"invalid-{index}", "password": "valid-password"},
        )
        assert response.status_code == 422

    blocked = client.post(
        "/api/auth/register",
        json={"email": "invalid-final", "password": "valid-password"},
    )
    assert blocked.status_code == 429
    assert "Too many authentication attempts" in blocked.json()["detail"]
