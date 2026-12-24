import logging
import hashlib
import re
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def verification_app(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTH_SECRET_KEY", "test-secret-key-" + "x" * 32)
    monkeypatch.setenv("APP_DATABASE_PATH", str(tmp_path / "app.sqlite3"))
    monkeypatch.setenv("APP_BASE_URL", "https://chat.example.com")

    from ChatBot import api, auth, database

    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "app.sqlite3")
    database.initialize_database()

    with TestClient(api.app) as client:
        yield client, api, auth, database


def verification_link(html_content):
    match = re.search(r'href="([^"]+)"', html_content)
    assert match
    return match.group(1)


def test_flag_off_preserves_register_and_login_behavior(verification_app, monkeypatch):
    client, api, _, _ = verification_app
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("REQUIRE_EMAIL_VERIFICATION", "false")
    monkeypatch.setattr(
        api.mailer,
        "send_email",
        lambda *args: pytest.fail("mail should not be sent"),
    )

    registered = client.post(
        "/api/auth/register",
        json={"email": "user@example.com", "password": "test-password-123"},
    )
    logged_in = client.post(
        "/api/auth/login",
        json={"email": "user@example.com", "password": "test-password-123"},
    )

    assert registered.status_code == 201
    assert "access_token" in registered.json()
    assert logged_in.status_code == 200
    assert "access_token" in logged_in.json()


def test_flag_on_register_sends_one_verification_mail(
    verification_app, monkeypatch
):
    client, api, _, database = verification_app
    monkeypatch.setenv("REQUIRE_EMAIL_VERIFICATION", "true")
    sent = []
    monkeypatch.setattr(api.mailer, "send_email", lambda *args: sent.append(args))

    response = client.post(
        "/api/auth/register",
        json={"email": "user@example.com", "password": "test-password-123"},
    )

    assert response.status_code == 201
    assert response.json()["message"] == "Check your email to verify your account"
    assert "access_token" not in response.json()
    assert len(sent) == 1
    assert sent[0][0] == "user@example.com"
    link = verification_link(sent[0][2])
    token = parse_qs(urlparse(link).query)["token"][0]
    assert token
    with database.get_connection() as connection:
        token_hash = connection.execute(
            "SELECT token_hash FROM email_verification_tokens"
        ).fetchone()["token_hash"]
    assert token_hash == hashlib.sha256(token.encode("utf-8")).hexdigest()


def test_unverified_login_blocks_only_correct_password(
    verification_app, monkeypatch
):
    client, api, _, database = verification_app
    monkeypatch.setenv("REQUIRE_EMAIL_VERIFICATION", "true")
    monkeypatch.setattr(api.mailer, "send_email", lambda *args: None)

    client.post(
        "/api/auth/register",
        json={"email": "user@example.com", "password": "test-password-123"},
    )
    correct = client.post(
        "/api/auth/login",
        json={"email": "user@example.com", "password": "test-password-123"},
    )
    wrong = client.post(
        "/api/auth/login",
        json={"email": "user@example.com", "password": "wrong-password"},
    )

    assert correct.status_code == 403
    assert correct.json()["detail"] == "Please verify your email"
    assert wrong.status_code == 401
    assert wrong.json()["detail"] == "Invalid email or password."

    with database.get_connection() as connection:
        user_id = connection.execute(
            "SELECT id FROM users WHERE email = ?", ("user@example.com",)
        ).fetchone()["id"]
    assert database.set_email_verified(user_id)
    logged_in = client.post(
        "/api/auth/login",
        json={"email": "user@example.com", "password": "test-password-123"},
    )
    assert logged_in.status_code == 200
    assert "access_token" in logged_in.json()


def test_mail_failure_keeps_user_and_returns_503(
    verification_app, monkeypatch
):
    client, api, auth, _ = verification_app
    monkeypatch.setenv("REQUIRE_EMAIL_VERIFICATION", "true")

    def fail_mail(*args):
        raise api.mailer.MailError("failed")

    monkeypatch.setattr(api.mailer, "send_email", fail_mail)
    response = client.post(
        "/api/auth/register",
        json={"email": "user@example.com", "password": "test-password-123"},
    )

    assert response.status_code == 503
    assert auth.authenticate_user("user@example.com", "test-password-123")


def test_raw_token_never_appears_in_logs(
    verification_app, monkeypatch, caplog
):
    client, api, _, _ = verification_app
    monkeypatch.setenv("REQUIRE_EMAIL_VERIFICATION", "true")
    sent = []
    monkeypatch.setattr(api.mailer, "send_email", lambda *args: sent.append(args))

    with caplog.at_level(logging.INFO, logger=api.__name__):
        client.post(
            "/api/auth/register",
            json={"email": "user@example.com", "password": "test-password-123"},
        )

    link = verification_link(sent[0][2])
    token = parse_qs(urlparse(link).query)["token"][0]
    assert token not in caplog.text
