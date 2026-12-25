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


def test_valid_token_verifies_once_then_login_works(
    verification_app, monkeypatch, caplog
):
    client, api, _, _ = verification_app
    monkeypatch.setenv("REQUIRE_EMAIL_VERIFICATION", "true")
    sent = []
    monkeypatch.setattr(api.mailer, "send_email", lambda *args: sent.append(args))

    client.post(
        "/api/auth/register",
        json={"email": "user@example.com", "password": "test-password-123"},
    )
    link = verification_link(sent[0][2])
    token = parse_qs(urlparse(link).query)["token"][0]

    with caplog.at_level(logging.INFO, logger=api.__name__):
        verified = client.get(link, follow_redirects=False)
        reused = client.get(link, follow_redirects=False)

    assert verified.status_code == 303
    assert verified.headers["location"] == "/?verify=success"
    assert reused.status_code == 303
    assert reused.headers["location"] == "/?verify=invalid"
    assert token not in caplog.text

    logged_in = client.post(
        "/api/auth/login",
        json={"email": "user@example.com", "password": "test-password-123"},
    )
    assert logged_in.status_code == 200
    assert "access_token" in logged_in.json()


def test_expired_and_unknown_tokens_redirect_to_invalid(
    verification_app, monkeypatch
):
    client, api, _, database = verification_app
    monkeypatch.setenv("REQUIRE_EMAIL_VERIFICATION", "true")
    sent = []
    monkeypatch.setattr(api.mailer, "send_email", lambda *args: sent.append(args))

    client.post(
        "/api/auth/register",
        json={"email": "user@example.com", "password": "test-password-123"},
    )
    link = verification_link(sent[0][2])
    token = parse_qs(urlparse(link).query)["token"][0]
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    with database.get_connection() as connection:
        connection.execute(
            "UPDATE email_verification_tokens SET expires_at = ? "
            "WHERE token_hash = ?",
            ("2000-01-01T00:00:00+00:00", token_hash),
        )
        connection.commit()

    expired = client.get(link, follow_redirects=False)
    unknown = client.get(
        "/api/auth/verify?token=unknown-token",
        follow_redirects=False,
    )

    assert expired.status_code == 303
    assert expired.headers["location"] == "/?verify=invalid"
    assert unknown.status_code == 303
    assert unknown.headers["location"] == "/?verify=invalid"


def test_resend_sends_one_mail_and_invalidates_old_token(
    verification_app, monkeypatch
):
    client, api, _, _ = verification_app
    monkeypatch.setenv("REQUIRE_EMAIL_VERIFICATION", "true")
    sent = []
    monkeypatch.setattr(api.mailer, "send_email", lambda *args: sent.append(args))

    client.post(
        "/api/auth/register",
        json={"email": "user@example.com", "password": "test-password-123"},
    )
    old_link = verification_link(sent[0][2])

    existing = client.post(
        "/api/auth/resend-verification",
        json={"email": "user@example.com"},
    )
    unknown = client.post(
        "/api/auth/resend-verification",
        json={"email": "unknown@example.com"},
    )

    assert existing.status_code == unknown.status_code == 200
    assert existing.json() == unknown.json()
    assert len(sent) == 2
    new_link = verification_link(sent[1][2])

    old = client.get(old_link, follow_redirects=False)
    new = client.get(new_link, follow_redirects=False)
    assert old.status_code == 303
    assert old.headers["location"] == "/?verify=invalid"
    assert new.status_code == 303
    assert new.headers["location"] == "/?verify=success"


def test_resend_noops_for_verified_unknown_and_flag_off(
    verification_app, monkeypatch
):
    client, api, _, _ = verification_app
    monkeypatch.setenv("REQUIRE_EMAIL_VERIFICATION", "true")
    sent = []
    monkeypatch.setattr(api.mailer, "send_email", lambda *args: sent.append(args))

    client.post(
        "/api/auth/register",
        json={"email": "verified@example.com", "password": "test-password-123"},
    )
    verified_link = verification_link(sent[0][2])
    client.get(verified_link, follow_redirects=False)
    sent.clear()

    verified = client.post(
        "/api/auth/resend-verification",
        json={"email": "verified@example.com"},
    )
    unknown = client.post(
        "/api/auth/resend-verification",
        json={"email": "unknown@example.com"},
    )
    assert verified.status_code == unknown.status_code == 200
    assert verified.json() == unknown.json()
    assert sent == []

    monkeypatch.setenv("REQUIRE_EMAIL_VERIFICATION", "false")
    client.post(
        "/api/auth/register",
        json={"email": "flag-off@example.com", "password": "test-password-123"},
    )
    flag_off = client.post(
        "/api/auth/resend-verification",
        json={"email": "flag-off@example.com"},
    )
    assert flag_off.status_code == 200
    assert flag_off.json() == verified.json()
    assert sent == []


def test_resend_is_rate_limited_by_ip_and_email(verification_app, monkeypatch):
    client, api, auth, _ = verification_app
    monkeypatch.setenv("REQUIRE_EMAIL_VERIFICATION", "true")
    monkeypatch.setattr(api.mailer, "send_email", lambda *args: None)

    auth._auth_attempts.clear()
    auth._last_auth_attempt_cleanup = 0.0
    for index in range(5):
        response = client.post(
            "/api/auth/resend-verification",
            json={"email": f"ip-{index}@example.com"},
        )
        assert response.status_code == 200
    blocked_by_ip = client.post(
        "/api/auth/resend-verification",
        json={"email": "another@example.com"},
    )
    assert blocked_by_ip.status_code == 429

    auth._auth_attempts.clear()
    auth._last_auth_attempt_cleanup = 0.0
    email = "shared@example.com"
    for index in range(5):
        remote_address = (f"198.51.100.{index + 1}", 12345)
        with TestClient(api.app, client=remote_address) as remote_client:
            response = remote_client.post(
                "/api/auth/resend-verification",
                json={"email": email},
            )
        assert response.status_code == 200

    with TestClient(api.app, client=("198.51.100.20", 12345)) as remote_client:
        blocked_by_email = remote_client.post(
            "/api/auth/resend-verification",
            json={"email": email},
        )
    assert blocked_by_email.status_code == 429


def test_resend_mail_failure_is_generic_and_does_not_log_token(
    verification_app, monkeypatch, caplog
):
    client, api, _, _ = verification_app
    monkeypatch.setenv("REQUIRE_EMAIL_VERIFICATION", "true")
    monkeypatch.setattr(api.mailer, "send_email", lambda *args: None)
    client.post(
        "/api/auth/register",
        json={"email": "user@example.com", "password": "test-password-123"},
    )

    captured = {}

    def fail_mail(*args):
        captured["html"] = args[2]
        raise api.mailer.MailError("failed")

    monkeypatch.setattr(api.mailer, "send_email", fail_mail)
    with caplog.at_level(logging.INFO, logger=api.__name__):
        response = client.post(
            "/api/auth/resend-verification",
            json={"email": "user@example.com"},
        )

    token = parse_qs(
        urlparse(verification_link(captured["html"])).query
    )["token"][0]
    assert response.status_code == 200
    assert response.json() == {
        "message": "If this email needs verification, a new mail has been sent"
    }
    assert token not in caplog.text
