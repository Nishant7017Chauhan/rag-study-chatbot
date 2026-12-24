import logging

import pytest
import requests

class FakeResponse:
    def __init__(self, status_code, body=""):
        self.status_code = status_code
        self.body = body


@pytest.fixture
def mailer():
    from ChatBot import mailer

    return mailer


def test_success_sends_brevo_request(monkeypatch, mailer):
    captured = {}

    def fake_post(url, **kwargs):
        captured.update({"url": url, **kwargs})
        return FakeResponse(202)

    monkeypatch.setenv("BREVO_API_KEY", "test-api-key")
    monkeypatch.setenv("MAIL_FROM", "sender@example.com")
    monkeypatch.setenv("MAIL_FROM_NAME", "Test Sender")
    monkeypatch.setattr(mailer.requests, "post", fake_post)

    mailer.send_email("recipient@example.net", "Subject", "<p>Body</p>")

    assert captured["url"] == "https://api.brevo.com/v3/smtp/email"
    assert captured["headers"] == {"api-key": "test-api-key"}
    assert captured["json"] == {
        "sender": {"email": "sender@example.com", "name": "Test Sender"},
        "to": [{"email": "recipient@example.net"}],
        "subject": "Subject",
        "htmlContent": "<p>Body</p>",
    }
    assert captured["timeout"] == 15


def test_development_fallback_does_not_call_network(monkeypatch, caplog, mailer):
    def fail_post(*args, **kwargs):
        pytest.fail("network should not be called")

    monkeypatch.delenv("BREVO_API_KEY", raising=False)
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setattr(mailer.requests, "post", fail_post)

    with caplog.at_level(logging.INFO, logger=mailer.__name__):
        mailer.send_email("person@example.com", "Secret subject", "<p>Secret body</p>")

    assert "example.com" in caplog.text
    assert "person@example.com" not in caplog.text
    assert "Secret subject" not in caplog.text
    assert "Secret body" not in caplog.text


def test_production_missing_key_raises_mail_error(monkeypatch, mailer):
    monkeypatch.delenv("BREVO_API_KEY", raising=False)
    monkeypatch.setenv("APP_ENV", "production")

    with pytest.raises(mailer.MailError, match="BREVO_API_KEY"):
        mailer.send_email("recipient@example.com", "Subject", "<p>Body</p>")


def test_production_missing_mail_from_raises_mail_error(monkeypatch, mailer):
    monkeypatch.setenv("BREVO_API_KEY", "test-api-key")
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.delenv("MAIL_FROM", raising=False)

    with pytest.raises(mailer.MailError, match="MAIL_FROM"):
        mailer.send_email("recipient@example.com", "Subject", "<p>Body</p>")


def test_http_401_raises_mail_error_without_key_or_body(monkeypatch, mailer):
    key = "test-api-key"

    def fake_post(*args, **kwargs):
        return FakeResponse(401, body=key)

    monkeypatch.setenv("BREVO_API_KEY", key)
    monkeypatch.setenv("MAIL_FROM", "sender@example.com")
    monkeypatch.setattr(mailer.requests, "post", fake_post)

    with pytest.raises(mailer.MailError) as caught:
        mailer.send_email("recipient@example.com", "Subject", "<p>Body</p>")

    assert caught.value.status_code == 401
    assert key not in str(caught.value)
    assert "body" not in str(caught.value).lower()


def test_timeout_raises_mail_error_without_key(monkeypatch, mailer):
    key = "test-api-key"

    def fake_post(*args, **kwargs):
        raise requests.Timeout(key)

    monkeypatch.setenv("BREVO_API_KEY", key)
    monkeypatch.setenv("MAIL_FROM", "sender@example.com")
    monkeypatch.setattr(mailer.requests, "post", fake_post)

    with pytest.raises(mailer.MailError) as caught:
        mailer.send_email("recipient@example.com", "Subject", "<p>Body</p>")

    assert key not in str(caught.value)


def test_api_key_never_appears_in_log_output(monkeypatch, caplog, mailer):
    key = "test-api-key"

    def fake_post(*args, **kwargs):
        return FakeResponse(200)

    monkeypatch.setenv("BREVO_API_KEY", key)
    monkeypatch.setenv("MAIL_FROM", "sender@example.com")
    monkeypatch.setattr(mailer.requests, "post", fake_post)

    with caplog.at_level(logging.INFO, logger=mailer.__name__):
        mailer.send_email("recipient@example.com", "Subject", "<p>Body</p>")

    assert key not in caplog.text
