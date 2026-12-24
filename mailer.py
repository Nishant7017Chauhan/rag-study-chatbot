"""Transactional email delivery through Brevo."""

import logging
import os

import requests


BREVO_EMAIL_URL = "https://api.brevo.com/v3/smtp/email"
logger = logging.getLogger(__name__)


class MailError(Exception):
    """A safe, user-facing mail delivery error."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _recipient_domain(to_email: str) -> str:
    if "@" not in to_email:
        return "unknown"
    return to_email.rsplit("@", 1)[1] or "unknown"


def send_email(to_email: str, subject: str, html_content: str) -> None:
    """Send one transactional email using Brevo."""
    api_key = os.getenv("BREVO_API_KEY")
    app_environment = os.getenv("APP_ENV", "development").strip().lower()

    if not api_key:
        if app_environment != "production":
            # Avoid exposing addresses, content, links, or tokens in logs.
            logger.info(
                "Mail skipped for recipient domain=%s",
                _recipient_domain(to_email),
            )
            return
        raise MailError("BREVO_API_KEY is required in production.")

    mail_from = os.getenv("MAIL_FROM")
    if not mail_from:
        raise MailError("MAIL_FROM is required.")

    payload = {
        "sender": {
            "email": mail_from,
            "name": os.getenv("MAIL_FROM_NAME") or "RAG Chatbot",
        },
        "to": [{"email": to_email}],
        "subject": subject,
        "htmlContent": html_content,
    }

    try:
        response = requests.post(
            BREVO_EMAIL_URL,
            headers={"api-key": api_key},
            json=payload,
            timeout=15,
        )
    except requests.Timeout:
        raise MailError("Brevo request timed out.") from None
    except requests.RequestException:
        raise MailError("Brevo request failed.") from None

    if not 200 <= response.status_code < 300:
        raise MailError(
            f"Brevo request failed with status code {response.status_code}.",
            status_code=response.status_code,
        )
