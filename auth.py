"""Password and bearer-token helpers for per-user API access."""

import base64
from collections import deque
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

try:
    from ChatBot.database import get_connection
except ImportError:  # pragma: no cover
    from database import get_connection

TOKEN_LIFETIME_SECONDS = 12 * 60 * 60
PASSWORD_ITERATIONS = 310_000
MIN_PASSWORD_LENGTH = 8
AUTH_ATTEMPT_LIMIT = 5
AUTH_ATTEMPT_WINDOW_SECONDS = 60
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_bearer_scheme = HTTPBearer(auto_error=False)
_auth_attempts: dict[tuple[str, str], deque[float]] = {}
_auth_attempts_lock = threading.Lock()
_last_auth_attempt_cleanup = 0.0


def check_auth_rate_limit(request: Request, email: str) -> None:
    """Limit login and registration attempts by both peer IP and normalized email."""
    global _last_auth_attempt_cleanup
    client = request.client
    ip_address = client.host if client else "unknown"
    keys = (("ip", ip_address), ("email", email.strip().casefold()))
    now = time.monotonic()
    cutoff = now - AUTH_ATTEMPT_WINDOW_SECONDS

    with _auth_attempts_lock:
        if now - _last_auth_attempt_cleanup >= AUTH_ATTEMPT_WINDOW_SECONDS:
            for key, attempts in list(_auth_attempts.items()):
                while attempts and attempts[0] <= cutoff:
                    attempts.popleft()
                if not attempts:
                    del _auth_attempts[key]
            _last_auth_attempt_cleanup = now

        for key in keys:
            attempts = _auth_attempts.get(key)
            if attempts:
                while attempts and attempts[0] <= cutoff:
                    attempts.popleft()
                if not attempts:
                    _auth_attempts.pop(key, None)
                elif len(attempts) >= AUTH_ATTEMPT_LIMIT:
                    raise HTTPException(
                        status_code=429,
                        detail="Too many authentication attempts. Please try again in one minute.",
                    )

        for key in keys:
            _auth_attempts.setdefault(key, deque()).append(now)


def _secret_key() -> bytes:
    """Fail closed so account tokens are never signed with a predictable fallback."""
    secret = os.getenv("AUTH_SECRET_KEY")
    if not secret:
        env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
        if os.path.exists(env_path):
            with open(env_path, "r", encoding="utf-8") as env_file:
                for raw_line in env_file:
                    line = raw_line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        key, value = line.split("=", 1)
                        if key.strip() == "AUTH_SECRET_KEY":
                            secret = value.strip().strip('"').strip("'")
                            break
    if not secret or len(secret.encode("utf-8")) < 32:
        raise RuntimeError(
            "Set AUTH_SECRET_KEY to a random value of at least 32 characters in the environment or ChatBot/.env."
        )
    return secret.encode("utf-8")


def _encode_segment(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _decode_segment(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PASSWORD_ITERATIONS)
    return f"pbkdf2_sha256${PASSWORD_ITERATIONS}${_encode_segment(salt)}${_encode_segment(digest)}"


def verify_password(password: str, password_hash: str) -> bool:
    try:
        algorithm, iterations, salt_text, digest_text = password_hash.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        expected = _decode_segment(digest_text)
        actual = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), _decode_segment(salt_text), int(iterations)
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


# Match password-hash work for unknown emails to reduce timing-based enumeration.
_DUMMY_PASSWORD_HASH = hash_password(secrets.token_urlsafe(32))


def create_user(email: str, password: str) -> dict | None:
    """Reject weakly identified accounts before storing credentials."""
    _secret_key()
    normalized_email = email.strip().lower()
    if len(normalized_email) > 254 or not EMAIL_PATTERN.fullmatch(normalized_email):
        raise ValueError("Enter a valid email address.")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters long.")
    user = {
        "id": str(uuid.uuid4()),
        "email": normalized_email,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    password_hash = hash_password(password)
    try:
        with get_connection() as connection:
            connection.execute(
                "INSERT INTO users (id, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (user["id"], normalized_email, password_hash, user["created_at"]),
            )
            connection.commit()
    except sqlite3.IntegrityError as exc:
        if "UNIQUE constraint failed: users.email" in str(exc):
            return None
        raise
    return user


def authenticate_user(email: str, password: str) -> dict | None:
    """Compare password hashes without exposing whether an email is registered."""
    with get_connection() as connection:
        user = connection.execute(
            "SELECT id, email, password_hash FROM users WHERE email = ? COLLATE NOCASE",
            (email.strip(),),
        ).fetchone()
    if user is None:
        verify_password(password, _DUMMY_PASSWORD_HASH)
        return None
    if not verify_password(password, user["password_hash"]):
        return None
    return {"id": user["id"], "email": user["email"]}


def create_access_token(user_id: str) -> str:
    """Issue a short-lived signed token without requiring server-side sessions."""
    now = int(time.time())
    header = _encode_segment(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    payload = _encode_segment(
        json.dumps(
            {"sub": user_id, "iat": now, "exp": now + TOKEN_LIFETIME_SECONDS},
            separators=(",", ":"),
        ).encode()
    )
    message = f"{header}.{payload}".encode("ascii")
    signature = _encode_segment(hmac.new(_secret_key(), message, hashlib.sha256).digest())
    return f"{header}.{payload}.{signature}"


def _user_from_token(token: str) -> dict:
    """Resolve token subjects from SQLite so deleted accounts lose access immediately."""
    try:
        header_text, payload_text, signature_text = token.split(".")
        header = json.loads(_decode_segment(header_text))
        payload = json.loads(_decode_segment(payload_text))
        if header != {"alg": "HS256", "typ": "JWT"}:
            raise ValueError("Unsupported token algorithm.")
        message = f"{header_text}.{payload_text}".encode("ascii")
        expected = hmac.new(_secret_key(), message, hashlib.sha256).digest()
        if not hmac.compare_digest(expected, _decode_segment(signature_text)):
            raise ValueError("Invalid token signature.")
        if int(payload["exp"]) <= int(time.time()) or not isinstance(payload["sub"], str):
            raise ValueError("Expired or invalid token.")
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired access token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    with get_connection() as connection:
        user = connection.execute(
            "SELECT id, email FROM users WHERE id = ?", (payload["sub"],)
        ).fetchone()
    if user is None:
        raise HTTPException(status_code=401, detail="Account not found.")
    return {"id": user["id"], "email": user["email"]}


def get_optional_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> dict | None:
    """Allow existing public chat usage while validating supplied bearer credentials."""
    authorization = request.headers.get("authorization")
    if authorization is None:
        return None
    # Keep malformed supplied headers at 401 while anonymous chat remains allowed.
    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Use a valid Bearer access token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return _user_from_token(credentials.credentials)


def get_current_user(user: dict | None = Depends(get_optional_current_user)) -> dict:
    """Require an account identity wherever document data is accessed."""
    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Sign in to access documents.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user
