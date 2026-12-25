"""
FastAPI backend for the chatbot.

Run from the project root:
    python -m uvicorn ChatBot.api:app --reload

Or run from inside the ChatBot folder:
    python -m uvicorn api:app --reload --app-dir .

Interactive docs:
    http://127.0.0.1:8000
"""

import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

try:
    from ChatBot.auth import (
        authenticate_user,
        check_auth_rate_limit,
        create_access_token,
        create_user,
        get_current_user,
        get_optional_current_user,
        MIN_PASSWORD_LENGTH,
    )
    from ChatBot.chatbot import AllModelsFailedError, chat_once
    from ChatBot.database import (
        initialize_database,
        get_user_sessions,
        get_session,
        save_session,
        delete_session,
        delete_all_sessions,
        delete_user_account,
        consume_verification_token,
        create_verification_token,
        get_user_by_email,
        is_email_verified,
        set_email_verified,
    )
    from ChatBot import mailer
    from ChatBot.document_service import (
        ALLOWED_EXTENSIONS,
        MAX_DOCS_PER_USER,
        MAX_UPLOAD_SIZE_MB,
        MAX_USER_STORAGE_MB,
        OCR_ENABLED,
        list_user_documents,
        delete_user_document,
        delete_all_user_documents,
        cleanup_orphaned_uploads,
        upload_documents,
    )
    from ChatBot.knowledge_base import build_index
except ImportError:
    from auth import (
        authenticate_user,
        check_auth_rate_limit,
        create_access_token,
        create_user,
        get_current_user,
        get_optional_current_user,
        MIN_PASSWORD_LENGTH,
    )
    from chatbot import AllModelsFailedError, chat_once
    from database import (
        initialize_database,
        get_user_sessions,
        get_session,
        save_session,
        delete_session,
        delete_all_sessions,
        delete_user_account,
        consume_verification_token,
        create_verification_token,
        get_user_by_email,
        is_email_verified,
        set_email_verified,
    )
    import mailer
    from document_service import (
        ALLOWED_EXTENSIONS,
        MAX_DOCS_PER_USER,
        MAX_UPLOAD_SIZE_MB,
        MAX_USER_STORAGE_MB,
        OCR_ENABLED,
        list_user_documents,
        delete_user_document,
        delete_all_user_documents,
        cleanup_orphaned_uploads,
        upload_documents,
    )
    from knowledge_base import build_index


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    cleanup_orphaned_uploads()
    yield


app = FastAPI(
    title="Gemini Chatbot API",
    description="Backend API for the RAG chatbot",
    version="1.0.0",
    lifespan=lifespan,
)
_app_environment = os.getenv("APP_ENV", "development").strip().lower()


def _load_admin_emails(dotenv_path: Path | None = None) -> set[str]:
    configured_emails = os.getenv("ADMIN_EMAILS")
    if configured_emails is None:
        # Like auth settings, .env is not automatically loaded into the process.
        env_path = dotenv_path or Path(__file__).with_name(".env")
        if env_path.exists():
            with env_path.open("r", encoding="utf-8") as env_file:
                for raw_line in env_file:
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, value = line.split("=", 1)
                    if key.strip() == "ADMIN_EMAILS":
                        configured_emails = value.strip().strip('"').strip("'")
                        break
    return {
        email.strip().casefold()
        for email in (configured_emails or "").split(",")
        if email.strip()
    }


_admin_emails = _load_admin_emails()
_ingest_lock = threading.Lock()
logger = logging.getLogger(__name__)
FRIENDLY_CHAT_ERROR = (
    "The assistant is busy right now. Please try again in a moment."
)
GENERIC_CHAT_ERROR = "Something went wrong. Please try again."


def _require_email_verification() -> bool:
    """Read the verification flag at call time so tests and runtime can change it."""
    configured = os.getenv("REQUIRE_EMAIL_VERIFICATION")
    if configured is not None:
        value = configured.strip().lower()
        if value in {"1", "true", "yes", "on"}:
            return True
        if value in {"0", "false", "no", "off"}:
            return False
        raise RuntimeError("REQUIRE_EMAIL_VERIFICATION must be true or false.")
    return os.getenv("APP_ENV", "development").strip().lower() == "production"


@app.middleware("http")
async def disable_development_caching(request, call_next):
    """Prevent browser asset caches from masking local UI changes during development."""
    response = await call_next(request)
    if _app_environment == "development":
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


app.mount("/static", StaticFiles(directory=os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")), name="static")

_history_path = Path(os.path.dirname(os.path.abspath(__file__))) / "data" / "history.json"


def _load_sessions() -> dict[str, list[str]]:
    if not _history_path.exists():
        return {}
    try:
        data = json.loads(_history_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_sessions() -> None:
    _history_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = _history_path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(_sessions, indent=2), encoding="utf-8")
    temporary_path.replace(_history_path)


_sessions: dict[str, list[str]] = {}  # Deprecated: only used for migration/legacy
_frontend_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "index.html")
initialize_database()


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User message")
    session_id: str = Field(
        default="default",
        description="Conversation id to keep chat history across requests",
    )


class ChatCitation(BaseModel):
    filename: str
    page_number: int | None = None
    slide_number: int | None = None


class ChatResponse(BaseModel):
    reply: str
    sources: list[str]
    citations: list[ChatCitation] = Field(default_factory=list)
    session_id: str
    history_length: int


class HistoryResponse(BaseModel):
    session_id: str
    messages: list[str]
    message_count: int


class AuthRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=MIN_PASSWORD_LENGTH, max_length=128)


class EmailRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)


def _send_verification_email(user: dict) -> None:
    """Create a fresh token and build the same verification mail used by register."""
    raw_token = create_verification_token(user["id"])
    app_base_url = os.getenv("APP_BASE_URL", "").rstrip("/")
    verify_link = f"{app_base_url}/api/auth/verify?token={raw_token}"
    mailer.send_email(
        user["email"],
        "Verify your RAG Chatbot account",
        f'<p>Verify your account: <a href="{verify_link}">Verify email</a></p>',
    )


@app.get("/")
def root():
    return FileResponse(_frontend_path)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/auth/register", status_code=201)
def register(request: Request, auth_request: AuthRequest):
    """Create an account before issuing credentials for private document storage."""
    check_auth_rate_limit(request, auth_request.email)
    try:
        user = create_user(auth_request.email, auth_request.password)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if user is None:
        raise HTTPException(status_code=409, detail="An account with that email already exists.")

    if not _require_email_verification():
        set_email_verified(user["id"], verified=True)
        try:
            token = create_access_token(user["id"])
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"access_token": token, "token_type": "bearer", "user": user}

    try:
        _send_verification_email(user)
    except mailer.MailError as exc:
        logger.error(
            "Verification email failed error_type=%s",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail="Unable to send verification email. Please try again.",
        ) from exc

    return {
        "message": "Check your email to verify your account",
        "user": user,
    }


@app.get("/api/auth/verify")
def verify_email(token: str | None = None):
    """Consume a verification token without revealing why it was rejected."""
    if token and consume_verification_token(token):
        return RedirectResponse(url="/?verify=success", status_code=303)
    return RedirectResponse(url="/?verify=invalid", status_code=303)


@app.post("/api/auth/resend-verification")
def resend_verification(request: Request, email_request: EmailRequest):
    """Send a fresh verification mail only to an unverified account."""
    check_auth_rate_limit(request, email_request.email)
    generic_response = {
        "message": "If this email needs verification, a new mail has been sent"
    }

    if not _require_email_verification():
        return generic_response

    user = get_user_by_email(email_request.email)
    if user is None or is_email_verified(user["id"]):
        return generic_response

    try:
        _send_verification_email(user)
    except mailer.MailError as exc:
        logger.error(
            "Verification resend failed error_type=%s",
            type(exc).__name__,
        )
    return generic_response


@app.post("/api/auth/login")
def login(request: Request, auth_request: AuthRequest):
    """Exchange a verified password for a short-lived bearer token."""
    check_auth_rate_limit(request, auth_request.email)
    user = authenticate_user(auth_request.email, auth_request.password)
    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if _require_email_verification() and not is_email_verified(user["id"]):
        raise HTTPException(status_code=403, detail="Please verify your email")
    try:
        token = create_access_token(user["id"])
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"access_token": token, "token_type": "bearer", "user": user}


@app.get("/api/auth/me")
def current_user(user: dict = Depends(get_current_user)):
    """Let the browser restore an account session after reload."""
    return user


@app.delete("/api/auth/me")
def delete_my_account(user: dict = Depends(get_current_user)):
    """Delete the signed-in account and its documents, chunks, and chat history."""
    delete_all_user_documents(user["id"])
    if not delete_user_account(user["id"]):
        raise HTTPException(status_code=404, detail="Account not found.")
    return {"deleted": True}


@app.post("/api/documents/upload", status_code=202)
async def upload_user_documents(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    user: dict = Depends(get_current_user),
):
    """Accept files quickly while scheduling extraction and embedding in the background."""
    result = await upload_documents(files, user["id"], background_tasks)
    if result["status_code"] != 202:
        return JSONResponse(
            status_code=result["status_code"],
            content={"detail": result["detail"], "documents": result["documents"]},
        )
    return {"documents": result["documents"]}


@app.get("/api/documents")
def get_user_documents(user: dict = Depends(get_current_user)):
    """Expose only the signed-in account's upload metadata and processing state."""
    return list_user_documents(user["id"])


@app.delete("/api/documents/{document_id}")
def delete_user_document_route(document_id: str, user: dict = Depends(get_current_user)):
    """Delete one document only when it belongs to the signed-in account."""
    if not delete_user_document(user["id"], document_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted": True, "document_id": document_id}


@app.get("/api/documents/supported-types")
def get_supported_document_types():
    """Keep the file picker, client validation, and API on one extension list."""
    extensions = sorted(ALLOWED_EXTENSIONS)
    return {
        "extensions": extensions,
        "accept": ",".join(extensions),
        "labels": [extension[1:].upper() for extension in extensions],
        "max_size_mb": MAX_UPLOAD_SIZE_MB,
        "max_docs_per_user": MAX_DOCS_PER_USER,
        "max_user_storage_mb": MAX_USER_STORAGE_MB,
        "ocr_enabled": OCR_ENABLED,
    }


@app.post("/ingest")
def ingest(user: dict = Depends(get_current_user)):
    """Scan KNOWLEDGE_DIR and rebuild the persistent vector collection."""
    if (
        not is_email_verified(user["id"])
        or user["email"].strip().casefold() not in _admin_emails
    ):
        raise HTTPException(status_code=403, detail="Admin access required.")
    # Reject overlapping work instead of tying up request threads while waiting.
    if not _ingest_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Ingest is already running.")
    try:
        try:
            chunks = build_index(force=True)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {"status": "ok", "chunks_indexed": len(chunks)}
    finally:
        _ingest_lock.release()



@app.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    user: dict | None = Depends(get_optional_current_user),
):
    """Preserve public chat behavior while adding private retrieval for signed-in users."""
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="message cannot be empty")

    try:
        # Anonymous chat: do not persist history
        if user is None:
            history = []
            reply, updated_history, sources, citations = chat_once(
                message, history, user_id=None, return_citations=True
            )
            return ChatResponse(
                reply=reply,
                sources=sources,
                citations=citations,
                session_id=request.session_id,
                history_length=len(updated_history),
            )

        # Authenticated user: load and persist history in SQLite
        history = get_session(user["id"], request.session_id) or []
        reply, updated_history, sources, citations = chat_once(
            message, history, user_id=user["id"], return_citations=True
        )
        save_session(user["id"], request.session_id, updated_history)
        return ChatResponse(
            reply=reply,
            sources=sources,
            citations=citations,
            session_id=request.session_id,
            history_length=len(updated_history),
        )
    except AllModelsFailedError as exc:
        logger.error(
            "Chat request failed error_type=%s status_code=%s",
            type(exc).__name__,
            getattr(exc, "status_code", None),
        )
        raise HTTPException(status_code=503, detail=FRIENDLY_CHAT_ERROR) from exc
    except Exception as exc:
        logger.error(
            "Chat request failed error_type=%s status_code=%s",
            type(exc).__name__,
            getattr(exc, "status_code", None),
        )
        raise HTTPException(status_code=500, detail=GENERIC_CHAT_ERROR) from exc



@app.get("/history", response_model=list[HistoryResponse])
def list_history(user: dict = Depends(get_current_user)):
    """Return the history for every chat session for the signed-in user."""
    sessions = get_user_sessions(user["id"])
    return [
        HistoryResponse(
            session_id=session_id,
            messages=list(messages),
            message_count=len(messages),
        )
        for session_id, messages in sessions.items()
    ]



@app.get("/history/{session_id}", response_model=HistoryResponse)
def get_history(session_id: str, user: dict = Depends(get_current_user)):
    """Return the messages stored for one chat session for the signed-in user."""
    messages = get_session(user["id"], session_id)
    if messages is None:
        raise HTTPException(status_code=404, detail="session history not found")
    return HistoryResponse(
        session_id=session_id,
        messages=list(messages),
        message_count=len(messages),
    )



@app.delete("/history", status_code=200)
def delete_all_history(user: dict = Depends(get_current_user)):
    """Delete the history for every chat session for the signed-in user."""
    deleted_count = delete_all_sessions(user["id"])
    return {"deleted_count": deleted_count}



@app.delete("/history/{session_id}")
def delete_history(session_id: str, user: dict = Depends(get_current_user)):
    """Delete the history for one chat session for the signed-in user."""
    deleted = delete_session(user["id"], session_id)
    return {"deleted": deleted, "session_id": session_id}



@app.delete("/chat/{session_id}")
def clear_session(session_id: str, user: dict = Depends(get_current_user)):
    """Backward-compatible alias for deleting one session's history."""
    deleted = delete_session(user["id"], session_id)
    return {"cleared": deleted, "session_id": session_id}
#
# NOTE: The legacy history.json is no longer used. To migrate old chat history, run:
#   python ChatBot/migrations/migrate_history_json_to_sqlite.py
#
