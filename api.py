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
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

try:
    from ChatBot.chatbot import chat_once
    from ChatBot.knowledge_base import build_index
except ImportError:
    from chatbot import chat_once
    from knowledge_base import build_index

app = FastAPI(
    title="Gemini Chatbot API",
    description="Backend API for the RAG chatbot",
    version="1.0.0",
)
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


_sessions: dict[str, list[str]] = _load_sessions()
_frontend_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "index.html")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User message")
    session_id: str = Field(
        default="default",
        description="Conversation id to keep chat history across requests",
    )


class ChatResponse(BaseModel):
    reply: str
    session_id: str
    history_length: int


class HistoryResponse(BaseModel):
    session_id: str
    messages: list[str]
    message_count: int


@app.get("/")
def root():
    return FileResponse(_frontend_path)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
def ingest():
    """Scan KNOWLEDGE_DIR and rebuild the persistent vector collection."""
    try:
        chunks = build_index(force=True)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"status": "ok", "chunks_indexed": len(chunks)}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="message cannot be empty")

    history = _sessions.get(request.session_id, [])
    try:
        reply, updated_history = chat_once(message, history)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    _sessions[request.session_id] = updated_history
    _save_sessions()
    return ChatResponse(
        reply=reply,
        session_id=request.session_id,
        history_length=len(updated_history),
    )


@app.get("/history", response_model=list[HistoryResponse])
def list_history():
    """Return the history for every active in-memory chat session."""
    return [
        HistoryResponse(
            session_id=session_id,
            messages=list(messages),
            message_count=len(messages),
        )
        for session_id, messages in _sessions.items()
    ]


@app.get("/history/{session_id}", response_model=HistoryResponse)
def get_history(session_id: str):
    """Return the messages stored for one chat session."""
    messages = _sessions.get(session_id)
    if messages is None:
        raise HTTPException(status_code=404, detail="session history not found")
    return HistoryResponse(
        session_id=session_id,
        messages=list(messages),
        message_count=len(messages),
    )


@app.delete("/history", status_code=200)
def delete_all_history():
    """Delete the history for every active in-memory chat session."""
    deleted_count = len(_sessions)
    _sessions.clear()
    _save_sessions()
    return {"deleted_count": deleted_count}


@app.delete("/history/{session_id}")
def delete_history(session_id: str):
    """Delete the history for one chat session."""
    existed = session_id in _sessions
    _sessions.pop(session_id, None)
    if existed:
        _save_sessions()
    return {"deleted": existed, "session_id": session_id}


@app.delete("/chat/{session_id}")
def clear_session(session_id: str):
    """Backward-compatible alias for deleting one session's history."""
    result = delete_history(session_id)
    return {"cleared": result["deleted"], "session_id": session_id}
