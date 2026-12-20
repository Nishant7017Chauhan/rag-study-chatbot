import logging
import time
import textwrap
import re
import threading

try:
    from ChatBot.config import (
        get_client,
        get_cooldown_seconds,
        get_models,
        get_timeout_seconds,
    )
    from ChatBot.rag_pipeline import get_rag_context_with_sources
except ImportError:
    from config import (
        get_client,
        get_cooldown_seconds,
        get_models,
        get_timeout_seconds,
    )
    from rag_pipeline import get_rag_context_with_sources

from google.genai import types


logger = logging.getLogger(__name__)
RETRYABLE_STATUS_CODES = {429, 503}
RETRY_DELAY_SECONDS = 1.5
_model_cooldowns: dict[str, float] = {}
_cooldown_lock = threading.Lock()


class AllModelsFailedError(RuntimeError):
    """Raised only after every configured model has failed."""


def _format_output(title, text):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)
    cleaned = (text or "").strip() or "[No text response returned by model.]"
    for paragraph in cleaned.split("\n"):
        if paragraph.strip():
            print(textwrap.fill(paragraph, width=90))
        else:
            print()
    print("=" * 70 + "\n")


def _build_history_text(history, max_turns: int = 6) -> str:
    if not history:
        return "[No previous chat history]"
    return "\n".join(history[-max_turns:])


def _status_code(exc: Exception) -> int | None:
    response = getattr(exc, "response", None)
    for candidate in (exc, response):
        status = getattr(candidate, "status_code", None)
        if status is None:
            status = getattr(candidate, "code", None)
        try:
            if status is not None:
                return int(status)
        except (TypeError, ValueError):
            pass
    match = re.search(r"\b(429|503|504)\b", str(exc))
    return int(match.group(1)) if match else None


def _is_in_cooldown(model_name: str) -> bool:
    now = time.monotonic()
    with _cooldown_lock:
        cooldown_until = _model_cooldowns.get(model_name)
        if cooldown_until is None:
            return False
        if now >= cooldown_until:
            del _model_cooldowns[model_name]
            return False
        return True


def _mark_cooldown(model_name: str) -> None:
    with _cooldown_lock:
        _model_cooldowns[model_name] = time.monotonic() + get_cooldown_seconds()


def _clear_cooldown(model_name: str) -> None:
    with _cooldown_lock:
        _model_cooldowns.pop(model_name, None)


def _log_failure(model_name: str, exc: Exception, latency_ms: float) -> None:
    logger.warning(
        "Model request failed model=%s error_type=%s status_code=%s latency_ms=%.1f",
        model_name,
        type(exc).__name__,
        _status_code(exc),
        latency_ms,
    )


def _ask_model(prompt):
    client = get_client()
    last_error = None
    models = get_models()
    available_models = [model for model in models if not _is_in_cooldown(model)]
    # If every model is cooling down, try them anyway in their configured order.
    candidates = available_models or models

    timeout_ms = int(get_timeout_seconds() * 1000)
    config = types.GenerateContentConfig(
        http_options=types.HttpOptions(timeout=timeout_ms)
    )

    for model_name in candidates:
        retry_count = 0
        while retry_count < 2:
            started_at = time.perf_counter()
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
                text = getattr(response, "text", None)
                if not text:
                    raise RuntimeError("Model returned no text content.")
                latency_ms = (time.perf_counter() - started_at) * 1000
                logger.info(
                    "Model request succeeded model=%s latency_ms=%.1f",
                    model_name,
                    latency_ms,
                )
                _clear_cooldown(model_name)
                return text
            except Exception as exc:
                latency_ms = (time.perf_counter() - started_at) * 1000
                _log_failure(model_name, exc, latency_ms)
                last_error = exc
                if (
                    _status_code(exc) in RETRYABLE_STATUS_CODES
                    and retry_count == 0
                ):
                    retry_count += 1
                    time.sleep(RETRY_DELAY_SECONDS)
                    continue
                _mark_cooldown(model_name)
                break

    raise AllModelsFailedError("All model attempts failed.") from last_error


def _augment_prompt(history_text, user_input, retrieved_context):
    return (
        "You are a helpful assistant using a RAG pipeline.\n"
        "Use retrieved context when relevant and factual.\n"
        "Answer only the user's question and stay within its scope. Do not add unrelated project-specific details unless the user asks for them.\n"
        "If retrieved context is unavailable or unrelated, answer normally and do not invent facts.\n\n"
        f"[RETRIEVED_CONTEXT]\n{retrieved_context}\n\n"
        f"[CHAT_HISTORY]\n{history_text}\n\n"
        f"[USER_QUESTION]\n{user_input}\n\n"
        "Assistant:"
    )


def chat_once(
    user_input: str,
    history: list[str] | None = None,
    user_id: str | None = None,
    return_sources: bool = False,
    return_citations: bool = False,
) -> tuple[str, list[str]] | tuple[str, list[str], list[str]] | tuple[str, list[str], list[str], list[dict]]:
    """Run one chat turn. Returns (assistant_reply, updated_history)."""
    if history is None:
        history = []

    history = list(history)
    history.append(f"User: {user_input}")
    history_text = _build_history_text(history[:-1])
    retrieved_context, citations = get_rag_context_with_sources(
        user_input, include_live_context=False, user_id=user_id
    )
    augmented_prompt = _augment_prompt(history_text, user_input, retrieved_context)
    reply = _ask_model(augmented_prompt)
    history.append(f"Assistant: {reply}")
    if return_sources or return_citations:
        sources = []
        for source in re.findall(r"^\[([^\]\n]+)\]", retrieved_context, re.MULTILINE):
            if source not in {"RETRIEVED_KNOWLEDGE", "LIVE_CONTEXT"} and source not in sources:
                sources.append(source)
        if return_citations:
            return reply, history, sources, citations
        return reply, history, sources
    return reply, history


def run_cli():
    print("Local Gemini Chat")
    print("Type your message and press Enter.")
    print("Type 'exit' to quit.\n")

    history = []

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Session ended.")
            break

        print("Assistant is thinking...\n")
        reply, history = chat_once(user_input, history)
        _format_output("Assistant", reply)


if __name__ == "__main__":
    run_cli()
