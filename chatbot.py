import time
import textwrap
import re

try:
    from ChatBot.config import MODELS, get_client
    from ChatBot.rag_pipeline import get_rag_context_with_sources
except ImportError:
    from config import MODELS, get_client
    from rag_pipeline import get_rag_context_with_sources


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


def _ask_model(prompt):
    client = get_client()
    last_error = None
    for model_name in MODELS:
        try:
            response = client.models.generate_content(model=model_name, contents=prompt)
            text = getattr(response, "text", None)
            if text:
                return text
            last_error = RuntimeError("Model returned no text content.")
        except Exception as exc:
            last_error = exc
    if last_error and any(
        marker in str(last_error).upper()
        for marker in ("QUOTA", "RESOURCE_EXHAUSTED", "RATE LIMIT", "429")
    ):
        raise RuntimeError(
            "Gemini API quota/rate limit reached. Try again later, use a different API key/project, "
            "or enable billing in Google AI Studio."
        ) from last_error
    raise RuntimeError(f"All model attempts failed. Last error: {last_error}")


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
