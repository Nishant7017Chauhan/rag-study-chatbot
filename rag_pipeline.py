import os

try:
    from ChatBot.retriever import retrieve_context_with_sources
    from ChatBot.live_data import get_live_context
except ImportError:  # pragma: no cover - fallback for direct script execution
    from retriever import retrieve_context_with_sources
    from live_data import get_live_context


def _read_top_k() -> int:
    raw_value = os.getenv("TOP_K", "4")
    try:
        top_k = int(raw_value)
    except ValueError as exc:
        raise RuntimeError("TOP_K must be a positive integer.") from exc
    if top_k < 1:
        raise RuntimeError("TOP_K must be a positive integer.")
    return top_k


TOP_K = _read_top_k()


def get_rag_context(
    user_query: str,
    top_k: int | None = None,
    include_live_context: bool = False,
    user_id: str | None = None,
) -> str:
    context, _ = get_rag_context_with_sources(
        user_query,
        top_k=top_k,
        include_live_context=include_live_context,
        user_id=user_id,
    )
    return context


def get_rag_context_with_sources(
    user_query: str,
    top_k: int | None = None,
    include_live_context: bool = False,
    user_id: str | None = None,
) -> tuple[str, list[dict]]:
    retrieved_chunks, citations = retrieve_context_with_sources(
        user_query,
        top_k=TOP_K if top_k is None else top_k,
        user_id=user_id,
    )
    live_context = get_live_context() if include_live_context else ""

    sections = []
    if retrieved_chunks and "No indexed" not in retrieved_chunks and "No relevant" not in retrieved_chunks:
        sections.append("[RETRIEVED_KNOWLEDGE]\n" + retrieved_chunks)

    if live_context and "Live data unavailable" not in live_context and "No live headlines" not in live_context:
        sections.append("[LIVE_CONTEXT]\n" + live_context)

    if sections:
        return "\n\n".join(sections), citations
    return "No additional context available.", citations
