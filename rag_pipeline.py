try:
    from ChatBot.retriever import retrieve_context
    from ChatBot.live_data import get_live_context
except ImportError:  # pragma: no cover - fallback for direct script execution
    from retriever import retrieve_context
    from live_data import get_live_context


def get_rag_context(
    user_query: str,
    top_k: int = 2,
    include_live_context: bool = False,
    user_id: str | None = None,
) -> str:
    retrieved_chunks = retrieve_context(user_query, top_k=top_k, user_id=user_id)
    live_context = get_live_context() if include_live_context else ""

    sections = []
    if retrieved_chunks and "No indexed" not in retrieved_chunks and "No relevant" not in retrieved_chunks:
        sections.append("[RETRIEVED_KNOWLEDGE]\n" + retrieved_chunks)

    if live_context and "Live data unavailable" not in live_context and "No live headlines" not in live_context:
        sections.append("[LIVE_CONTEXT]\n" + live_context)

    if sections:
        return "\n\n".join(sections)
    return "No additional context available."
