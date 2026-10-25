import math
import re
from collections import Counter

try:
    from ChatBot.knowledge_base import ensure_index
except ImportError:  # pragma: no cover - fallback for direct script execution
    from knowledge_base import ensure_index

try:
    from ChatBot.vector_store import search_user_documents, search_vector_store
except ImportError:  # pragma: no cover - fallback for direct script execution
    from vector_store import search_user_documents, search_vector_store


def _tokenize(text: str):
    return re.findall(r"[a-z0-9]+", text.lower())


def _build_idf(chunks):
    if not chunks:
        return {}

    document_frequency = {}
    for chunk in chunks:
        unique_tokens = set(_tokenize(chunk.get("text", "")))
        for token in unique_tokens:
            document_frequency[token] = document_frequency.get(token, 0) + 1

    total_documents = len(chunks)
    return {
        token: math.log((1 + total_documents) / (1 + frequency)) + 1.0
        for token, frequency in document_frequency.items()
    }


def _score_chunk(query_tokens, chunk, idf):
    if not query_tokens:
        return 0.0

    counts = Counter(_tokenize(chunk.get("text", "")))
    score = 0.0
    for token in query_tokens:
        if token in idf:
            score += counts[token] * idf[token]

    if len(query_tokens) > 1:
        phrase = " ".join(query_tokens)
        if phrase in chunk.get("text", "").lower():
            score += 2.0

    return score


def retrieve_context(
    query: str,
    top_k: int = 3,
    knowledge_dir: str | None = None,
    index_path: str | None = None,
    user_id: str | None = None,
):
    shared_context = ""
    no_relevant_shared_chunks = False
    try:
        ensure_index(knowledge_dir=knowledge_dir, index_path=index_path)
        ranked = search_vector_store(query, top_k=top_k)
        if ranked:
            shared_context = "\n\n".join(
                f"[{chunk['source']}]\n{chunk['text']}" for chunk in ranked
            )
    except RuntimeError:
        pass

    if not shared_context:
        chunks = ensure_index(knowledge_dir=knowledge_dir, index_path=index_path)
        if chunks:
            query_tokens = _tokenize(query)
            if query_tokens:
                idf = _build_idf(chunks)
                scored_chunks = []
                for chunk in chunks:
                    score = _score_chunk(query_tokens, chunk, idf)
                    if score > 0:
                        scored_chunks.append((score, chunk))

                ranked = sorted(scored_chunks, key=lambda item: item[0], reverse=True)[:top_k]
                shared_context = "\n\n".join(
                    f"[{chunk['source']}]\n{chunk['text']}" for _, chunk in ranked
                )
                no_relevant_shared_chunks = not bool(ranked)

    user_context = ""
    if user_id:
        chunks = search_user_documents(query, user_id=user_id, top_k=top_k)
        rendered = []
        for chunk in chunks:
            page = f", page {chunk['page_number']}" if chunk["page_number"] else ""
            rendered.append(f"[{chunk['source']}{page}]\n{chunk['text']}")
        user_context = "\n\n".join(rendered)

    contexts = [context for context in (shared_context, user_context) if context]
    if contexts:
        return "\n\n".join(contexts)
    if no_relevant_shared_chunks:
        return "No relevant knowledge found."
    return "No indexed knowledge available."
