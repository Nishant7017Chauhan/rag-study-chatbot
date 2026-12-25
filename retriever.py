import math
import re
from collections import Counter
from pathlib import Path

try:
    from ChatBot.knowledge_base import ensure_index
except ImportError:  # pragma: no cover - fallback for direct script execution
    from knowledge_base import ensure_index

try:
    from ChatBot.factory import create_default_services
except ImportError:  # pragma: no cover - fallback for direct script execution
    from factory import create_default_services


_vector_store = create_default_services()[1]


def search_vector_store(query: str, top_k: int = 3) -> list[dict]:
    return _vector_store.search_shared_chunks(query, top_k)


def search_user_documents(
    query: str, user_id: str, top_k: int = 3
) -> list[dict]:
    return _vector_store.search_user_chunks(query, user_id, top_k)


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


def _chunk_location(chunk):
    page_number = chunk.get("page_number")
    if not page_number:
        return ""
    source = str(chunk.get("source", ""))
    extension = source.replace("\\", "/").rsplit(".", 1)[-1].lower()
    label = "slide" if extension == "pptx" else "page"
    return f", {label} {page_number}"


def _render_chunk(chunk):
    source = chunk.get("source", "unknown")
    return f"[{source}{_chunk_location(chunk)}]\n{chunk['text']}"


def _citation_for_chunk(chunk):
    source = str(chunk.get("source", "unknown"))
    filename = Path(source.replace("\\", "/")).name or source
    page_number = chunk.get("page_number") or None
    citation = {"filename": filename, "page_number": None, "slide_number": None}
    if page_number:
        extension = source.replace("\\", "/").rsplit(".", 1)[-1].lower()
        field = "slide_number" if extension == "pptx" else "page_number"
        citation[field] = page_number
    return citation


def retrieve_context_with_sources(
    query: str,
    top_k: int = 3,
    knowledge_dir: str | None = None,
    index_path: str | None = None,
    user_id: str | None = None,
) -> tuple[str, list[dict]]:
    shared_context = ""
    no_relevant_shared_chunks = False
    citations = []
    ranked = []
    try:
        ensure_index(knowledge_dir=knowledge_dir, index_path=index_path)
        ranked = search_vector_store(query, top_k=top_k)
        if ranked:
            shared_context = "\n\n".join(_render_chunk(chunk) for chunk in ranked)
            citations.extend(_citation_for_chunk(chunk) for chunk in ranked)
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
                    _render_chunk(chunk) for _, chunk in ranked
                )
                citations.extend(_citation_for_chunk(chunk) for _, chunk in ranked)
                no_relevant_shared_chunks = not bool(ranked)

    user_context = ""
    if user_id:
        chunks = search_user_documents(query, user_id=user_id, top_k=top_k)
        user_context = "\n\n".join(_render_chunk(chunk) for chunk in chunks)
        citations.extend(_citation_for_chunk(chunk) for chunk in chunks)

    contexts = [context for context in (shared_context, user_context) if context]
    if contexts:
        context = "\n\n".join(contexts)
    elif no_relevant_shared_chunks:
        context = "No relevant knowledge found."
    else:
        context = "No indexed knowledge available."

    unique_citations = []
    seen_citations = set()
    for citation in citations:
        key = tuple(citation.items())
        if key not in seen_citations:
            seen_citations.add(key)
            unique_citations.append(citation)
    return context, unique_citations


def retrieve_context(
    query: str,
    top_k: int = 3,
    knowledge_dir: str | None = None,
    index_path: str | None = None,
    user_id: str | None = None,
) -> str:
    context, _ = retrieve_context_with_sources(
        query,
        top_k=top_k,
        knowledge_dir=knowledge_dir,
        index_path=index_path,
        user_id=user_id,
    )
    return context
