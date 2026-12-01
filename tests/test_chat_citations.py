import pytest


def test_retrieval_returns_page_and_slide_citations(monkeypatch):
    from ChatBot import retriever

    monkeypatch.setattr(retriever, "ensure_index", lambda **kwargs: [])
    monkeypatch.setattr(
        retriever,
        "search_vector_store",
        lambda query, top_k: [
            {
                "source": "knowledge/guide.pdf",
                "text": "Shared information",
                "page_number": 7,
            }
        ],
    )
    monkeypatch.setattr(
        retriever,
        "search_user_documents",
        lambda query, user_id, top_k: [
            {
                "source": "lecture.pptx",
                "text": "Personal information",
                "page_number": 3,
            }
        ],
    )

    context, citations = retriever.retrieve_context_with_sources(
        "question", top_k=5, user_id="user-1"
    )

    assert "[knowledge/guide.pdf, page 7]" in context
    assert "[lecture.pptx, slide 3]" in context
    assert citations == [
        {"filename": "guide.pdf", "page_number": 7, "slide_number": None},
        {"filename": "lecture.pptx", "page_number": None, "slide_number": 3},
    ]


def test_shared_index_preserves_pdf_page_and_pptx_slide_metadata(tmp_path, monkeypatch):
    from ChatBot import vector_store

    pdf_path = tmp_path / "guide.pdf"
    slides_path = tmp_path / "lecture.pptx"

    class FakeCollection:
        def __init__(self):
            self.metadatas = []

        def count(self):
            return 0

        def add(self, ids, documents, metadatas):
            self.metadatas = metadatas

    collection = FakeCollection()
    monkeypatch.setattr(vector_store, "iter_documents", lambda _: [pdf_path, slides_path])
    monkeypatch.setattr(
        vector_store,
        "extract_document_pages",
        lambda path: (
            [(1, "PDF page text"), (2, "Another PDF page")]
            if path.suffix == ".pdf"
            else [(1, "PPTX slide text")]
        ),
    )
    monkeypatch.setattr(vector_store, "_chroma_collection", lambda: collection)
    monkeypatch.setattr(vector_store, "DEFAULT_VECTOR_DIR", str(tmp_path / "chroma"))

    chunks = vector_store.build_vector_index(chunk_size=20, overlap=0)

    assert [chunk["page_number"] for chunk in chunks] == [1, 2, 1]
    assert [metadata["page_number"] for metadata in collection.metadatas] == [1, 2, 1]


def test_legacy_shared_index_is_rebuilt_to_add_page_metadata(tmp_path, monkeypatch):
    import json

    from ChatBot import knowledge_base

    index_path = tmp_path / "knowledge_index.json"
    index_path.write_text(
        json.dumps([{"source": "guide.pdf", "text": "old chunk"}]),
        encoding="utf-8",
    )
    monkeypatch.setattr(knowledge_base, "iter_documents", lambda _: [])
    monkeypatch.setattr(
        knowledge_base,
        "build_index",
        lambda **kwargs: [{"source": "guide.pdf", "text": "updated", "page_number": 1}],
    )

    chunks = knowledge_base.ensure_index(
        knowledge_dir=str(tmp_path), index_path=str(index_path)
    )

    assert chunks[0]["page_number"] == 1


def test_top_k_uses_environment_default_and_is_passed_to_retrieval(monkeypatch):
    from ChatBot import rag_pipeline

    monkeypatch.delenv("TOP_K", raising=False)
    assert rag_pipeline._read_top_k() == 4
    monkeypatch.setenv("TOP_K", "6")
    assert rag_pipeline._read_top_k() == 6

    calls = {}

    def fake_retrieve(query, top_k, user_id):
        calls["top_k"] = top_k
        return "Retrieved context", []

    monkeypatch.setattr(rag_pipeline, "TOP_K", 6)
    monkeypatch.setattr(rag_pipeline, "retrieve_context_with_sources", fake_retrieve)
    context, citations = rag_pipeline.get_rag_context_with_sources("question")

    assert context == "[RETRIEVED_KNOWLEDGE]\nRetrieved context"
    assert citations == []
    assert calls["top_k"] == 6

    monkeypatch.setenv("TOP_K", "0")
    with pytest.raises(RuntimeError, match="TOP_K"):
        rag_pipeline._read_top_k()


def test_chat_once_returns_structured_citations(monkeypatch):
    from ChatBot import chatbot

    citations = [{"filename": "notes.pdf", "page_number": 4, "slide_number": None}]
    monkeypatch.setattr(
        chatbot,
        "get_rag_context_with_sources",
        lambda *args, **kwargs: ("[notes.pdf, page 4]\nRelevant context", citations),
    )
    monkeypatch.setattr(chatbot, "_ask_model", lambda prompt: "Answer")

    reply, history, sources, result_citations = chatbot.chat_once(
        "Question", return_citations=True
    )

    assert reply == "Answer"
    assert sources == ["notes.pdf, page 4"]
    assert result_citations == citations
    assert history[-1] == "Assistant: Answer"
