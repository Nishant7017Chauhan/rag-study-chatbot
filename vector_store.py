"""Document extraction, embedding, and persistent vector search."""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

try:
    from ChatBot.config import BASE_DIR, get_client
    from ChatBot.document_extractors import (
        UPLOAD_EXTENSIONS,
        extract_document_pages as _extract_document_pages,
        extract_text as _extract_registered_text,
    )
    from ChatBot.vector_store_interface import VectorStore
except ImportError:  # pragma: no cover
    from config import BASE_DIR, get_client
    from document_extractors import (
        UPLOAD_EXTENSIONS,
        extract_document_pages as _extract_document_pages,
        extract_text as _extract_registered_text,
    )
    from vector_store_interface import VectorStore

DEFAULT_KNOWLEDGE_DIR = os.getenv("KNOWLEDGE_DIR", os.path.join(BASE_DIR, "data"))
DEFAULT_VECTOR_DIR = os.getenv("VECTOR_DB_DIR", os.path.join(BASE_DIR, "data", "chroma"))
DEFAULT_COLLECTION = os.getenv("VECTOR_COLLECTION", "project_knowledge")
USER_DOCUMENT_COLLECTION = os.getenv("USER_DOCUMENT_COLLECTION", "project_user_documents")
DEFAULT_UPLOAD_DIR = Path(
    os.getenv("DOCUMENT_UPLOAD_DIR", os.path.join(BASE_DIR, "data", "user_documents"))
)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
DOCUMENT_CHUNK_SIZE = int(os.getenv("DOCUMENT_CHUNK_SIZE", "800"))
DOCUMENT_CHUNK_OVERLAP = int(os.getenv("DOCUMENT_CHUNK_OVERLAP", "100"))
_collection = None
_user_document_collection = None


def _optional_module(name):
    try:
        return __import__(name)
    except ImportError as exc:
        raise RuntimeError(
            f"{name} is required for this file type. Install ChatBot/requirements.txt first."
        ) from exc


def extract_text(path: Path) -> str:
    return _extract_registered_text(path, path.suffix)


def _extract_pptx_slides(path: Path) -> list[tuple[int, str]]:
    """Extract slide text separately so search results retain slide locations."""
    presentation = _optional_module("pptx").Presentation(str(path))
    slides = []
    for slide_number, slide in enumerate(presentation.slides, 1):
        text_parts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                text_parts.append(shape.text)
            if shape.has_table:
                text_parts.extend(
                    cell.text
                    for row in shape.table.rows
                    for cell in row.cells
                )
        slides.append((slide_number, "\n".join(text_parts)))
    return slides


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    words = " ".join(text.split()).split()
    if not words:
        return []
    step = max(1, chunk_size - overlap)
    chunks = []
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size])
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks


def iter_documents(knowledge_dir: str | None = None) -> list[Path]:
    root = Path(knowledge_dir or DEFAULT_KNOWLEDGE_DIR)
    supported = UPLOAD_EXTENSIONS
    if not root.exists():
        return []
    ignored_paths = {
        root / "chroma",
        root / "knowledge_index.json",
        DEFAULT_UPLOAD_DIR,
    }
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in supported
        and not any(ignored == path or ignored in path.parents for ignored in ignored_paths)
    )


def _embedding_function():
    class GeminiEmbeddingFunction:
        def _embed(self, input):
            response = get_client().models.embed_content(model=EMBEDDING_MODEL, contents=input)
            return [item.values for item in response.embeddings]

        def __call__(self, input):
            return self._embed(input)

        def embed_documents(self, input):
            return self._embed(input)

        def embed_query(self, input):
            return self._embed(input)

        def name(self):
            return "gemini"

    return GeminiEmbeddingFunction()


@lru_cache(maxsize=128)
def _embed_query(query: str) -> list[float]:
    return _embedding_function().embed_query([query])[0]


def _chroma_collection():
    global _collection
    if _collection is not None:
        return _collection
    chromadb = _optional_module("chromadb")
    client = chromadb.PersistentClient(path=DEFAULT_VECTOR_DIR)
    _collection = client.get_or_create_collection(
        name=DEFAULT_COLLECTION,
        embedding_function=_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )
    return _collection


def _user_documents_collection():
    global _user_document_collection
    if _user_document_collection is not None:
        return _user_document_collection
    chromadb = _optional_module("chromadb")
    client = chromadb.PersistentClient(path=DEFAULT_VECTOR_DIR)
    _user_document_collection = client.get_or_create_collection(
        name=USER_DOCUMENT_COLLECTION,
        embedding_function=_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )
    return _user_document_collection


def clear_vector_cache():
    search_vector_store.cache_clear()
    search_user_documents.cache_clear()
    _embed_query.cache_clear()


def extract_document_pages(path: Path) -> list[tuple[int, str]]:
    return _extract_document_pages(path, path.suffix)


def index_uploaded_document(document_id: str, user_id: str, filename: str, path: Path) -> int:
    """Index uploads separately so rebuilding shared knowledge cannot erase user data."""
    if DOCUMENT_CHUNK_SIZE < 1 or DOCUMENT_CHUNK_OVERLAP < 0:
        raise RuntimeError("DOCUMENT_CHUNK_SIZE must be positive and DOCUMENT_CHUNK_OVERLAP cannot be negative.")
    if DOCUMENT_CHUNK_OVERLAP >= DOCUMENT_CHUNK_SIZE:
        raise RuntimeError("DOCUMENT_CHUNK_OVERLAP must be smaller than DOCUMENT_CHUNK_SIZE.")

    chunks = []
    for page_number, page_text in extract_document_pages(path):
        chunks.extend(
            (page_number, text)
            for text in chunk_text(page_text, DOCUMENT_CHUNK_SIZE, DOCUMENT_CHUNK_OVERLAP)
        )
    if not chunks:
        return 0

    return add_chunks(
        [
            {"text": text, "page_number": page_number}
            for page_number, text in chunks
        ],
        user_id=user_id,
        document_id=document_id,
        filename=filename,
    )


def set_uploaded_document_status(document_id: str, status: str) -> None:
    """Keep incomplete chunks out of retrieval until background indexing finishes."""
    collection = _user_documents_collection()
    result = collection.get(where={"document_id": document_id}, include=["metadatas"])
    ids = result.get("ids", [])
    if ids:
        metadatas = result.get("metadatas", [])
        collection.update(
            ids=ids,
            metadatas=[{**metadata, "status": status} for metadata in metadatas],
        )
    search_user_documents.cache_clear()


def _delete_user_document_chunks(where: dict) -> int:
    collection = _user_documents_collection()
    result = collection.get(where=where, include=[])
    ids = result.get("ids", [])
    if ids:
        collection.delete(ids=ids)
    search_user_documents.cache_clear()
    return len(ids)


def _add_shared_chunks(collection, chunks: list[dict]) -> int:
    collection.add(
        ids=[chunk["id"] for chunk in chunks],
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[
            {
                "source": chunk["source"],
                "chunk_index": chunk["chunk_index"],
                "page_number": chunk["page_number"],
            }
            for chunk in chunks
        ],
    )
    return len(chunks)


def add_chunks(
    chunks: list[dict],
    *,
    user_id: str | None = None,
    document_id: str | None = None,
    filename: str | None = None,
) -> int:
    """Add shared or per-user chunks through the current Chroma collections."""
    if user_id is not None and document_id is not None:
        collection = _user_documents_collection()
        collection.add(
            ids=[f"{document_id}:{index}" for index in range(len(chunks))],
            documents=[chunk["text"] for chunk in chunks],
            metadatas=[
                {
                    "user_id": user_id,
                    "document_id": document_id,
                    "filename": filename,
                    "chunk_index": index,
                    "page_number": chunk["page_number"],
                    "status": "processing",
                }
                for index, chunk in enumerate(chunks)
            ],
        )
        search_user_documents.cache_clear()
        return len(chunks)

    collection = _chroma_collection()
    return _add_shared_chunks(collection, chunks)


def delete_uploaded_document_chunks(document_id: str, user_id: str) -> int:
    return _delete_user_document_chunks(
        where={"$and": [{"document_id": document_id}, {"user_id": user_id}]}
    )


def delete_all_user_document_chunks(user_id: str) -> int:
    return _delete_user_document_chunks(where={"user_id": user_id})


def cleanup_orphaned_user_document_chunks(
    valid_document_ids: set[str], delete: bool = False
) -> int:
    """Find upload chunks whose document no longer exists in SQLite."""
    collection = _user_documents_collection()
    result = collection.get(include=["metadatas"])
    metadatas = result.get("metadatas") or []
    orphan_ids = [
        chunk_id
        for chunk_id, metadata in zip(result.get("ids", []), metadatas)
        if metadata
        and metadata.get("document_id")
        and metadata["document_id"] not in valid_document_ids
    ]
    if delete and orphan_ids:
        collection.delete(ids=orphan_ids)
        search_user_documents.cache_clear()
    return len(orphan_ids)


@lru_cache(maxsize=128)
def search_user_documents(query: str, user_id: str, top_k: int = 3) -> list[dict]:
    """Enforce account isolation inside the vector query, not after ranking."""
    collection = _user_documents_collection()
    count = collection.count()
    if not count:
        return []
    result = collection.query(
        query_embeddings=[_embed_query(query)],
        n_results=min(top_k, count),
        where={"$and": [{"user_id": user_id}, {"status": "ready"}]},
    )
    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]
    return [
        {
            "text": text,
            "source": metadata.get("filename", "uploaded document"),
            "chunk_index": metadata.get("chunk_index", 0),
            "page_number": metadata.get("page_number", 0),
            "score": distance,
        }
        for text, metadata, distance in zip(documents, metadatas, distances)
    ]



def build_vector_index(knowledge_dir: str | None = None, chunk_size: int = 400, overlap: int = 80) -> list[dict]:
    chunks = []
    for path in iter_documents(knowledge_dir):
        source = str(path.relative_to(BASE_DIR)).replace("\\", "/") if path.is_relative_to(BASE_DIR) else str(path).replace("\\", "/")
        chunk_index = 0
        for page_number, content in extract_document_pages(path):
            for text in chunk_text(content, chunk_size, overlap):
                digest = hashlib.sha1(f"{source}:{chunk_index}:{text}".encode()).hexdigest()
                chunks.append(
                    {
                        "id": digest,
                        "source": source,
                        "text": text,
                        "chunk_index": chunk_index,
                        "page_number": page_number,
                    }
                )
                chunk_index += 1

    try:
        collection = _chroma_collection()
    except RuntimeError:
        return chunks
    if collection.count():
        collection.delete(ids=collection.get(include=[])["ids"])
    if chunks:
        _add_shared_chunks(collection, chunks)
    state_path = Path(DEFAULT_VECTOR_DIR) / "index_state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps({"sources": [str(path) for path in iter_documents(knowledge_dir)]}), encoding="utf-8")
    clear_vector_cache()
    return chunks


@lru_cache(maxsize=128)
def search_vector_store(query: str, top_k: int = 3) -> list[dict]:
    collection = _chroma_collection()
    if not collection.count():
        return []
    result = collection.query(
        query_embeddings=[_embed_query(query)],
        n_results=top_k,
    )
    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]
    return [
        {
            "text": text,
            "source": meta.get("source", "unknown"),
            "chunk_index": meta.get("chunk_index", 0),
            "page_number": meta.get("page_number", 0),
            "score": distance,
        }
        for text, meta, distance in zip(documents, metadatas, distances)
    ]


class ChromaVectorStore(VectorStore):
    @property
    def is_index_persistent(self) -> bool:
        return False

    def load_shared_chunks(self) -> list[dict]:
        return []

    def add_chunks(
        self,
        chunks: list[dict],
        *,
        user_id: str | None = None,
        document_id: str | None = None,
        filename: str | None = None,
    ) -> int:
        return add_chunks(
            chunks,
            user_id=user_id,
            document_id=document_id,
            filename=filename,
        )

    def search_shared_chunks(self, query: str, top_k: int = 3) -> list[dict]:
        return search_vector_store(query, top_k=top_k)

    def search_user_chunks(
        self, query: str, user_id: str, top_k: int = 3
    ) -> list[dict]:
        return search_user_documents(query, user_id=user_id, top_k=top_k)

    def delete_chunks_by_document(
        self, document_id: str, user_id: str
    ) -> int:
        return delete_uploaded_document_chunks(document_id, user_id)

    def delete_chunks_by_user(self, user_id: str) -> int:
        return delete_all_user_document_chunks(user_id)

    def set_uploaded_document_status(
        self, document_id: str, status: str
    ) -> None:
        set_uploaded_document_status(document_id, status)

    def cleanup_orphaned_user_document_chunks(
        self, valid_document_ids: set[str], delete: bool = False
    ) -> int:
        return cleanup_orphaned_user_document_chunks(valid_document_ids, delete)

    def index_uploaded_document(
        self, document_id: str, user_id: str, filename: str, path: Path
    ) -> int:
        return index_uploaded_document(document_id, user_id, filename, path)

    def build_vector_index(
        self,
        knowledge_dir: str | None = None,
        chunk_size: int = 400,
        overlap: int = 80,
    ) -> list[dict]:
        return build_vector_index(knowledge_dir, chunk_size, overlap)

    def iter_documents(self, knowledge_dir: str | None = None) -> list[Path]:
        return iter_documents(knowledge_dir)

    def default_knowledge_dir(self) -> str:
        return DEFAULT_KNOWLEDGE_DIR