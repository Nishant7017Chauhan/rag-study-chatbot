"""Document extraction, embedding, and persistent vector search."""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

try:
    from ChatBot.config import BASE_DIR, get_client
except ImportError:  # pragma: no cover
    from config import BASE_DIR, get_client

DEFAULT_KNOWLEDGE_DIR = os.getenv("KNOWLEDGE_DIR", os.path.join(BASE_DIR, "data"))
DEFAULT_VECTOR_DIR = os.getenv("VECTOR_DB_DIR", os.path.join(BASE_DIR, "data", "chroma"))
DEFAULT_COLLECTION = os.getenv("VECTOR_COLLECTION", "project_knowledge")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
TEXT_EXTENSIONS = {".txt", ".md", ".json", ".csv", ".html", ".xml"}
DOCX_EXTENSIONS = {".docx"}
PDF_EXTENSIONS = {".pdf"}
MEDIA_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".mp4", ".mov", ".mkv", ".webm"}
_collection = None


def _optional_module(name):
    try:
        return __import__(name)
    except ImportError as exc:
        raise RuntimeError(
            f"{name} is required for this file type. Install ChatBot/requirements.txt first."
        ) from exc


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in TEXT_EXTENSIONS:
        return path.read_text(encoding="utf-8", errors="ignore")
    if suffix in DOCX_EXTENSIONS:
        document = _optional_module("docx").Document(str(path))
        paragraphs = [paragraph.text for paragraph in document.paragraphs]
        tables = [cell.text for table in document.tables for row in table.rows for cell in row.cells]
        return "\n".join(paragraphs + tables)
    if suffix in PDF_EXTENSIONS:
        reader = _optional_module("pypdf").PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix in MEDIA_EXTENSIONS:
        whisper = _optional_module("faster_whisper")
        model = whisper.WhisperModel(os.getenv("WHISPER_MODEL", "base"))
        segments, _ = model.transcribe(str(path))
        return " ".join(segment.text for segment in segments)
    return ""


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
    supported = TEXT_EXTENSIONS | DOCX_EXTENSIONS | PDF_EXTENSIONS | MEDIA_EXTENSIONS
    if not root.exists():
        return []
    ignored_paths = {root / "chroma", root / "knowledge_index.json"}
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


def clear_vector_cache():
    search_vector_store.cache_clear()


def build_vector_index(knowledge_dir: str | None = None, chunk_size: int = 400, overlap: int = 80) -> list[dict]:
    chunks = []
    for path in iter_documents(knowledge_dir):
        content = extract_text(path)
        source = str(path.relative_to(BASE_DIR)).replace("\\", "/") if path.is_relative_to(BASE_DIR) else str(path).replace("\\", "/")
        for index, text in enumerate(chunk_text(content, chunk_size, overlap)):
            digest = hashlib.sha1(f"{source}:{index}:{text}".encode()).hexdigest()
            chunks.append({"id": digest, "source": source, "text": text, "chunk_index": index})

    try:
        collection = _chroma_collection()
    except RuntimeError:
        return chunks
    if collection.count():
        collection.delete(ids=collection.get(include=[])["ids"])
    if chunks:
        collection.add(
            ids=[chunk["id"] for chunk in chunks],
            documents=[chunk["text"] for chunk in chunks],
            metadatas=[{"source": chunk["source"], "chunk_index": chunk["chunk_index"]} for chunk in chunks],
        )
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
    result = collection.query(query_texts=[query], n_results=top_k)
    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    return [{"text": text, "source": meta.get("source", "unknown"), "chunk_index": meta.get("chunk_index", 0)} for text, meta in zip(documents, metadatas)]