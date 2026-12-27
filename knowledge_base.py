import json
from pathlib import Path

try:
    from ChatBot.factory import create_default_services
except ImportError:  # pragma: no cover - fallback for direct script execution
    from factory import create_default_services


_vector_store = create_default_services()[1]
DEFAULT_KNOWLEDGE_DIR = _vector_store.default_knowledge_dir()
DEFAULT_INDEX_PATH = str(Path(DEFAULT_KNOWLEDGE_DIR).parent / "knowledge_index.json")


def build_vector_index(
    knowledge_dir: str | None = None,
    chunk_size: int = 400,
    overlap: int = 80,
) -> list[dict]:
    return _vector_store.build_vector_index(knowledge_dir, chunk_size, overlap)


def iter_documents(knowledge_dir: str | None = None) -> list[Path]:
    return _vector_store.iter_documents(knowledge_dir)


def build_index(knowledge_dir: str | None = None, index_path: str | None = None, chunk_size: int = 400, overlap: int = 80, force: bool = False):
    chunks = build_vector_index(knowledge_dir, chunk_size, overlap)

    if _vector_store.is_index_persistent:
        return chunks

    output_path = Path(index_path or DEFAULT_INDEX_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(chunks, indent=2), encoding="utf-8")
    return chunks


def load_index(index_path: str | None = None):
    if _vector_store.is_index_persistent:
        return _vector_store.load_shared_chunks()

    path = Path(index_path or DEFAULT_INDEX_PATH)
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []


def ensure_index(knowledge_dir: str | None = None, index_path: str | None = None, chunk_size: int = 400, overlap: int = 80, force: bool = False):
    if _vector_store.is_index_persistent:
        if force:
            return build_index(
                knowledge_dir=knowledge_dir,
                index_path=index_path,
                chunk_size=chunk_size,
                overlap=overlap,
                force=force,
            )
        chunks = load_index(index_path)
        return chunks or build_index(
            knowledge_dir=knowledge_dir,
            index_path=index_path,
            chunk_size=chunk_size,
            overlap=overlap,
            force=force,
        )

    path = Path(index_path or DEFAULT_INDEX_PATH)
    if force or not path.exists():
        return build_index(knowledge_dir=knowledge_dir, index_path=index_path, chunk_size=chunk_size, overlap=overlap, force=force)

    chunks = load_index(index_path)
    if chunks and any("page_number" not in chunk for chunk in chunks):
        return build_index(knowledge_dir=knowledge_dir, index_path=index_path, chunk_size=chunk_size, overlap=overlap, force=force)

    knowledge_path = Path(knowledge_dir or DEFAULT_KNOWLEDGE_DIR)
    if not knowledge_path.exists():
        return chunks

    index_mtime = path.stat().st_mtime if path.exists() else 0
    newest_source_mtime = 0
    for document_path in iter_documents(knowledge_dir):
        newest_source_mtime = max(newest_source_mtime, document_path.stat().st_mtime)

    if newest_source_mtime > index_mtime:
        return build_index(knowledge_dir=knowledge_dir, index_path=index_path, chunk_size=chunk_size, overlap=overlap, force=force)

    return chunks
