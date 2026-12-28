import hashlib
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from google.genai import types

try:
    from ChatBot import vector_store
    from ChatBot.config import get_client, get_environment_value
    from ChatBot.repositories.postgres_repository import PostgresRepository
    from ChatBot.vector_store_interface import VectorStore
except ImportError:  # pragma: no cover
    import vector_store
    from config import get_client, get_environment_value
    from repositories.postgres_repository import PostgresRepository
    from vector_store_interface import VectorStore


TABLE_DIMENSIONS = 768
EMBEDDING_BATCH_SIZE = 100


def _embedding_dimensions() -> int:
    raw = get_environment_value("EMBEDDING_DIMENSIONS")
    if raw is None:
        raw = "768"
    try:
        dimensions = int(raw)
    except ValueError as exc:
        raise RuntimeError("EMBEDDING_DIMENSIONS must be an integer.") from exc
    if dimensions != TABLE_DIMENSIONS:
        raise RuntimeError(
            f"EMBEDDING_DIMENSIONS must be {TABLE_DIMENSIONS} "
            "for the pgvector table."
        )
    return dimensions


def _vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(str(float(value)) for value in vector) + "]"


class PgVectorStore(VectorStore):
    def __init__(self, repository: PostgresRepository | None = None) -> None:
        self._repository = repository or PostgresRepository()

    @lru_cache(maxsize=128)
    def _embed_query_cached(
        self, query: str, dimensions: int
    ) -> list[float]:
        vectors = self._embed_texts([query], dimensions)
        return vectors[0]

    def embed_query(self, query: str) -> list[float]:
        dimensions = _embedding_dimensions()
        return self._embed_query_cached(query, dimensions)

    def validate_dimensions(self) -> None:
        _embedding_dimensions()

    def _embed_texts(
        self, texts: list[str], dimensions: int | None = None
    ) -> list[list[float]]:
        dimensions = dimensions or _embedding_dimensions()
        vectors = []
        for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
            batch = texts[start : start + EMBEDDING_BATCH_SIZE]
            response = get_client().models.embed_content(
                model=vector_store.EMBEDDING_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(
                    output_dimensionality=dimensions
                ),
            )
            embeddings = response.embeddings
            if len(embeddings) != len(batch):
                raise RuntimeError(
                    "Embedding response count does not match the requested batch."
                )
            for embedding in embeddings:
                values = list(embedding.values)
                if len(values) != dimensions:
                    raise RuntimeError(
                        f"Embedding dimension mismatch: expected {dimensions}, "
                        f"got {len(values)}."
                    )
                vectors.append(values)
        return vectors

    def add_chunks(
        self,
        chunks: list[dict],
        *,
        user_id: str | None = None,
        document_id: str | None = None,
        filename: str | None = None,
    ) -> int:
        if not chunks:
            return 0

        vectors = self._embed_texts([chunk["text"] for chunk in chunks])
        created_at = datetime.now(timezone.utc)
        rows = []
        for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
            if user_id is not None and document_id is not None:
                chunk_id = f"{document_id}:{index}"
                chunk_document_id = document_id
                chunk_user_id = user_id
                source = filename or "uploaded document"
                chunk_index = index
            else:
                chunk_id = chunk["id"]
                chunk_document_id = None
                chunk_user_id = None
                source = chunk["source"]
                chunk_index = chunk["chunk_index"]
            rows.append(
                (
                    chunk_id,
                    chunk_document_id,
                    chunk_user_id,
                    source,
                    chunk["page_number"],
                    chunk_index,
                    chunk["text"],
                    _vector_literal(vector),
                    created_at,
                )
            )

        # Insert in batches so a large document does not use one huge query.
        with self._repository.connection() as connection:
            with connection.cursor() as cursor:
                for start in range(0, len(rows), EMBEDDING_BATCH_SIZE):
                    cursor.executemany(
                        "INSERT INTO chunks "
                        "(id, document_id, user_id, source, page_number, "
                        "chunk_index, content, embedding, created_at) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector, %s)",
                        rows[start : start + EMBEDDING_BATCH_SIZE],
                    )
        return len(rows)

    def _search(
        self,
        query: str,
        top_k: int,
        *,
        user_id: str | None = None,
    ) -> list[dict]:
        vector = _vector_literal(self.embed_query(query))
        if user_id is None:
            where = "user_id IS NULL"
            params = (vector, vector, max(0, top_k))
        else:
            where = "user_id = %s"
            params = (vector, user_id, vector, max(0, top_k))

        sql = (
            "SELECT content AS text, source, page_number, chunk_index, "
            "embedding <=> %s::vector AS score FROM chunks "
            f"WHERE {where} "
            "ORDER BY embedding <=> %s::vector LIMIT %s"
        )
        with self._repository.connection() as connection:
            rows = connection.execute(sql, params).fetchall()
        return [
            {
                "text": row["text"],
                "source": row["source"],
                "chunk_index": row["chunk_index"],
                "page_number": row["page_number"],
                "score": row["score"],
            }
            for row in rows
        ]

    def search_shared_chunks(self, query: str, top_k: int = 3) -> list[dict]:
        return self._search(query, top_k)

    def search_user_chunks(
        self, query: str, user_id: str, top_k: int = 3
    ) -> list[dict]:
        return self._search(query, top_k, user_id=user_id)

    def load_shared_chunks(self) -> list[dict]:
        with self._repository.connection() as connection:
            rows = connection.execute(
                "SELECT source, content AS text, page_number, chunk_index "
                "FROM chunks WHERE user_id IS NULL "
                "ORDER BY source, chunk_index"
            ).fetchall()
        return [dict(row) for row in rows]

    @property
    def is_index_persistent(self) -> bool:
        return True

    def delete_chunks_by_document(
        self, document_id: str, user_id: str
    ) -> int:
        with self._repository.connection() as connection:
            cursor = connection.execute(
                "DELETE FROM chunks "
                "WHERE document_id = %s AND user_id = %s",
                (document_id, user_id),
            )
        return cursor.rowcount

    def delete_chunks_by_user(self, user_id: str) -> int:
        with self._repository.connection() as connection:
            cursor = connection.execute(
                "DELETE FROM chunks WHERE user_id = %s",
                (user_id,),
            )
        return cursor.rowcount

    def set_uploaded_document_status(
        self, document_id: str, status: str
    ) -> None:
        # The committed schema has no status column; status is repository metadata.
        return None

    def cleanup_orphaned_user_document_chunks(
        self, valid_document_ids: set[str], delete: bool = False
    ) -> int:
        with self._repository.connection() as connection:
            rows = connection.execute(
                "SELECT document_id FROM chunks "
                "WHERE document_id IS NOT NULL"
            ).fetchall()
            orphan_ids = {
                row["document_id"]
                for row in rows
                if row["document_id"] not in valid_document_ids
            }
            if not delete:
                return len(orphan_ids)
            cursor = connection.execute(
                "DELETE FROM chunks "
                "WHERE document_id IS NOT NULL "
                "AND NOT (document_id = ANY(%s::text[]))",
                (list(valid_document_ids),),
            )
        return cursor.rowcount

    def index_uploaded_document(
        self, document_id: str, user_id: str, filename: str, path: Path
    ) -> int:
        chunk_size = vector_store.DOCUMENT_CHUNK_SIZE
        overlap = vector_store.DOCUMENT_CHUNK_OVERLAP
        if chunk_size < 1 or overlap < 0:
            raise RuntimeError(
                "DOCUMENT_CHUNK_SIZE must be positive and "
                "DOCUMENT_CHUNK_OVERLAP cannot be negative."
            )
        if overlap >= chunk_size:
            raise RuntimeError(
                "DOCUMENT_CHUNK_OVERLAP must be smaller than "
                "DOCUMENT_CHUNK_SIZE."
            )

        chunks = []
        for page_number, page_text in vector_store.extract_document_pages(path):
            chunks.extend(
                {"text": text, "page_number": page_number}
                for text in vector_store.chunk_text(
                    page_text, chunk_size, overlap
                )
            )
        return self.add_chunks(
            chunks,
            user_id=user_id,
            document_id=document_id,
            filename=filename,
        )

    def build_vector_index(
        self,
        knowledge_dir: str | None = None,
        chunk_size: int = 400,
        overlap: int = 80,
    ) -> list[dict]:
        chunks = []
        for path in self.iter_documents(knowledge_dir):
            source = (
                str(path.relative_to(vector_store.BASE_DIR)).replace("\\", "/")
                if path.is_relative_to(vector_store.BASE_DIR)
                else str(path).replace("\\", "/")
            )
            chunk_index = 0
            for page_number, content in vector_store.extract_document_pages(path):
                for text in vector_store.chunk_text(content, chunk_size, overlap):
                    chunks.append(
                        {
                            "id": hashlib.sha1(
                                f"{source}:{chunk_index}:{text}".encode()
                            ).hexdigest(),
                            "source": source,
                            "text": text,
                            "chunk_index": chunk_index,
                            "page_number": page_number,
                        }
                    )
                    chunk_index += 1

        with self._repository.connection() as connection:
            connection.execute(
                "DELETE FROM chunks WHERE user_id IS NULL"
            )
        if chunks:
            self.add_chunks(chunks)
        return chunks

    def iter_documents(self, knowledge_dir: str | None = None) -> list[Path]:
        return vector_store.iter_documents(knowledge_dir)

    def default_knowledge_dir(self) -> str:
        return vector_store.DEFAULT_KNOWLEDGE_DIR
