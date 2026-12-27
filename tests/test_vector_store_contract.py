import os
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest


CHATBOT_DIR = Path(__file__).resolve().parents[1]
POSTGRES_SCHEMA = CHATBOT_DIR / "migrations" / "postgres" / "001_init.sql"
VECTOR_DIMENSIONS = 768


def _vector(first=0.0, second=0.0):
    vector = [0.0] * VECTOR_DIMENSIONS
    vector[0] = first
    vector[1] = second
    return vector


class FakeModels:
    def __init__(self):
        self.wrong_dimension = False
        self.calls = []

    def embed_content(self, model, contents, config=None):
        texts = [contents] if isinstance(contents, str) else contents
        self.calls.append((texts, config))
        vectors = []
        for text in texts:
            if self.wrong_dimension:
                vectors.append([1.0, 0.0, 0.0])
            elif text == "query":
                vectors.append(_vector(1.0, 0.0))
            elif text == "shared closest":
                vectors.append(_vector(0.9, 0.1))
            elif text == "user closest":
                vectors.append(_vector(1.0, 0.0))
            elif text == "other closest":
                vectors.append(_vector(1.0, 0.0))
            else:
                vectors.append(_vector(0.0, 1.0))
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=vector) for vector in vectors
            ]
        )


@pytest.fixture(params=["chroma", "postgres"])
def vector_store(request, tmp_path, monkeypatch):
    fake_models = FakeModels()
    fake_client = SimpleNamespace(models=fake_models)

    if request.param == "chroma":
        from ChatBot import vector_store as vector_store_module

        monkeypatch.setattr(
            vector_store_module,
            "DEFAULT_VECTOR_DIR",
            str(tmp_path / "chroma"),
        )
        monkeypatch.setattr(vector_store_module, "get_client", lambda: fake_client)
        monkeypatch.setattr(vector_store_module, "_collection", None)
        monkeypatch.setattr(
            vector_store_module,
            "_user_document_collection",
            None,
        )
        vector_store_module.clear_vector_cache()
        yield vector_store_module.ChromaVectorStore(), fake_models
        vector_store_module.clear_vector_cache()
        return

    test_database_url = os.environ.get("TEST_DATABASE_URL")
    if not test_database_url:
        pytest.skip("TEST_DATABASE_URL is not set")
    if test_database_url == os.environ.get("DATABASE_URL"):
        pytest.fail("TEST_DATABASE_URL must not equal DATABASE_URL")

    psycopg = pytest.importorskip("psycopg")
    pytest.importorskip("psycopg_pool")
    from ChatBot import pgvector_store
    from ChatBot.repositories.postgres_repository import PostgresRepository

    schema = f"test_{uuid.uuid4().hex}"
    admin = psycopg.connect(
        test_database_url,
        autocommit=True,
        connect_timeout=5,
    )
    try:
        admin.execute(
            psycopg.sql.SQL("CREATE SCHEMA {}").format(
                psycopg.sql.Identifier(schema)
            )
        )
        admin.execute(
            psycopg.sql.SQL("SET search_path TO {}").format(
                psycopg.sql.Identifier(schema)
            )
        )
        admin.execute(POSTGRES_SCHEMA.read_text(encoding="utf-8"))

        monkeypatch.setenv("DATABASE_URL", test_database_url)
        monkeypatch.setenv("EMBEDDING_DIMENSIONS", "768")
        monkeypatch.setattr(pgvector_store, "get_client", lambda: fake_client)
        repository = PostgresRepository(search_path=schema)
        yield pgvector_store.PgVectorStore(repository), fake_models
        repository.close()
    finally:
        admin.execute(
            psycopg.sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
                psycopg.sql.Identifier(schema)
            )
        )
        admin.close()


def _add_user_chunks(store, user_id, document_id, text, source, page_number):
    store.add_chunks(
        [{"text": text, "page_number": page_number}],
        user_id=user_id,
        document_id=document_id,
        filename=source,
    )
    store.set_uploaded_document_status(document_id, "ready")


def test_vector_store_search_contract(vector_store):
    store, fake_models = vector_store
    store.add_chunks(
        [
            {
                "id": "shared-closest",
                "source": "shared.pdf",
                "text": "shared closest",
                "chunk_index": 0,
                "page_number": 2,
            },
            {
                "id": "shared-far",
                "source": "shared.txt",
                "text": "shared far",
                "chunk_index": 1,
                "page_number": 0,
            },
        ]
    )
    _add_user_chunks(
        store,
        "user-1",
        "document-1",
        "user closest",
        "notes.pdf",
        7,
    )
    _add_user_chunks(
        store,
        "user-2",
        "document-2",
        "other closest",
        "secret.pdf",
        9,
    )

    fake_models.calls.clear()
    shared = store.search_shared_chunks("query", top_k=1)
    assert len(shared) == 1
    assert shared[0]["source"] == "shared.pdf"
    assert shared[0]["page_number"] == 2
    assert shared[0]["score"] is not None

    user = store.search_user_chunks("query", "user-1", top_k=3)
    assert user[0]["source"] == "notes.pdf"
    assert user[0]["page_number"] == 7
    assert all(chunk["source"] != "secret.pdf" for chunk in user)
    assert len(fake_models.calls) == 1


def test_vector_store_delete_contract(vector_store):
    store, _ = vector_store
    store.add_chunks(
        [
            {
                "id": "shared",
                "source": "shared.txt",
                "text": "shared far",
                "chunk_index": 0,
                "page_number": 0,
            }
        ]
    )
    _add_user_chunks(
        store,
        "user-1",
        "document-1",
        "user closest",
        "notes.pdf",
        7,
    )
    _add_user_chunks(
        store,
        "user-2",
        "document-2",
        "other closest",
        "secret.pdf",
        9,
    )

    assert store.delete_chunks_by_document("document-1", "user-1") == 1
    assert all(
        chunk["source"] != "notes.pdf"
        for chunk in store.search_user_chunks("query", "user-1", top_k=3)
    )
    assert store.delete_chunks_by_user("user-2") == 1
    assert all(
        chunk["source"] != "secret.pdf"
        for chunk in store.search_user_chunks("query", "user-2", top_k=3)
    )


def test_postgres_wrong_embedding_dimension_fails_clearly(vector_store):
    store, fake_models = vector_store
    if store.__class__.__name__ != "PgVectorStore":
        pytest.skip("Wrong-dimension validation is PostgreSQL-specific")

    fake_models.wrong_dimension = True
    with pytest.raises(RuntimeError, match="Embedding dimension mismatch"):
        store.add_chunks(
            [
                {
                    "id": "bad",
                    "source": "bad.txt",
                    "text": "bad",
                    "chunk_index": 0,
                    "page_number": 0,
                }
            ]
        )
