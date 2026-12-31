import sys
from types import ModuleType

import pytest

from ChatBot import config, factory


def test_no_database_url_uses_sqlite_and_chroma(tmp_path, monkeypatch):
    factory.close_default_services()
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(config, "DOTENV_PATH", tmp_path / "missing.env")
    monkeypatch.setattr(factory, "_ACTIVE_BACKEND", "sqlite")

    repository, vector_store = factory.create_default_services()

    assert repository.__class__.__name__ == "SQLiteRepository"
    assert vector_store.__class__.__name__ == "ChromaVectorStore"
    assert factory.active_backend_name() == "sqlite"


def test_no_database_url_returns_same_cached_services(tmp_path, monkeypatch):
    factory.close_default_services()
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(config, "DOTENV_PATH", tmp_path / "missing.env")

    first = factory.create_default_services()
    second = factory.create_default_services()

    assert first is second
    assert first[0] is second[0]
    assert first[1] is second[1]


def test_postgres_pool_is_created_once_across_module_calls(monkeypatch):
    factory.close_default_services()
    monkeypatch.setenv("DATABASE_URL", "postgresql://test")

    repository_module = ModuleType("ChatBot.repositories.postgres_repository")
    vector_store_module = ModuleType("ChatBot.pgvector_store")
    constructions = {"repository": 0, "vector_store": 0}

    class FakePostgresRepository:
        def __init__(self):
            constructions["repository"] += 1

        def validate_database(self):
            return None

        def close(self):
            return None

    class FakePgVectorStore:
        def __init__(self, repository):
            constructions["vector_store"] += 1
            self.repository = repository

        def validate_dimensions(self):
            return None

    repository_module.PostgresRepository = FakePostgresRepository
    vector_store_module.PgVectorStore = FakePgVectorStore
    monkeypatch.setitem(
        sys.modules,
        "ChatBot.repositories.postgres_repository",
        repository_module,
    )
    monkeypatch.setitem(sys.modules, "ChatBot.pgvector_store", vector_store_module)

    first_repository, first_store = factory.create_default_services()
    second_repository, second_store = factory.create_default_services()

    assert first_repository is second_repository
    assert first_store is second_store
    assert constructions == {"repository": 1, "vector_store": 1}


@pytest.mark.parametrize("use_dotenv", [False, True])
def test_database_url_uses_postgres_and_pgvector(
    tmp_path, monkeypatch, use_dotenv
):
    factory.close_default_services()
    if use_dotenv:
        monkeypatch.delenv("DATABASE_URL", raising=False)
        dotenv_path = tmp_path / ".env"
        dotenv_path.write_text(
            "DATABASE_URL=postgresql://test\r\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(config, "DOTENV_PATH", dotenv_path)
    else:
        monkeypatch.setenv("DATABASE_URL", "postgresql://test")
    monkeypatch.setattr(factory, "_ACTIVE_BACKEND", "sqlite")

    repository_module = ModuleType("ChatBot.repositories.postgres_repository")
    vector_store_module = ModuleType("ChatBot.pgvector_store")

    class FakePostgresRepository:
        def __init__(self):
            self.validated = False

        def validate_database(self):
            self.validated = True

    class FakePgVectorStore:
        def __init__(self, repository):
            self.repository = repository
            self.dimensions_validated = False

        def validate_dimensions(self):
            self.dimensions_validated = True

    repository_module.PostgresRepository = FakePostgresRepository
    vector_store_module.PgVectorStore = FakePgVectorStore
    monkeypatch.setitem(
        sys.modules,
        "ChatBot.repositories.postgres_repository",
        repository_module,
    )
    monkeypatch.setitem(sys.modules, "ChatBot.pgvector_store", vector_store_module)

    repository, vector_store = factory.create_default_services()

    assert repository.validated
    assert vector_store.dimensions_validated
    assert vector_store.repository is repository
    assert factory.active_backend_name() == "postgres"
