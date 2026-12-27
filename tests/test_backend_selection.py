import sys
from types import ModuleType

from ChatBot import factory


def test_no_database_url_uses_sqlite_and_chroma(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(factory, "_ACTIVE_BACKEND", "sqlite")

    repository, vector_store = factory.create_default_services()

    assert repository.__class__.__name__ == "SQLiteRepository"
    assert vector_store.__class__.__name__ == "ChromaVectorStore"
    assert factory.active_backend_name() == "sqlite"


def test_database_url_uses_postgres_and_pgvector(monkeypatch):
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
