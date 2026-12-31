import importlib
import sys
from contextlib import contextmanager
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


def _load_postgres_repository(monkeypatch, pool_class):
    psycopg = ModuleType("psycopg")
    psycopg_errors = ModuleType("psycopg.errors")
    psycopg_rows = ModuleType("psycopg.rows")
    psycopg_pool = ModuleType("psycopg_pool")

    class UniqueViolation(Exception):
        pass

    psycopg_errors.UniqueViolation = UniqueViolation
    psycopg_rows.dict_row = object()
    psycopg_pool.ConnectionPool = pool_class
    psycopg.errors = psycopg_errors
    psycopg.rows = psycopg_rows

    monkeypatch.setitem(sys.modules, "psycopg", psycopg)
    monkeypatch.setitem(sys.modules, "psycopg.errors", psycopg_errors)
    monkeypatch.setitem(sys.modules, "psycopg.rows", psycopg_rows)
    monkeypatch.setitem(sys.modules, "psycopg_pool", psycopg_pool)

    module_name = "ChatBot.repositories.postgres_repository"
    sys.modules.pop(module_name, None)
    module = importlib.import_module(module_name)
    return module.PostgresRepository


def test_postgres_pool_retries_failures_with_configured_timeouts(
    monkeypatch, caplog
):
    password = "test-password-do-not-log"
    database_url = (
        "postgresql://test-user:" + password
        + "@pooler.example.com:5432/test-db"
    )
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.setenv("POSTGRES_CONNECT_TIMEOUT_SECONDS", "8")
    monkeypatch.setenv("POSTGRES_POOL_TIMEOUT_SECONDS", "60")
    monkeypatch.setattr(config, "DOTENV_PATH", sys.modules[__name__].__file__)

    pool_args = {}

    class FakeConnection:
        def execute(self, sql, params=None):
            return self

        def fetchall(self):
            return [{"table_name": "users"}]

        def cursor(self):
            return self

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    class FakeError(Exception):
        sqlstate = "08001"

    class FakePool:
        def __init__(self, **kwargs):
            pool_args.update(kwargs)

        def open(self, wait, timeout):
            pool_args["open"] = (wait, timeout)
            reconnect_failed = pool_args["reconnect_failed"]
            reconnect_failed(FakeError("postgresql://hidden"))
            reconnect_failed(FakeError("password=" + password))

        @contextmanager
        def connection(self, timeout):
            pool_args["connection_timeout"] = timeout
            yield FakeConnection()

        def close(self):
            return None

    Repository = _load_postgres_repository(monkeypatch, FakePool)
    repository = Repository()

    pool = repository._get_pool()
    assert pool_args["min_size"] == 1
    assert pool_args["max_size"] == 3
    assert pool_args["kwargs"]["connect_timeout"] == 8
    assert pool_args["open"] == (True, 60)
    with repository.connection():
        pass
    assert pool_args["connection_timeout"] == 60

    assert "08001" in caplog.text
    assert database_url not in caplog.text
    assert "pooler.example.com" not in caplog.text
    assert password not in caplog.text


def test_postgres_pool_window_failure_returns_clear_startup_error(
    monkeypatch, caplog
):
    database_url = "postgresql://hidden:secret@pooler.example.com/test-db"
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.setattr(config, "DOTENV_PATH", sys.modules[__name__].__file__)

    class PoolTimeout(Exception):
        pass

    class FakePool:
        def __init__(self, **kwargs):
            pass

        def open(self, wait, timeout):
            raise PoolTimeout(database_url)

        def close(self):
            return None

    Repository = _load_postgres_repository(monkeypatch, FakePool)
    repository = Repository()

    with pytest.raises(PoolTimeout):
        repository._get_pool()

    assert database_url not in caplog.text


def test_postgres_pool_timeout_maps_to_clear_factory_error(monkeypatch, caplog):
    factory.close_default_services()
    monkeypatch.setenv("DATABASE_URL", "postgresql://hidden:secret@host/test")

    class FakePoolTimeout(Exception):
        pass

    repository_module = ModuleType("ChatBot.repositories.postgres_repository")
    vector_store_module = ModuleType("ChatBot.pgvector_store")

    class FakePostgresRepository:
        def validate_database(self):
            raise FakePoolTimeout(
                "postgresql://hidden:secret@host/test"
            )

    class FakePgVectorStore:
        def __init__(self, repository):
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

    with pytest.raises(RuntimeError, match="Postgres backend unavailable"):
        factory.create_default_services()

    assert "postgresql://" not in caplog.text
    assert "hidden" not in caplog.text
    assert "secret" not in caplog.text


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
