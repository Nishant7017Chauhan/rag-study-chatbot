"""Select the active repository and vector-store implementations."""

try:
    from ChatBot.config import get_environment_value
except ImportError:  # pragma: no cover
    from config import get_environment_value


_ACTIVE_BACKEND = "sqlite"


def active_backend_name() -> str:
    return _ACTIVE_BACKEND


def _validate_postgres_backend(repository, vector_store) -> None:
    try:
        vector_store.validate_dimensions()
        repository.validate_database()
    except RuntimeError as exc:
        message = str(exc)
        if "SUPABASE_SETUP.md" in message:
            raise
        raise RuntimeError(
            "Postgres embedding dimensions are invalid. "
            "Set EMBEDDING_DIMENSIONS=768."
        ) from None
    except Exception:
        raise RuntimeError(
            "Postgres backend unavailable. Check the database connection "
            "and SUPABASE_SETUP.md."
        ) from None


def create_default_services():
    global _ACTIVE_BACKEND

    if get_environment_value("DATABASE_URL"):
        try:
            from ChatBot.repositories.postgres_repository import PostgresRepository
            from ChatBot.pgvector_store import PgVectorStore
        except ImportError:
            try:
                from repositories.postgres_repository import PostgresRepository
                from pgvector_store import PgVectorStore
            except ImportError:
                raise RuntimeError(
                    "Postgres backend unavailable. Install "
                    "psycopg[binary,pool]."
                ) from None

        repository = PostgresRepository()
        vector_store = PgVectorStore(repository)
        _validate_postgres_backend(repository, vector_store)
        _ACTIVE_BACKEND = "postgres"
        return repository, vector_store

    try:
        from ChatBot.repositories import SQLiteRepository
        from ChatBot.vector_store import ChromaVectorStore
    except ImportError:  # pragma: no cover
        from repositories import SQLiteRepository
        from vector_store import ChromaVectorStore
    _ACTIVE_BACKEND = "sqlite"
    return SQLiteRepository(), ChromaVectorStore()
