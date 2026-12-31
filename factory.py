"""Select the active repository and vector-store implementations."""

import logging
import threading

try:
    from ChatBot.config import get_environment_value
except ImportError:  # pragma: no cover
    from config import get_environment_value


_ACTIVE_BACKEND = "sqlite"
logger = logging.getLogger(__name__)
_services_lock = threading.RLock()
_default_services = None
_default_services_error = None
_postgres_validation_done = False


def active_backend_name() -> str:
    return _ACTIVE_BACKEND


def _validate_postgres_backend(repository, vector_store) -> None:
    global _postgres_validation_done

    if _postgres_validation_done:
        return

    try:
        vector_store.validate_dimensions()
        repository.validate_database()
        _postgres_validation_done = True
    except RuntimeError as exc:
        if exc.__class__.__name__ == "PoolTimeout":
            logger.error(
                "Postgres backend unavailable; connection error class=%s",
                exc.__class__.__name__,
            )
            raise RuntimeError(
                "Postgres backend unavailable. Check the database connection "
                "and SUPABASE_SETUP.md."
            ) from None
        message = str(exc)
        if "SUPABASE_SETUP.md" in message:
            raise
        raise RuntimeError(
            "Postgres embedding dimensions are invalid. "
            "Set EMBEDDING_DIMENSIONS=768."
        ) from None
    except Exception as exc:
        logger.error(
            "Postgres backend unavailable; connection error class=%s",
            exc.__class__.__name__,
        )
        raise RuntimeError(
            "Postgres backend unavailable. Check the database connection "
            "and SUPABASE_SETUP.md."
        ) from None


def create_default_services():
    global _ACTIVE_BACKEND, _default_services, _default_services_error

    with _services_lock:
        if _default_services is not None:
            return _default_services
        if _default_services_error is not None:
            raise _default_services_error

        try:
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
            else:
                try:
                    from ChatBot.repositories import SQLiteRepository
                    from ChatBot.vector_store import ChromaVectorStore
                except ImportError:  # pragma: no cover
                    from repositories import SQLiteRepository
                    from vector_store import ChromaVectorStore
                _ACTIVE_BACKEND = "sqlite"
                repository = SQLiteRepository()
                vector_store = ChromaVectorStore()

            # Hold a single process-wide set of services; no later module call rebuilds it.
            _default_services = (repository, vector_store)
            return _default_services
        except Exception as exc:
            if isinstance(exc, RuntimeError):
                _default_services_error = exc
            else:
                _default_services_error = RuntimeError(
                    "Service initialization failed."
                )
            raise


def close_default_services(reset: bool = True) -> None:
    """Close the cached repository/pool, optionally resetting service state."""
    global _ACTIVE_BACKEND, _default_services, _default_services_error
    global _postgres_validation_done

    with _services_lock:
        if _default_services is not None:
            repository = _default_services[0]
            close = getattr(repository, "close", None)
            if close is not None:
                close()
        if reset:
            _default_services = None
            _default_services_error = None
            _postgres_validation_done = False
            _ACTIVE_BACKEND = "sqlite"
