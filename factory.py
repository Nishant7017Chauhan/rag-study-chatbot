"""Create the current SQLite and Chroma implementations."""


def create_default_services():
    try:
        from ChatBot.repositories import SQLiteRepository
        from ChatBot.vector_store import ChromaVectorStore
    except ImportError:  # pragma: no cover
        from repositories import SQLiteRepository
        from vector_store import ChromaVectorStore
    return SQLiteRepository(), ChromaVectorStore()
