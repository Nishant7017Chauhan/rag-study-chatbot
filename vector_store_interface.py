from abc import ABC, abstractmethod
from pathlib import Path


class VectorStore(ABC):
    @property
    @abstractmethod
    def is_index_persistent(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def load_shared_chunks(self) -> list[dict]:
        raise NotImplementedError

    @abstractmethod
    def add_chunks(
        self,
        chunks: list[dict],
        *,
        user_id: str | None = None,
        document_id: str | None = None,
        filename: str | None = None,
    ) -> int:
        raise NotImplementedError

    @abstractmethod
    def search_shared_chunks(self, query: str, top_k: int = 3) -> list[dict]:
        raise NotImplementedError

    @abstractmethod
    def search_user_chunks(
        self, query: str, user_id: str, top_k: int = 3
    ) -> list[dict]:
        raise NotImplementedError

    @abstractmethod
    def delete_chunks_by_document(
        self, document_id: str, user_id: str
    ) -> int:
        raise NotImplementedError

    @abstractmethod
    def delete_chunks_by_user(self, user_id: str) -> int:
        raise NotImplementedError

    @abstractmethod
    def set_uploaded_document_status(
        self, document_id: str, status: str
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def cleanup_orphaned_user_document_chunks(
        self, valid_document_ids: set[str], delete: bool = False
    ) -> int:
        raise NotImplementedError

    @abstractmethod
    def index_uploaded_document(
        self, document_id: str, user_id: str, filename: str, path: Path
    ) -> int:
        raise NotImplementedError

    @abstractmethod
    def build_vector_index(
        self,
        knowledge_dir: str | None = None,
        chunk_size: int = 400,
        overlap: int = 80,
    ) -> list[dict]:
        raise NotImplementedError

    @abstractmethod
    def iter_documents(self, knowledge_dir: str | None = None) -> list[Path]:
        raise NotImplementedError

    @abstractmethod
    def default_knowledge_dir(self) -> str:
        raise NotImplementedError
