from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from typing import Iterator


class DocumentQuotaExceeded(Exception):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class UserRepository(ABC):
    @abstractmethod
    def initialize_database(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def create_user(
        self, user_id: str, email: str, password_hash: str, created_at: str
    ) -> bool:
        raise NotImplementedError

    @abstractmethod
    def get_user_credentials(self, email: str) -> dict | None:
        raise NotImplementedError

    @abstractmethod
    def get_user_by_id(self, user_id: str) -> dict | None:
        raise NotImplementedError

    @abstractmethod
    def get_user_by_email(self, email: str) -> dict | None:
        raise NotImplementedError

    @abstractmethod
    def is_email_verified(self, user_id: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def set_email_verified(self, user_id: str, verified: bool = True) -> bool:
        raise NotImplementedError


class EmailVerificationTokenRepository(ABC):
    @abstractmethod
    def create_verification_token(self, user_id: str, ttl_hours: int = 24) -> str:
        raise NotImplementedError

    @abstractmethod
    def consume_verification_token(self, raw_token: str) -> str | None:
        raise NotImplementedError


class ChatSessionRepository(ABC):
    @abstractmethod
    def get_user_sessions(self, user_id: str) -> dict[str, list[str]]:
        raise NotImplementedError

    @abstractmethod
    def get_session(self, user_id: str, session_id: str) -> list[str] | None:
        raise NotImplementedError

    @abstractmethod
    def save_session(
        self, user_id: str, session_id: str, messages: list[str]
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def delete_session(self, user_id: str, session_id: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def delete_all_sessions(self, user_id: str) -> int:
        raise NotImplementedError


class DocumentTransaction(ABC):
    @abstractmethod
    def get_all_documents_for_cleanup(self) -> list[dict]:
        raise NotImplementedError

    @abstractmethod
    def mark_processing_documents_failed(self) -> int:
        raise NotImplementedError


class DocumentRepository(ABC):
    @abstractmethod
    def save_failed_document(
        self,
        document_id: str,
        user_id: str,
        filename: str,
        size: int,
        reason: str,
        created_at: str,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def register_staged_uploads(
        self,
        staged_files: list[dict],
        max_docs_per_user: int,
        max_user_storage_bytes: int,
    ) -> tuple[list[dict], list[dict]]:
        raise NotImplementedError

    @abstractmethod
    def document_exists(self, document_id: str, user_id: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def set_document_status(
        self,
        document_id: str,
        user_id: str,
        status: str,
        error: str | None = None,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def list_user_documents(self, user_id: str) -> list[dict]:
        raise NotImplementedError

    @abstractmethod
    def get_document_for_delete(
        self, document_id: str, user_id: str
    ) -> dict | None:
        raise NotImplementedError

    @abstractmethod
    def delete_document(self, document_id: str, user_id: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_all_user_documents(self, user_id: str) -> list[dict]:
        raise NotImplementedError

    @abstractmethod
    def begin_document_transaction(self) -> AbstractContextManager[DocumentTransaction]:
        raise NotImplementedError


class UserDataRepository(ABC):
    @abstractmethod
    def delete_user_account(self, user_id: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def delete_all_user_data(self, user_id: str) -> bool:
        raise NotImplementedError


class Repository(
    UserRepository,
    EmailVerificationTokenRepository,
    ChatSessionRepository,
    DocumentRepository,
    UserDataRepository,
):
    pass
