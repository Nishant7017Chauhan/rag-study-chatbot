import pytest


@pytest.fixture(autouse=True)
def isolate_auth_and_upload_state(monkeypatch, tmp_path):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    from ChatBot import config, factory
    monkeypatch.setattr(config, "DOTENV_PATH", tmp_path / "missing.env")
    factory.close_default_services(reset=True)
    from ChatBot import auth, document_service

    with auth._auth_attempts_lock:
        auth._auth_attempts.clear()
        auth._last_auth_attempt_cleanup = 0.0
    monkeypatch.setattr(document_service, "UPLOAD_DIRECTORY", tmp_path / "user_documents")
    monkeypatch.setattr(
        document_service,
        "cleanup_orphaned_user_document_chunks",
        lambda valid_document_ids, delete=False: 0,
    )
    yield
    with auth._auth_attempts_lock:
        auth._auth_attempts.clear()
