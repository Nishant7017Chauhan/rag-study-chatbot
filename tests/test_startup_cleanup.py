import threading

from fastapi.testclient import TestClient


class FakeCollection:
    def __init__(self):
        self.records = {}

    def get(self, include):
        ids = list(self.records)
        return {
            "ids": ids,
            "metadatas": [self.records[record_id] for record_id in ids],
        }

    def delete(self, ids):
        for record_id in ids:
            self.records.pop(record_id, None)


def prepare_cleanup(tmp_path, monkeypatch, delete_orphans):
    from ChatBot import database, document_service, vector_store

    database_path = tmp_path / "app.sqlite3"
    upload_root = tmp_path / "user_documents"
    monkeypatch.setattr(database, "DATABASE_PATH", database_path)
    monkeypatch.setattr(document_service, "UPLOAD_DIRECTORY", upload_root)
    monkeypatch.setattr(document_service, "ENABLE_ORPHAN_CLEANUP", delete_orphans)
    collection = FakeCollection()
    collection.records = {
        "registered:0": {"document_id": "registered"},
        "stuck:0": {"document_id": "stuck"},
        "orphan:0": {"document_id": "orphan"},
    }
    monkeypatch.setattr(vector_store, "_user_documents_collection", lambda: collection)
    monkeypatch.setattr(
        document_service,
        "cleanup_orphaned_user_document_chunks",
        vector_store.cleanup_orphaned_user_document_chunks,
    )
    database.initialize_database()

    user_id = "user-1"
    user_directory = upload_root / user_id
    user_directory.mkdir(parents=True)
    registered_file = user_directory / "registered.txt"
    registered_file.write_text("registered", encoding="utf-8")
    stuck_file = user_directory / "stuck.txt"
    stuck_file.write_text("interrupted upload", encoding="utf-8")
    orphan_file = user_directory / "orphan.txt"
    orphan_file.write_text("orphan", encoding="utf-8")
    orphan_user_file = upload_root / "orphan-user" / "orphan.txt"
    orphan_user_file.parent.mkdir()
    orphan_user_file.write_text("orphan user file", encoding="utf-8")
    active_upload = user_directory / ".active.part"
    active_upload.write_text("currently staged", encoding="utf-8")

    with database.get_connection() as connection:
        connection.execute(
            "INSERT INTO users (id, email, password_hash, created_at) "
            "VALUES (?, ?, ?, ?)",
            (user_id, "user@example.com", "unused", "test"),
        )
        connection.executemany(
            "INSERT INTO documents "
            "(id, user_id, filename, file_path, file_size, sha256, status, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    "registered",
                    user_id,
                    registered_file.name,
                    str(registered_file),
                    registered_file.stat().st_size,
                    "registered-hash",
                    "ready",
                    "test",
                ),
                (
                    "stuck",
                    user_id,
                    stuck_file.name,
                    str(stuck_file),
                    stuck_file.stat().st_size,
                    "stuck-hash",
                    "processing",
                    "test",
                ),
            ],
        )
        connection.commit()

    return (
        database,
        document_service,
        upload_root,
        registered_file,
        stuck_file,
        orphan_file,
        orphan_user_file,
        active_upload,
        collection,
    )


def test_startup_dry_run_logs_orphans_and_fails_interrupted_documents(
    tmp_path, monkeypatch, caplog
):
    from ChatBot import api

    (
        database,
        _,
        _,
        registered_file,
        stuck_file,
        orphan_file,
        orphan_user_file,
        active_upload,
        collection,
    ) = prepare_cleanup(tmp_path, monkeypatch, delete_orphans=False)

    with TestClient(api.app) as client:
        assert client.get("/health").json() == {
            "status": "ok",
            "backend": "sqlite",
        }

    assert registered_file.exists()
    assert stuck_file.exists()
    assert orphan_file.exists()
    assert orphan_user_file.exists()
    assert active_upload.exists()
    assert "would remove orphan upload file" in caplog.text
    assert str(orphan_file) in caplog.text
    assert "would remove 1 orphan vector chunks" in caplog.text
    assert "orphan:0" in collection.records
    with database.get_connection() as connection:
        stuck = connection.execute(
            "SELECT status, error FROM documents WHERE id = 'stuck'"
        ).fetchone()
        assert stuck["status"] == "failed"
        assert "interrupted" in stuck["error"]
        assert connection.execute(
            "SELECT status FROM documents WHERE id = 'registered'"
        ).fetchone()["status"] == "ready"


def test_startup_deletes_orphans_only_when_enabled(tmp_path, monkeypatch):
    from ChatBot import api

    (
        _,
        _,
        _,
        registered_file,
        stuck_file,
        orphan_file,
        orphan_user_file,
        active_upload,
        collection,
    ) = prepare_cleanup(tmp_path, monkeypatch, delete_orphans=True)

    with TestClient(api.app) as client:
        assert client.get("/health").status_code == 200

    assert registered_file.exists()
    assert stuck_file.exists()
    assert not orphan_file.exists()
    assert not orphan_user_file.exists()
    assert active_upload.exists()
    assert "registered:0" in collection.records
    assert "stuck:0" in collection.records
    assert "orphan:0" not in collection.records


def test_cleanup_holds_database_write_lock_while_scanning(tmp_path, monkeypatch):
    from ChatBot import database, document_service, vector_store

    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "app.sqlite3")
    monkeypatch.setattr(document_service, "UPLOAD_DIRECTORY", tmp_path / "user_documents")
    monkeypatch.setattr(document_service, "ENABLE_ORPHAN_CLEANUP", False)
    document_service.UPLOAD_DIRECTORY.mkdir()
    database.initialize_database()
    monkeypatch.setattr(vector_store, "_user_documents_collection", lambda: FakeCollection())

    scan_started = threading.Event()
    allow_scan = threading.Event()
    writer_started = threading.Event()
    writer_acquired = threading.Event()
    errors = []
    original_scan = document_service._stored_upload_files

    def blocking_scan(root):
        scan_started.set()
        assert allow_scan.wait(timeout=5)
        return original_scan(root)

    def run_cleanup():
        try:
            document_service.cleanup_orphaned_uploads()
        except Exception as exc:
            errors.append(exc)

    def run_writer():
        try:
            writer_started.set()
            with database.get_connection() as connection:
                connection.execute("BEGIN IMMEDIATE")
                writer_acquired.set()
                connection.rollback()
        except Exception as exc:
            errors.append(exc)

    monkeypatch.setattr(document_service, "_stored_upload_files", blocking_scan)
    cleanup_thread = threading.Thread(target=run_cleanup)
    cleanup_thread.start()
    assert scan_started.wait(timeout=5)

    writer_thread = threading.Thread(target=run_writer)
    writer_thread.start()
    assert writer_started.wait(timeout=5)
    assert not writer_acquired.wait(timeout=0.1)

    allow_scan.set()
    cleanup_thread.join(timeout=5)
    writer_thread.join(timeout=5)
    assert not cleanup_thread.is_alive()
    assert not writer_thread.is_alive()
    assert writer_acquired.is_set()
    assert not errors
