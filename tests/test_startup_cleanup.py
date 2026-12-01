from fastapi.testclient import TestClient


def test_startup_removes_orphan_files_and_fails_interrupted_documents(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_DATABASE_PATH", str(tmp_path / "app.sqlite3"))
    from ChatBot import api, database, document_service

    database_path = tmp_path / "app.sqlite3"
    upload_root = tmp_path / "user_documents"
    monkeypatch.setattr(database, "DATABASE_PATH", database_path)
    monkeypatch.setattr(document_service, "UPLOAD_DIRECTORY", upload_root)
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

    with TestClient(api.app) as client:
        assert client.get("/health").json() == {"status": "ok"}

    assert registered_file.exists()
    assert stuck_file.exists()
    assert not orphan_file.exists()
    assert not orphan_user_file.exists()
    with database.get_connection() as connection:
        stuck = connection.execute(
            "SELECT status, error FROM documents WHERE id = 'stuck'"
        ).fetchone()
        assert stuck["status"] == "failed"
        assert "interrupted" in stuck["error"]
        assert connection.execute(
            "SELECT status FROM documents WHERE id = 'registered'"
        ).fetchone()["status"] == "ready"
