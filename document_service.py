"""Per-user document storage, metadata, and background indexing."""

import hashlib
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import BackgroundTasks, HTTPException, UploadFile

try:
    from ChatBot.config import BASE_DIR
    from ChatBot.document_extractors import (
        OCR_ENABLED,
        SUPPORTED_EXTENSIONS,
        is_allowed_mime,
        validate_file_content,
    )
    from ChatBot.repositories import DocumentQuotaExceeded, SQLiteRepository
    from ChatBot.vector_store import (
        delete_all_user_document_chunks,
        delete_uploaded_document_chunks,
        cleanup_orphaned_user_document_chunks,
        index_uploaded_document,
        set_uploaded_document_status,
    )
except ImportError:  # pragma: no cover
    from config import BASE_DIR
    from document_extractors import (
        OCR_ENABLED,
        SUPPORTED_EXTENSIONS,
        is_allowed_mime,
        validate_file_content,
    )
    from repositories import DocumentQuotaExceeded, SQLiteRepository
    from vector_store import (
        delete_all_user_document_chunks,
        delete_uploaded_document_chunks,
        cleanup_orphaned_user_document_chunks,
        index_uploaded_document,
        set_uploaded_document_status,
    )

logger = logging.getLogger(__name__)
ALLOWED_EXTENSIONS = frozenset(SUPPORTED_EXTENSIONS)
ALLOWED_TYPES = ", ".join(sorted(extension.removeprefix(".").upper() for extension in ALLOWED_EXTENSIONS))
MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "20"))
if MAX_UPLOAD_SIZE_MB < 1:
    raise RuntimeError("MAX_UPLOAD_SIZE_MB must be a positive integer.")
MAX_UPLOAD_SIZE = MAX_UPLOAD_SIZE_MB * 1024 * 1024
MAX_DOCS_PER_USER = int(os.getenv("MAX_DOCS_PER_USER", "20"))
if MAX_DOCS_PER_USER < 1:
    raise RuntimeError("MAX_DOCS_PER_USER must be a positive integer.")
MAX_USER_STORAGE_MB = int(os.getenv("MAX_USER_STORAGE_MB", "100"))
if MAX_USER_STORAGE_MB < 1:
    raise RuntimeError("MAX_USER_STORAGE_MB must be a positive integer.")
MAX_USER_STORAGE_BYTES = MAX_USER_STORAGE_MB * 1024 * 1024
UPLOAD_DIRECTORY = Path(
    os.getenv("DOCUMENT_UPLOAD_DIR", Path(BASE_DIR) / "data" / "user_documents")
)
_cleanup_flag = os.getenv("ENABLE_ORPHAN_CLEANUP", "false").strip().casefold()
if _cleanup_flag not in {"true", "false"}:
    raise RuntimeError("ENABLE_ORPHAN_CLEANUP must be true or false.")
ENABLE_ORPHAN_CLEANUP = _cleanup_flag == "true"
STAGING_FILE_GRACE_SECONDS = 300
_repository = SQLiteRepository()


def _clean_filename(filename: str | None) -> str:
    """Prevent client-supplied path segments from controlling storage names."""
    return (filename or "").replace("\\", "/").rsplit("/", 1)[-1].strip()


def _save_failed_document(user_id: str, filename: str, size: int, reason: str) -> dict:
    """Keep rejected upload metadata visible without preserving an invalid file."""
    document = {
        "id": str(uuid.uuid4()),
        "filename": filename,
        "size": size,
        "status": "failed",
        "error": reason,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "duplicate": False,
    }
    _repository.save_failed_document(
        document["id"],
        user_id,
        filename,
        size,
        reason,
        document["created_at"],
    )
    return document


def _validate_file(path: Path, extension: str, mime_type: str | None) -> None:
    """Check declared MIME and actual file structure before extraction."""
    if not is_allowed_mime(extension, mime_type):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported MIME type for {extension}. Supported extensions: {ALLOWED_TYPES}.",
        )
    try:
        validate_file_content(path, extension)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


async def _stage_upload(upload: UploadFile, user_id: str) -> dict:
    """Validate and hash uploads before they become durable user documents."""
    filename = _clean_filename(upload.filename)
    extension = Path(filename).suffix.lower()
    if not filename or extension not in ALLOWED_EXTENSIONS:
        reason = f"Unsupported file type. Supported types: {ALLOWED_TYPES}."
        failed = _save_failed_document(user_id, filename or "unnamed file", upload.size or 0, reason)
        await upload.close()
        return {"failed_document": failed, "status_code": 415, "detail": reason}

    if not is_allowed_mime(extension, upload.content_type):
        reason = f"Unsupported MIME type for {extension}. Supported extensions: {ALLOWED_TYPES}."
        failed = _save_failed_document(user_id, filename, upload.size or 0, reason)
        await upload.close()
        return {"failed_document": failed, "status_code": 415, "detail": reason}

    user_directory = UPLOAD_DIRECTORY / user_id
    user_directory.mkdir(parents=True, exist_ok=True)
    temporary_path = user_directory / f".{uuid.uuid4().hex}.part"
    digest = hashlib.sha256()
    size = 0
    try:
        with temporary_path.open("wb") as output:
            while True:
                block = await upload.read(64 * 1024)
                if not block:
                    break
                size += len(block)
                if size > MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail=f"{filename} exceeds the {MAX_UPLOAD_SIZE_MB} MB file-size limit.",
                    )
                digest.update(block)
                output.write(block)
        if size == 0:
            raise HTTPException(status_code=400, detail=f"{filename} is empty.")
        _validate_file(temporary_path, extension, upload.content_type)
    except HTTPException as exc:
        temporary_path.unlink(missing_ok=True)
        failed = _save_failed_document(
            user_id, filename, upload.size if upload.size is not None else size, str(exc.detail)
        )
        return {"failed_document": failed, "status_code": exc.status_code, "detail": str(exc.detail)}
    finally:
        await upload.close()

    return {
        "filename": filename,
        "extension": extension,
        "file_size": size,
        "sha256": digest.hexdigest(),
        "temporary_path": temporary_path,
        "user_directory": user_directory,
        "user_id": user_id,
    }


def _public_document(row, duplicate: bool = False) -> dict:
    return {
        "id": row["id"],
        "filename": row["filename"],
        "size": row["file_size"],
        "status": row["status"],
        "error": row["error"],
        "created_at": row["created_at"],
        "duplicate": duplicate,
    }


def _register_staged_uploads(staged_files: list[dict]) -> tuple[list[dict], list[dict]]:
    """Reserve each user/content hash once so duplicates are never re-embedded."""
    try:
        return _repository.register_staged_uploads(
            staged_files,
            MAX_DOCS_PER_USER,
            MAX_USER_STORAGE_BYTES,
        )
    except DocumentQuotaExceeded as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


def _process_document(document_id: str, user_id: str, filename: str, path: str) -> None:
    """Keep slow extraction and embedding off the upload response path."""
    try:
        chunk_count = index_uploaded_document(
            document_id=document_id,
            user_id=user_id,
            filename=filename,
            path=Path(path),
        )
        if chunk_count == 0:
            if Path(path).suffix.lower() == ".pdf":
                raise ValueError("No text found in PDF; it may be scanned or image-only.")
            raise ValueError("No text found in document.")
        if not _repository.document_exists(document_id, user_id):
            delete_uploaded_document_chunks(document_id, user_id)
            return
        set_uploaded_document_status(document_id, "ready")
    except Exception as exc:
        reason = str(exc).strip() or "Document processing failed."
        _repository.set_document_status(
            document_id, user_id, "failed", reason[:500]
        )
        logger.exception("Document processing failed for document_id=%s", document_id)
        return

    _repository.set_document_status(document_id, user_id, "ready")


async def upload_documents(
    uploads: list[UploadFile], user_id: str, background_tasks: BackgroundTasks
) -> dict:
    """Accept valid files in a batch and report invalid files with persisted failed status."""
    if not uploads:
        raise HTTPException(status_code=400, detail="Select at least one document to upload.")

    staged_files = []
    failed_documents = []
    try:
        for upload in uploads:
            staged = await _stage_upload(upload, user_id)
            if staged.get("failed_document"):
                failed_documents.append(staged)
            else:
                staged_files.append(staged)
        results, queued = _register_staged_uploads(staged_files) if staged_files else ([], [])
    except Exception:
        for staged in staged_files:
            staged["temporary_path"].unlink(missing_ok=True)
        raise

    for item in queued:
        background_tasks.add_task(
            _process_document, item["id"], item["user_id"], item["filename"], item["path"]
        )
    failures = [item for item in failed_documents]
    return {
        "documents": results + [item["failed_document"] for item in failures],
        "status_code": failures[0]["status_code"] if failures else 202,
        "detail": failures[0]["detail"] if failures else None,
    }


def list_user_documents(user_id: str) -> list[dict]:
    """Scope listing in SQL so one account cannot enumerate another's uploads."""
    rows = _repository.list_user_documents(user_id)
    return [_public_document(row) for row in rows]


def _user_upload_directory(user_id: str) -> Path:
    upload_root = UPLOAD_DIRECTORY.resolve()
    user_directory = (upload_root / user_id).resolve()
    if user_directory.parent != upload_root:
        raise RuntimeError("User upload directory is outside the configured upload directory.")
    return user_directory


def _document_file_path(row, user_id: str) -> Path | None:
    if not row["file_path"]:
        return None
    user_directory = _user_upload_directory(user_id)
    path = Path(os.path.abspath(row["file_path"]))
    if user_directory not in path.parents or user_directory not in path.resolve().parents:
        raise RuntimeError("Document file is outside the user's upload directory.")
    return path


def _delete_document_record(row, user_id: str) -> None:
    path = _document_file_path(row, user_id)
    delete_uploaded_document_chunks(row["id"], user_id)
    if path is not None:
        path.unlink(missing_ok=True)
    _repository.delete_document(row["id"], user_id)


def delete_user_document(user_id: str, document_id: str) -> bool:
    """Delete an owned upload and its vector chunks; unknown or foreign IDs are hidden."""
    row = _repository.get_document_for_delete(document_id, user_id)
    if row is None:
        return False
    _delete_document_record(row, user_id)
    return True


def delete_all_user_documents(user_id: str) -> int:
    """Remove indexed uploads, stored files, and any orphan chunks/files for one account."""
    rows = _repository.get_all_user_documents(user_id)
    for row in rows:
        _delete_document_record(row, user_id)

    delete_all_user_document_chunks(user_id)
    user_directory = _user_upload_directory(user_id)
    if user_directory.exists():
        for path in user_directory.iterdir():
            if path.is_dir() and not path.is_symlink():
                raise RuntimeError("Unexpected subdirectory in user upload storage.")
            path.unlink()
        user_directory.rmdir()
    return len(rows)


def _stored_upload_files(directory: Path) -> list[Path]:
    files = []
    with os.scandir(directory) as entries:
        for entry in entries:
            path = Path(entry.path)
            if entry.is_symlink():
                if not entry.is_dir(follow_symlinks=True):
                    files.append(path)
            elif entry.is_file(follow_symlinks=False):
                files.append(path)
            elif entry.is_dir(follow_symlinks=False):
                files.extend(_stored_upload_files(path))
    return files


def cleanup_orphaned_uploads() -> tuple[int, int]:
    """Log orphan candidates by default; delete them only when explicitly enabled."""
    upload_root = Path(os.path.abspath(UPLOAD_DIRECTORY))
    removed_count = 0
    deleted_chunk_count = 0
    candidate_count = 0
    with _repository.begin_document_transaction() as transaction:
        # Serialize cleanup with upload registration, which also uses BEGIN IMMEDIATE.
        rows = transaction.get_all_documents_for_cleanup()
        valid_document_ids = {row["id"] for row in rows}
        registered_paths = {
            Path(os.path.abspath(row["file_path"]))
            for row in rows
            if row["file_path"]
        }
        failed_count = transaction.mark_processing_documents_failed()

        orphan_paths = []
        if upload_root.exists():
            if not upload_root.is_dir():
                raise RuntimeError("The configured document upload path is not a directory.")
            for path in _stored_upload_files(upload_root):
                if Path(os.path.abspath(path)) in registered_paths:
                    continue
                if path.name.endswith(".part"):
                    try:
                        is_recent_staging_file = (
                            time.time() - path.stat().st_mtime < STAGING_FILE_GRACE_SECONDS
                        )
                    except FileNotFoundError:
                        continue
                else:
                    is_recent_staging_file = False
                if is_recent_staging_file:
                    logger.info("Skipping a recently staged upload during startup cleanup: %s", path)
                    continue
                orphan_paths.append(path)

        candidate_count = len(orphan_paths)
        for path in orphan_paths:
            action = "removing" if ENABLE_ORPHAN_CLEANUP else "would remove"
            logger.warning("Startup cleanup %s orphan upload file: %s", action, path)
            if ENABLE_ORPHAN_CLEANUP:
                path.unlink(missing_ok=True)
                removed_count += 1

        chunk_candidates = cleanup_orphaned_user_document_chunks(
            valid_document_ids, delete=ENABLE_ORPHAN_CLEANUP
        )
        if chunk_candidates:
            action = "removed" if ENABLE_ORPHAN_CLEANUP else "would remove"
            logger.warning(
                "Startup cleanup %s %d orphan Chroma chunks.",
                action,
                chunk_candidates,
            )
            if ENABLE_ORPHAN_CLEANUP:
                deleted_chunk_count = chunk_candidates

    logger.info(
        "Startup cleanup (%s): %d orphan files found, %d files removed, "
        "%d orphan Chroma chunks removed, and %d documents marked failed.",
        "enabled" if ENABLE_ORPHAN_CLEANUP else "dry-run",
        candidate_count,
        removed_count,
        deleted_chunk_count,
        failed_count,
    )
    return removed_count, failed_count
