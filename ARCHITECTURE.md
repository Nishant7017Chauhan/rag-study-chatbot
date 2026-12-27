# Multimodal RAG flow

Put source files anywhere under `ChatBot/data/`, or set `KNOWLEDGE_DIR` to another folder. Supported inputs are Markdown, text, JSON, CSV, HTML/XML, DOCX, PDF, and common audio/video formats.

```mermaid
flowchart LR
    A[Files in KNOWLEDGE_DIR] --> B[Recursive scanner]
    B --> C{File type}
    C -->|text formats| D[Text extractor]
    C -->|PDF| E[pypdf extractor]
    C -->|audio/video| F[faster-whisper transcription]
    D --> G[Normalize and chunk]
    E --> G
    F --> G
    G --> H[Gemini embeddings]
    H --> I[(Chroma or pgvector)]
    Q[User question] --> J[Question embedding]
    J --> I
    I --> K[Top-k chunks and sources]
    K --> L[RAG prompt]
    L --> M[Gemini chat model]
    M --> N[FastAPI response]
```

## Runtime flow

1. Place files in `ChatBot/data/` (including subfolders such as `knowledge/` or `HTML/`).
2. Install dependencies with `pip install -r ChatBot/requirements.txt`.
3. Set `GEMINI_API_KEY` or add it to `ChatBot/.env`.
4. Run `python -m ChatBot.ingest`, or call `POST /ingest` with an admin bearer token. Set the comma-separated admin email allowlist with `ADMIN_EMAILS`; overlapping API ingests are rejected.
5. Without `DATABASE_URL`, Chroma persists embeddings and metadata in `ChatBot/data/chroma/`; the legacy JSON export remains in `ChatBot/data/knowledge_index.json`.
6. Each `/chat` request embeds the question, performs cosine similarity search, and adds the top chunks to the existing Gemini prompt.

When `DATABASE_URL` is set, the factory selects PostgreSQL repositories and the pgvector store. PostgreSQL metadata and embeddings are stored in the schema applied manually from `ChatBot/migrations/postgres/001_init.sql`; the app does not create or alter tables on startup. Shared knowledge ingest uses pgvector directly and does not depend on a local Chroma folder or `knowledge_index.json`.

Audio/video transcription uses the `base` Whisper model by default and may require FFmpeg. Change it with `WHISPER_MODEL`.

## User document uploads

The web UI supports account creation and sign-in. Set a strong, random `AUTH_SECRET_KEY` (at least 32 characters) in `ChatBot/.env` or the process environment before using auth; do not commit it. The API signs 12-hour HS256 bearer tokens and hashes passwords with PBKDF2-HMAC-SHA256. Passwords must be at least 8 characters. Login and registration share a limit of five attempts per minute per peer IP and normalized email; failed login uses the same response for unknown accounts and incorrect passwords. This in-memory limiter is per process. Without `DATABASE_URL`, accounts and document metadata are stored in `data/app.sqlite3`. With `DATABASE_URL`, they are stored in PostgreSQL. Original files are stored under `data/user_documents/`. Database files and upload files are ignored by git.

`POST /api/documents/upload` accepts one or more `files` form fields and returns while extraction and embedding continue in a background task. On startup, orphan files and vector chunks are logged but not deleted by default; set `ENABLE_ORPHAN_CLEANUP=true` to enable deletion. Recently staged `.part` files are skipped, and cleanup uses the active repository's transaction while comparing rows and removing orphans to avoid racing upload registration. Documents left in `processing` are marked failed. `GET /api/documents` lists only the signed-in user's documents and their `processing`, `ready`, or `failed` status. `GET /api/documents/supported-types` is the source of truth for the UI picker. Supported uploads are PDF, legacy DOC, DOCX, PPTX, XLSX, CSV, UTF-8 TXT, Markdown, HTML, JSON, RTF, XML, and the audio/video formats listed in `document_extractors.py`; the default per-file limit is 20 MB. Per-user limits default to 20 stored documents and 100 MB total storage; duplicate uploads do not consume quota. Exceeding the document count returns 429, and exceeding total storage returns 413. PNG/JPG/JPEG uploads are enabled only when `OCR_ENABLED=true`. Same-user files with the same SHA-256 hash are returned as duplicates and are not embedded again. Invalid/unsupported uploads are listed as failed with their validation reason.

`DELETE /api/documents/{document_id}` removes an owned upload, its original file, and its Chroma chunks. `DELETE /api/auth/me` removes the signed-in account, all its documents/chunks, and its chat history.

Uploads use the existing Gemini `gemini-embedding-001` embedding model. Without `DATABASE_URL`, a separate persistent Chroma collection (`project_user_documents` by default) stores user chunks. With `DATABASE_URL`, pgvector stores them in the `chunks` table. Chunks use a whitespace-token approximation of 800 tokens with 100-token overlap. PDF pages and PPTX slides retain their source number; other documents use page number `0` when a page is not available. Retrieval filters user chunks by the authenticated `user_id`.

The extractor registry is in `document_extractors.py`. XLSX uses `openpyxl`, HTML uses BeautifulSoup, and RTF uses `striprtf`. Legacy DOC conversion requires LibreOffice installed locally (or `LIBREOFFICE_PATH` set to its executable). Optional image OCR uses the `pytesseract` Python package plus the Tesseract OCR system executable; set `OCR_ENABLED=true` and `TESSERACT_CMD` if the executable is not on `PATH`. Scanned PDFs currently fail with a clear no-text reason; image OCR is for standalone image uploads.

`/chat` returns legacy `sources` labels plus structured `citations` with the source filename and page or slide number when available. The chat UI displays these citations under each answer. Shared PDF and PPTX indexing retains page/slide metadata; set `TOP_K` to configure the number of shared and per-user chunks retrieved per chat turn (default 4).

Optional environment settings: `APP_DATABASE_PATH`, `DATABASE_URL`, `EMBEDDING_DIMENSIONS`, `DOCUMENT_UPLOAD_DIR`, `MAX_UPLOAD_SIZE_MB`, `MAX_DOCS_PER_USER`, `MAX_USER_STORAGE_MB`, `DOCUMENT_CHUNK_SIZE`, `DOCUMENT_CHUNK_OVERLAP`, `USER_DOCUMENT_COLLECTION`, `ADMIN_EMAILS`, `ENABLE_ORPHAN_CLEANUP`, and `TOP_K`.

Development responses disable browser caching for fresh UI assets. Set `APP_ENV=production` in production to preserve normal HTTP caching behavior; `APP_ENV` defaults to `development`.

## Email verification

With `REQUIRE_EMAIL_VERIFICATION=true`, registration creates the account and sends a verification link; login is rejected until the account is verified. `GET /api/auth/verify?token=...` consumes the link and redirects to `/?verify=success` or `/?verify=invalid`. `POST /api/auth/resend-verification` sends a fresh link for an unverified account. When verification is disabled, registration marks the account verified and returns an access token as before. When the flag is unset, it defaults to enabled in production and disabled otherwise.

The `users.email_verified` column records verification, while `email_verification_tokens` stores token hashes, expiry, and use timestamps. Tokens are SHA-256 hashes, are single-use, and expire after 24 hours. Verification and resend responses stay generic, and resend/login/register requests share the per-peer-IP and normalized-email rate limit. `/ingest` remains restricted to verified users on the admin allowlist.

Email security scanners may open verification links before the user does, consuming them early. Users can request a fresh link with the resend action.

Example API flow (replace placeholders with actual values):

```bash
curl -X POST http://127.0.0.1:8000/api/auth/register \
  -H "Content-Type: application/json" \
  -d '{"email":"you@example.com","password":"a-long-password"}'

curl -X POST http://127.0.0.1:8000/api/documents/upload \
  -H "Authorization: Bearer YOUR_ACCESS_TOKEN" \
  -F "files=@./sample.pdf" \
  -F "files=@./notes.txt"

curl http://127.0.0.1:8000/api/documents \
  -H "Authorization: Bearer YOUR_ACCESS_TOKEN"
```