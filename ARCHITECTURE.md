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
    H --> I[(Persistent Chroma DB)]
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
4. Run `python -m ChatBot.ingest`, or call `POST /ingest` after starting the API.
5. Chroma persists embeddings and metadata in `ChatBot/data/chroma/`; the legacy JSON export remains in `ChatBot/data/knowledge_index.json`.
6. Each `/chat` request embeds the question, performs cosine similarity search, and adds the top chunks to the existing Gemini prompt.

Audio/video transcription uses the `base` Whisper model by default and may require FFmpeg. Change it with `WHISPER_MODEL`.