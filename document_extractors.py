"""Supported document types, MIME checks, and format-specific text extraction."""

import csv
import io
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

OCR_ENABLED = os.getenv("OCR_ENABLED", "false").strip().lower() in {"1", "true", "yes"}

MIME_TYPES = {
    ".pdf": {"application/pdf"},
    ".doc": {"application/msword"},
    ".docx": {"application/vnd.openxmlformats-officedocument.wordprocessingml.document"},
    ".pptx": {"application/vnd.openxmlformats-officedocument.presentationml.presentation"},
    ".xlsx": {"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"},
    ".csv": {"text/csv", "application/csv", "application/vnd.ms-excel"},
    ".txt": {"text/plain"},
    ".md": {"text/markdown", "text/x-markdown", "text/plain"},
    ".html": {"text/html", "application/xhtml+xml"},
    ".xml": {"application/xml", "text/xml"},
    ".json": {"application/json", "text/json", "text/plain"},
    ".rtf": {"application/rtf", "text/rtf"},
    ".mp3": {"audio/mpeg", "audio/mp3"},
    ".wav": {"audio/wav", "audio/x-wav"},
    ".m4a": {"audio/mp4", "audio/x-m4a"},
    ".aac": {"audio/aac", "audio/x-aac"},
    ".flac": {"audio/flac", "audio/x-flac"},
    ".mp4": {"video/mp4"},
    ".mov": {"video/quicktime"},
    ".mkv": {"video/x-matroska"},
    ".webm": {"video/webm", "audio/webm"},
    ".png": {"image/png"},
    ".jpg": {"image/jpeg"},
    ".jpeg": {"image/jpeg"},
}
GENERIC_MIME_TYPES = {
    "",
    "application/octet-stream",
    "application/zip",
    "application/x-zip-compressed",
    "binary/octet-stream",
}
if OCR_ENABLED:
    IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
else:
    IMAGE_EXTENSIONS = set()
SUPPORTED_EXTENSIONS = tuple(
    extension for extension in MIME_TYPES if extension not in {".png", ".jpg", ".jpeg"} or OCR_ENABLED
)
UPLOAD_EXTENSIONS = frozenset(SUPPORTED_EXTENSIONS)


class DocumentExtractionError(ValueError):
    """Describe why a supported document could not provide searchable text."""


def _read_text(path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def _extract_text_file(path: Path) -> str:
    return _read_text(path)


def _extract_pdf_pages(path: Path) -> list[tuple[int, str]]:
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentExtractionError("PDF is password-protected; remove its password and retry.")
        return [
            (page_number, page.extract_text() or "")
            for page_number, page in enumerate(reader.pages, 1)
        ]
    except DocumentExtractionError:
        raise
    except Exception as exc:
        raise DocumentExtractionError(f"Could not read PDF: {exc}") from exc


def _extract_pdf(path: Path) -> str:
    return "\n".join(text for _, text in _extract_pdf_pages(path))


def _extract_doc(path: Path) -> str:
    converter = os.getenv("LIBREOFFICE_PATH") or shutil.which("soffice") or shutil.which("libreoffice")
    if not converter:
        raise DocumentExtractionError(
            "Legacy .doc requires LibreOffice. Install it or set LIBREOFFICE_PATH, then retry."
        )
    with tempfile.TemporaryDirectory(prefix="document-doc-") as output_directory:
        try:
            result = subprocess.run(
                [converter, "--headless", "--convert-to", "txt:Text", "--outdir", output_directory, str(path)],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise DocumentExtractionError("LibreOffice timed out while reading this .doc file.") from exc
        output_path = Path(output_directory) / f"{path.stem}.txt"
        if result.returncode or not output_path.exists():
            detail = (result.stderr or result.stdout).strip()
            raise DocumentExtractionError(detail or "LibreOffice could not read this .doc file.")
        return _read_text(output_path)


def _extract_docx(path: Path) -> str:
    try:
        from docx import Document

        document = Document(str(path))
        paragraphs = [paragraph.text for paragraph in document.paragraphs]
        tables = [cell.text for table in document.tables for row in table.rows for cell in row.cells]
        return "\n".join(paragraphs + tables)
    except Exception as exc:
        raise DocumentExtractionError(f"Could not read DOCX (it may be corrupt or password-protected): {exc}") from exc


def _extract_pptx_slides(path: Path) -> list[tuple[int, str]]:
    try:
        from pptx import Presentation

        presentation = Presentation(str(path))
    except Exception as exc:
        raise DocumentExtractionError(
            f"Could not read PPTX (it may be corrupt or password-protected): {exc}"
        ) from exc
    slides = []
    for slide_number, slide in enumerate(presentation.slides, 1):
        text_parts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                text_parts.append(shape.text)
            if shape.has_table:
                text_parts.extend(
                    cell.text for row in shape.table.rows for cell in row.cells
                )
        slides.append((slide_number, "\n".join(text_parts)))
    return slides


def _extract_pptx(path: Path) -> str:
    return "\n".join(text for _, text in _extract_pptx_slides(path))


def _extract_xlsx(path: Path) -> str:
    try:
        from openpyxl import load_workbook

        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            return "\n".join(
                "\t".join("" if value is None else str(value) for value in row)
                for sheet in workbook.worksheets
                for row in sheet.iter_rows(values_only=True)
            )
        finally:
            workbook.close()
    except Exception as exc:
        raise DocumentExtractionError(
            f"Could not read XLSX (it may be corrupt or password-protected): {exc}"
        ) from exc


def _extract_csv(path: Path) -> str:
    try:
        reader = csv.reader(io.StringIO(_read_text(path)))
        return "\n".join("\t".join(row) for row in reader)
    except csv.Error as exc:
        raise DocumentExtractionError(f"Could not read CSV: {exc}") from exc


def _extract_html(path: Path) -> str:
    try:
        from bs4 import BeautifulSoup

        return BeautifulSoup(_read_text(path), "html.parser").get_text(" ", strip=True)
    except Exception as exc:
        raise DocumentExtractionError(f"Could not read HTML: {exc}") from exc


def _extract_json(path: Path) -> str:
    try:
        return json.dumps(json.loads(_read_text(path)), ensure_ascii=False, indent=2)
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise DocumentExtractionError(f"Could not read JSON: {exc}") from exc


def _extract_rtf(path: Path) -> str:
    try:
        from striprtf.striprtf import rtf_to_text

        return rtf_to_text(_read_text(path))
    except Exception as exc:
        raise DocumentExtractionError(f"Could not read RTF: {exc}") from exc


def _extract_image(path: Path) -> str:
    try:
        import pytesseract
        from PIL import Image

        command = os.getenv("TESSERACT_CMD")
        if command:
            pytesseract.pytesseract.tesseract_cmd = command
        pytesseract.get_tesseract_version()
        with Image.open(path) as image:
            return pytesseract.image_to_string(image)
    except Exception as exc:
        raise DocumentExtractionError(
            f"Image OCR failed: install Tesseract OCR and configure TESSERACT_CMD if needed. {exc}"
        ) from exc


def _extract_media(path: Path) -> str:
    try:
        from faster_whisper import WhisperModel

        model = WhisperModel(os.getenv("WHISPER_MODEL", "base"))
        segments, _ = model.transcribe(str(path))
        return " ".join(segment.text for segment in segments)
    except Exception as exc:
        raise DocumentExtractionError(f"Could not transcribe media; check Whisper/FFmpeg setup: {exc}") from exc


EXTRACTORS = {
    ".pdf": _extract_pdf,
    ".doc": _extract_doc,
    ".docx": _extract_docx,
    ".pptx": _extract_pptx,
    ".xlsx": _extract_xlsx,
    ".csv": _extract_csv,
    ".txt": _extract_text_file,
    ".md": _extract_text_file,
    ".xml": _extract_text_file,
    ".html": _extract_html,
    ".json": _extract_json,
    ".rtf": _extract_rtf,
    ".mp3": _extract_media,
    ".wav": _extract_media,
    ".m4a": _extract_media,
    ".aac": _extract_media,
    ".flac": _extract_media,
    ".mp4": _extract_media,
    ".mov": _extract_media,
    ".mkv": _extract_media,
    ".webm": _extract_media,
}
if OCR_ENABLED:
    EXTRACTORS.update({extension: _extract_image for extension in IMAGE_EXTENSIONS})


def extract_text(file_path: Path, ext: str) -> str:
    """Dispatch one file to its registered extractor and reject unknown types."""
    extension = ext.lower() if ext.startswith(".") else f".{ext.lower()}"
    extractor = EXTRACTORS.get(extension)
    if extractor is None:
        raise DocumentExtractionError(f"Unsupported file type: {extension}")
    return extractor(Path(file_path))


def extract_document_pages(file_path: Path, ext: str) -> list[tuple[int, str]]:
    """Preserve page and slide locations where format extractors can provide them."""
    extension = ext.lower() if ext.startswith(".") else f".{ext.lower()}"
    if extension == ".pdf":
        return _extract_pdf_pages(file_path)
    if extension == ".pptx":
        return _extract_pptx_slides(file_path)
    return [(0, extract_text(file_path, extension))]


def validate_file_content(path: Path, ext: str) -> None:
    """Verify file signatures/structure so a renamed binary cannot pass as another type."""
    extension = ext.lower() if ext.startswith(".") else f".{ext.lower()}"
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {extension}")
    with path.open("rb") as source:
        header = source.read(16)

    if extension == ".pdf" and not header.startswith(b"%PDF-"):
        raise ValueError("File content does not match PDF format.")
    if extension == ".doc" and not header.startswith(bytes.fromhex("D0CF11E0A1B11AE1")):
        raise ValueError("File content does not match legacy Word .doc format.")
    if extension == ".rtf" and not header.lstrip().startswith(b"{\\rtf"):
        raise ValueError("File content does not match RTF format.")
    if extension == ".png" and not header.startswith(bytes.fromhex("89504E470D0A1A0A")):
        raise ValueError("File content does not match PNG format.")
    if extension in {".jpg", ".jpeg"} and not header.startswith(bytes.fromhex("FFD8FF")):
        raise ValueError("File content does not match JPEG format.")
    if extension == ".wav" and not (header[:4] == b"RIFF" and header[8:12] == b"WAVE"):
        raise ValueError("File content does not match WAV format.")
    if extension == ".mp3" and not (
        header.startswith(b"ID3") or (len(header) > 1 and header[0] == 0xFF and header[1] & 0xE0 == 0xE0)
    ):
        raise ValueError("File content does not match MP3 format.")
    if extension in {".m4a", ".mp4", ".mov"} and b"ftyp" not in header:
        raise ValueError(f"File content does not match {extension[1:].upper()} format.")
    if extension == ".aac" and not (
        len(header) > 1 and header[0] == 0xFF and header[1] & 0xF6 == 0xF0
    ):
        raise ValueError("File content does not match AAC format.")
    if extension == ".flac" and not header.startswith(b"fLaC"):
        raise ValueError("File content does not match FLAC format.")
    if extension in {".mkv", ".webm"} and not header.startswith(bytes.fromhex("1A45DFA3")):
        raise ValueError(f"File content does not match {extension[1:].upper()} format.")
    if extension in {".docx", ".pptx", ".xlsx"}:
        required_members = {
            ".docx": "word/document.xml",
            ".pptx": "ppt/presentation.xml",
            ".xlsx": "xl/workbook.xml",
        }
        try:
            with zipfile.ZipFile(path) as archive:
                members = set(archive.namelist())
                if "[Content_Types].xml" not in members or required_members[extension] not in members:
                    raise ValueError(f"File content does not match {extension[1:].upper()} format.")
        except zipfile.BadZipFile as exc:
            raise ValueError(
                f"File content is not a valid {extension[1:].upper()} archive; it may be corrupt or password-protected."
            ) from exc
    if extension in {".txt", ".md", ".csv", ".html", ".json", ".rtf"}:
        text = _read_text(path)
        sample = text[:4096]
        if any(
            ord(character) < 32 and character not in "\t\r\n\f"
            for character in sample
        ):
            raise ValueError(f"File content is not valid {extension[1:].upper()} text.")
        if extension == ".json":
            try:
                json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON: {exc.msg}.") from exc
        if extension == ".rtf" and not text.lstrip().startswith(r"{\rtf"):
            raise ValueError("File content does not match RTF format.")
        if extension == ".html" and not text.strip():
            raise ValueError("HTML document is empty.")
    if extension in IMAGE_EXTENSIONS:
        try:
            from PIL import Image

            with Image.open(path) as image:
                image.verify()
        except Exception as exc:
            raise ValueError(f"Image is corrupt or unreadable: {exc}") from exc


def is_allowed_mime(ext: str, mime_type: str | None) -> bool:
    extension = ext.lower() if ext.startswith(".") else f".{ext.lower()}"
    mime = (mime_type or "").split(";", 1)[0].strip().lower()
    return mime in GENERIC_MIME_TYPES or mime in MIME_TYPES.get(extension, set())
