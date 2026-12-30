"""PDF intake. Keep one ordered outcome per file, including unsuccessful files."""

from collections import Counter
import logging
import os
import re
from typing import Literal, Optional
from uuid import uuid4

from fastapi import UploadFile
from pydantic import BaseModel

from data.loaders import clean_pdf_text
from data.pdf_processing import PDFProcessingConfig, PDFTextExtractor

logger = logging.getLogger(__name__)
_DEFAULT_EXTRACT_STREAM = PDFTextExtractor.extract_stream
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_MAX_FILENAME_CHARS = 255


def sanitize_filename(raw_name: Optional[str]) -> str:
    """Strip path segments and control characters and bound filename length."""
    base = (raw_name or "").replace("\\", "/").split("/")[-1]
    cleaned = _CONTROL_CHARS_RE.sub("", base).strip()
    if len(cleaned) <= _MAX_FILENAME_CHARS:
        return cleaned
    stem, dot, ext = cleaned.rpartition(".")
    if dot and len(ext) <= 16:
        return f"{stem[: _MAX_FILENAME_CHARS - len(ext) - 1]}.{ext}"
    return cleaned[:_MAX_FILENAME_CHARS]


class DocumentStatus(BaseModel):
    index: int  # 1-based position in the submitted multipart list
    document_id: str
    filename: str
    candidate_id: Optional[str] = None
    status: Literal["ranked", "not_returned", "skipped"] = "skipped"
    code: Optional[Literal["unsupported_type", "empty", "too_large", "invalid_pdf",
                           "insufficient_text", "extraction_failed"]] = None
    message: Optional[str] = None


def _read_upload(upload: UploadFile, doc: DocumentStatus, extractor: PDFTextExtractor, max_bytes: int) -> tuple[str, list[dict]]:
    if not doc.filename.lower().endswith(".pdf"):
        doc.code, doc.message = "unsupported_type", "Choose a PDF file."
        return "", []

    # Starlette has already spooled the multipart file. Measure its actual bytes
    # before parsing it, without reading the body into memory or making a copy.
    stream = upload.file
    size = stream.seek(0, os.SEEK_END)
    if size > max_bytes:
        doc.code, doc.message = "too_large", f"File exceeds the {max_bytes:,} byte limit."
        return "", []
    if not size:
        doc.code, doc.message = "empty", "File is empty."
        return "", []

    stream.seek(0)
    if b"%PDF-" not in stream.read(1024):
        doc.code, doc.message = "invalid_pdf", "PDF header was not found."
        return "", []
    # Use single-pass extraction whenever extract_stream has not been overridden
    # by a subclass or test double (preserves backwards compatibility with the
    # prior single-text upload API contract).
    stream_method = getattr(extractor.extract_stream, "__func__", None)
    if stream_method is _DEFAULT_EXTRACT_STREAM and hasattr(extractor, "extract_text_and_pages_stream"):
        raw_text, raw_pages = extractor.extract_text_and_pages_stream(stream)
        text = clean_pdf_text(raw_text)
        if len(text) < extractor.config.min_text_length:
            doc.code = "insufficient_text"
            doc.message = "Too little readable text. Try a searchable, unlocked PDF."
            return "", []
        pages: list[dict] = []
        for entry in raw_pages:
            cleaned_page = clean_pdf_text(entry.get("text", ""))
            if cleaned_page:
                pages.append({"page": entry["page"], "text": cleaned_page})
        return text, pages

    text = clean_pdf_text(extractor.extract_stream(stream))
    if len(text) < extractor.config.min_text_length:
        doc.code = "insufficient_text"
        doc.message = "Too little readable text. Try a searchable, unlocked PDF."
        return "", []
    pages = []
    try:
        raw_pages = extractor.extract_pages_stream(stream)
        for entry in raw_pages:
            cleaned_page = clean_pdf_text(entry.get("text", ""))
            if cleaned_page:
                pages.append({"page": entry["page"], "text": cleaned_page})
    except Exception:
        logger.debug("Page-level extraction unavailable for document %s", doc.document_id)
        pages = []
    return text, pages


def prepare_uploads(
    files: list[UploadFile],
    max_bytes: int,
    max_batch_bytes: Optional[int] = None,
) -> tuple[list[dict], list[DocumentStatus]]:
    if max_batch_bytes is not None:
        total_bytes = 0
        for upload in files:
            stream = upload.file
            size = stream.seek(0, os.SEEK_END)
            stream.seek(0)
            total_bytes += size
        if total_bytes > max_batch_bytes:
            raise ValueError(
                f"Total upload size ({total_bytes:,} bytes) exceeds batch limit of {max_batch_bytes:,} bytes."
            )
    extractor = PDFTextExtractor(PDFProcessingConfig(cache_enabled=False))
    names = [sanitize_filename(file.filename) for file in files]
    counts = Counter(names)
    candidates, documents = [], []
    for index, (upload, name) in enumerate(zip(files, names), 1):
        doc = DocumentStatus(index=index, document_id=str(uuid4()), filename=name)
        documents.append(doc)
        try:
            text, pages = _read_upload(upload, doc, extractor, max_bytes)
        except Exception:
            logger.warning("PDF extraction failed for document %s", doc.document_id)
            doc.code, doc.message = "extraction_failed", "Could not extract this PDF."
            continue
        if text:
            # Preserve the original public filename contract when unambiguous.
            # Pipeline identity is always independent of filenames.
            doc.candidate_id = name if counts[name] == 1 else f"{name}#{index}"
            doc.status = "not_returned"
            candidate = {"id": doc.document_id, "text": text}
            if pages:
                candidate["pages"] = pages
            candidates.append(candidate)
    return candidates, documents
