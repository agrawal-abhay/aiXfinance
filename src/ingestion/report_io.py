"""Load supported financial documents and split their text into chunks."""
from __future__ import annotations

import hashlib
import re
from dataclasses import replace
from pathlib import Path

from ingestion.document import (
    DocumentSection,
    IngestedDocument,
    PageMetadata,
    SourceLocation,
)
from ingestion.errors import (
    CorruptedDocumentError,
    DocumentReadError,
    IngestionError,
    NoUsableTextError,
    UnsupportedFormatError,
)
from ingestion.ocr import OCREngine, TesseractOCREngine


SUPPORTED_TEXT_TYPES = {
    ".pdf",
    ".txt",
    ".md",
    ".xlsx",
    ".csv",
    ".docx",
    ".html",
    ".htm",
}
MIN_PAGE_TEXT_FOR_WARNING = 40


def _normalize_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _text_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except PermissionError as exc:
        raise DocumentReadError(
            f"Cannot read '{path.name}': permission was denied."
        ) from exc
    except OSError as exc:
        raise DocumentReadError(
            f"Cannot read '{path.name}': {exc.strerror or 'file access failed'}."
        ) from exc


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
    except PermissionError as exc:
        raise DocumentReadError(
            f"Cannot read '{path.name}': permission was denied."
        ) from exc
    except OSError as exc:
        raise DocumentReadError(
            f"Cannot read '{path.name}': {exc.strerror or 'file access failed'}."
        ) from exc
    return digest.hexdigest()


def _ingest_text_file(p: Path, suffix: str, file_bytes: bytes) -> tuple[str, list[DocumentSection], str, list[str], list[str]]:
    try:
        extracted = file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DocumentReadError(
            f"Cannot read '{p.name}': it is not valid UTF-8 text."
        ) from exc

    normalized = _normalize_text(extracted)
    lines = extracted.splitlines()
    sections = [
        DocumentSection(
            text=line.strip(),
            location=SourceLocation(
                location_type="line",
                location_value=str(line_number),
                start=line_number,
                end=line_number,
            ),
        )
        for line_number, line in enumerate(lines, start=1)
        if line.strip()
    ]

    warnings: list[str] = []
    errors: list[str] = []
    if not normalized:
        errors.append("The document contains no usable text.")
        raise NoUsableTextError(
            f"No usable text was found in '{p.name}'. "
            "The file may be empty or contain only whitespace."
        )

    return normalized, sections, "utf-8-text", errors, warnings


def ingest_document(
    path: str | Path,
    ocr_engine: OCREngine | None = None,
) -> IngestedDocument:
    """Ingest a supported local document into the common document structure."""

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Report not found: {p}")

    suffix = p.suffix.lower()
    if suffix not in SUPPORTED_TEXT_TYPES:
        raise UnsupportedFormatError(
            f"Unsupported report type '{suffix}'. Supported formats are PDF, "
            "TXT, Markdown, XLSX, CSV, DOCX, and HTML."
        )

    if suffix in {".xlsx", ".docx", ".pdf"}:
        document_id = _file_sha256(p)
    else:
        document_id = ""

    if suffix == ".xlsx":
        from ingestion.spreadsheet_io import ingest_spreadsheet

        return ingest_spreadsheet(
            p,
            file_bytes=None,
            document_id=document_id,
        )

    if suffix == ".docx":
        from ingestion.word_io import ingest_word_document

        return ingest_word_document(p, document_id)

    if suffix == ".pdf":
        file_bytes = None
    else:
        file_bytes = _text_bytes(p)
        document_id = hashlib.sha256(file_bytes).hexdigest()

    if suffix == ".html" or suffix == ".htm":
        from ingestion.html_io import ingest_html_document

        return ingest_html_document(p, file_bytes, document_id)

    if suffix == ".pdf":
        from pypdf import PdfReader

        try:
            reader = PdfReader(str(p))
        except Exception as exc:
            raise CorruptedDocumentError(
                f"Cannot parse '{p.name}' as a PDF. It may be corrupted or malformed."
            ) from exc

        sections: list[DocumentSection] = []
        page_text_parts: list[str] = []
        page_metadata: list[PageMetadata] = []
        warnings: list[str] = []
        errors: list[str] = []

        for page_number, page in enumerate(reader.pages, start=1):
            try:
                extracted = page.extract_text() or ""
            except Exception as exc:
                extracted = ""
                message = f"Text extraction failed on PDF page {page_number}: {type(exc).__name__}."
                errors.append(message)
                warnings.append(
                    f"PDF page {page_number} could not be read and was left empty."
                )

            normalized_page = _normalize_text(extracted)
            character_count = len(normalized_page)
            has_text = character_count > 0

            warning = None
            if not has_text:
                warning = f"PDF page {page_number} contains no extractable text."
                warnings.append(warning)
            elif character_count < MIN_PAGE_TEXT_FOR_WARNING:
                warning = (
                    f"PDF page {page_number} contains unusually little extracted text "
                    f"({character_count} characters)."
                )
                warnings.append(warning)

            page_metadata.append(
                PageMetadata(
                    page_number=page_number,
                    character_count=character_count,
                    has_extractable_text=has_text,
                    warning=warning,
                )
            )
            sections.append(
                DocumentSection(
                    text=normalized_page,
                    location=SourceLocation(
                        location_type="page",
                        location_value=str(page_number),
                    ),
                )
            )
            page_text_parts.append(f"[Page {page_number}]\n{normalized_page}")

        active_ocr_engine = ocr_engine or TesseractOCREngine()
        for index, page_meta in enumerate(page_metadata):
            if page_meta.character_count > 0:
                continue

            result = active_ocr_engine.ocr_page(p, page_meta.page_number)
            page_metadata[index] = replace(
                page_meta,
                ocr_attempted=True,
                ocr_succeeded=result.succeeded,
                ocr_extraction_method=result.extraction_method,
                ocr_warning=result.warning,
            )

            if result.succeeded:
                ocr_text = _normalize_text(result.text)
                if ocr_text:
                    if len(ocr_text) > page_meta.character_count:
                        sections[index] = DocumentSection(
                            text=ocr_text,
                            location=SourceLocation(
                                location_type="page",
                                location_value=str(page_meta.page_number),
                            ),
                        )
                        page_metadata[index] = replace(
                            page_metadata[index],
                            character_count=len(ocr_text),
                            has_extractable_text=True,
                            warning=None,
                        )
            else:
                warning = result.warning or (
                    f"OCR failed on PDF page {page_meta.page_number}."
                )
                warnings.append(warning)
                errors.append(warning)

            if result.warning and result.succeeded:
                warnings.append(result.warning)

        page_text_parts = [
            f"[Page {section.location.location_value}]\n{section.text}"
            for section in sections
        ]
        text = _normalize_text("\n".join(page_text_parts))
        extraction_method = "pypdf+ocr" if any(
            page.ocr_succeeded for page in page_metadata
        ) else "pypdf"

        if not text or not any(page.has_extractable_text for page in page_metadata):
            raise NoUsableTextError(
                f"No usable text was found in '{p.name}'. "
                "The PDF may be scanned, image-only, or empty."
            )

        empty_or_partial_pages = [
            page for page in page_metadata
            if not page.has_extractable_text
        ]
        extraction_errors = [item for item in errors]
        status = "partial" if empty_or_partial_pages or extraction_errors else "success"

        return IngestedDocument(
            document_id=document_id,
            original_filename=p.name,
            file_type=suffix.lstrip("."),
            extracted_text=text,
            sections=sections,
            page_metadata=page_metadata,
            extraction_method=extraction_method,
            status=status,
            errors=errors,
            warnings=warnings,
        )

    assert file_bytes is not None
    if suffix in {".txt", ".md"}:
        text, sections, extraction_method, errors, warnings = _ingest_text_file(
            p,
            suffix,
            file_bytes,
        )

        return IngestedDocument(
            document_id=document_id,
            original_filename=p.name,
            file_type=suffix.lstrip("."),
            extracted_text=text,
            sections=sections,
            extraction_method=extraction_method,
            status="success",
            errors=errors,
            warnings=warnings,
        )

    if suffix == ".csv":
        from ingestion.spreadsheet_io import ingest_spreadsheet

        return ingest_spreadsheet(
            p,
            file_bytes=file_bytes,
            document_id=document_id,
        )

    raise UnsupportedFormatError(f"No ingestion handler is available for '{suffix}'.")


def load_report_text(path: str | Path) -> str:
    """Compatibility wrapper returning extracted text as a string."""

    return ingest_document(path).extracted_text


def are_documents_duplicates(
    first: IngestedDocument,
    second: IngestedDocument,
) -> bool:
    """Return whether two ingested documents have identical content hashes."""

    return first.document_id == second.document_id


def chunk_text(text: str, size: int = 3000, overlap: int = 200) -> list[str]:
    """Split on line boundaries where possible."""
    lines = [p for p in text.split("\n") if p.strip()]
    chunks, current = [], ""
    for line in lines:
        if len(current) + len(line) + 1 > size and current:
            chunks.append(current)
            current = current[-overlap:] if overlap else ""
        current += line + "\n"
    if current.strip():
        chunks.append(current)
    return chunks


FIN_KEYWORDS = (
    "revenue", "income", "profit", "pat", "ebitda", "margin", "loans", "deposits",
    "assets", "advances", "crore", "lakh", "million", "billion", "eps", "npa",
    "growth", "year-on-year", "yoy", "quarter", "q1", "q2", "q3", "q4",
)


def rank_financial_chunks(chunks: list[str], top_k: int = 3) -> list[str]:
    """Pick chunks with the highest density of financial keywords/numbers (document order kept)."""

    def score(c: str) -> float:
        low = c.lower()
        kw = sum(low.count(k) for k in FIN_KEYWORDS)
        nums = len(re.findall(r"\d[\d,]*\.?\d*", c))
        return (kw * 2 + nums) / max(len(c), 1) * 1000

    idx_ranked = sorted(range(len(chunks)), key=lambda i: score(chunks[i]), reverse=True)[:top_k]
    return [chunks[i] for i in sorted(idx_ranked)]
