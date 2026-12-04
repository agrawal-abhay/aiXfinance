"""Common document types shared by AIxFinance ingestion components."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class SourceLocation:
    """A source reference within an extracted document."""

    location_type: Literal[
        "page",
        "line",
        "section",
        "worksheet",
        "row",
        "cell",
        "paragraph",
        "heading",
        "table",
        "list_item",
        "element",
    ]
    location_value: str
    start: int | None = None
    end: int | None = None
    worksheet: str | None = None
    row: int | None = None
    column: int | None = None
    cell_reference: str | None = None
    paragraph_index: int | None = None
    heading_level: int | None = None
    table_index: int | None = None
    element_type: str | None = None
    element_index: int | None = None
    element_id: str | None = None


@dataclass
class DocumentSection:
    """One piece of text with its original document location."""

    text: str
    location: SourceLocation


@dataclass(frozen=True)
class PageMetadata:
    """Extraction quality metadata for one PDF page."""

    page_number: int
    character_count: int
    has_extractable_text: bool
    warning: str | None = None
    ocr_attempted: bool = False
    ocr_succeeded: bool = False
    ocr_extraction_method: str | None = None
    ocr_warning: str | None = None


@dataclass(frozen=True)
class ExtractedTable:
    """Tabular document content with optional spreadsheet context."""

    text: str
    location: SourceLocation
    headers: list[str] = field(default_factory=list)
    rows: list[list[str | int | float | bool | None]] = field(default_factory=list)
    row_numbers: list[int] = field(default_factory=list)
    column_names: list[str] = field(default_factory=list)
    worksheet_name: str | None = None
    merged_ranges: list[str] = field(default_factory=list)
    formulas: list["FormulaCell"] = field(default_factory=list)


@dataclass(frozen=True)
class FormulaCell:
    """Formula information without evaluating the formula."""

    cell_reference: str
    formula: str
    cached_value: str | int | float | bool | None


@dataclass
class IngestedDocument:
    """Common, format-neutral representation of an ingested document."""

    document_id: str
    original_filename: str
    file_type: str
    extracted_text: str
    sections: list[DocumentSection] = field(default_factory=list)
    extracted_tables: list[ExtractedTable] = field(default_factory=list)
    page_metadata: list[PageMetadata] = field(default_factory=list)
    company: str | None = None
    reporting_period: str | None = None
    document_type: str | None = None
    financial_year: str | None = None
    description: str | None = None
    extraction_method: str = "text"
    status: Literal["success", "partial", "failed"] = "success"
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
