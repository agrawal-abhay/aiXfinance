"""Local Word document ingestion using python-docx with an OOXML fallback."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import zipfile
from xml.etree import ElementTree

from ingestion.document import DocumentSection, ExtractedTable, IngestedDocument, SourceLocation
from ingestion.errors import CorruptedDocumentError, NoUsableTextError


_WORD_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_NS = {"w": _WORD_NS}
_W = f"{{{_WORD_NS}}}"


@dataclass(frozen=True)
class _Paragraph:
    text: str
    heading_level: int | None


@dataclass(frozen=True)
class _Table:
    rows: list[list[str]]
    has_header: bool


def _is_numeric(value: str) -> bool:
    try:
        float(value.replace(",", "").replace("%", "").strip())
        return True
    except ValueError:
        return False


def _looks_like_table_header(
    first_row: list[str],
    second_row: list[str] | None,
) -> bool:
    if not first_row or second_row is None or not all(value.strip() for value in first_row):
        return False
    return all(not _is_numeric(value) for value in first_row)


def _paragraph_heading_level(paragraph) -> int | None:
    style_name = getattr(getattr(paragraph, "style", None), "name", "")
    if style_name.startswith("Heading "):
        try:
            return int(style_name.rsplit(" ", 1)[1])
        except ValueError:
            return None
    return None


def _has_header_marker(row) -> bool:
    properties = row._tr.trPr
    if properties is None:
        return False
    return properties.find(f"{_W}tblHeader") is not None


def _python_docx_content(path: Path) -> list[_Paragraph | _Table]:
    from docx import Document

    document = Document(path)
    content: list[_Paragraph | _Table] = []
    for item in document.iter_inner_content():
        if hasattr(item, "runs"):
            content.append(
                _Paragraph(
                    text=item.text,
                    heading_level=_paragraph_heading_level(item),
                )
            )
        elif hasattr(item, "rows"):
            rows = [[cell.text for cell in row.cells] for row in item.rows]
            explicit_header = bool(item.rows and _has_header_marker(item.rows[0]))
            heuristic_header = bool(
                rows and _looks_like_table_header(rows[0], rows[1] if len(rows) > 1 else None)
            )
            content.append(_Table(rows, explicit_header or heuristic_header))
    return content


def _xml_paragraph_text(element: ElementTree.Element) -> str:
    parts: list[str] = []
    for child in element.iter():
        if child.tag == f"{_W}t":
            parts.append(child.text or "")
        elif child.tag == f"{_W}tab":
            parts.append("\t")
        elif child.tag in {f"{_W}br", f"{_W}cr"}:
            parts.append("\n")
    return "".join(parts)


def _xml_heading_level(
    paragraph: ElementTree.Element,
    style_levels: dict[str, int],
) -> int | None:
    style = paragraph.find("./w:pPr/w:pStyle", _NS)
    style_id = style.attrib.get(f"{_W}val") if style is not None else None
    if style_id in style_levels:
        return style_levels[style_id]
    if style_id:
        match = re.fullmatch(r"Heading([1-9])", style_id)
        if match:
            return int(match.group(1))
    return None


def _xml_table(table_element: ElementTree.Element) -> _Table:
    rows: list[list[str]] = []
    header_marker = False
    for row_index, row in enumerate(table_element.findall("./w:tr", _NS)):
        if row_index == 0:
            header_marker = row.find("./w:trPr/w:tblHeader", _NS) is not None
        values: list[str] = []
        for cell in row.findall("./w:tc", _NS):
            paragraphs = cell.findall(".//w:p", _NS)
            values.append("\n".join(_xml_paragraph_text(p) for p in paragraphs))
        rows.append(values)
    heuristic_header = bool(
        rows and _looks_like_table_header(rows[0], rows[1] if len(rows) > 1 else None)
    )
    return _Table(rows, header_marker or heuristic_header)


def _ooxml_content(path: Path) -> list[_Paragraph | _Table]:
    with zipfile.ZipFile(path) as archive:
        document_root = ElementTree.fromstring(archive.read("word/document.xml"))
        style_levels: dict[str, int] = {}
        try:
            styles_root = ElementTree.fromstring(archive.read("word/styles.xml"))
        except KeyError:
            styles_root = None

        if styles_root is not None:
            for style in styles_root.findall("./w:style", _NS):
                style_id = style.attrib.get(f"{_W}styleId")
                outline = style.find("./w:pPr/w:outlineLvl", _NS)
                name = style.find("./w:name", _NS)
                level: int | None = None
                if outline is not None:
                    try:
                        level = int(outline.attrib[f"{_W}val"]) + 1
                    except (KeyError, ValueError):
                        pass
                if level is None and name is not None:
                    match = re.fullmatch(r"heading\s*([1-9])", name.attrib.get(f"{_W}val", ""), re.I)
                    if match:
                        level = int(match.group(1))
                if style_id and level is not None:
                    style_levels[style_id] = level

        body = document_root.find("./w:body", _NS)
        if body is None:
            raise ValueError("The Word package has no document body.")

        content: list[_Paragraph | _Table] = []
        for child in body:
            if child.tag == f"{_W}p":
                content.append(
                    _Paragraph(
                        text=_xml_paragraph_text(child),
                        heading_level=_xml_heading_level(child, style_levels),
                    )
                )
            elif child.tag == f"{_W}tbl":
                content.append(_xml_table(child))
        return content


def _load_content(path: Path) -> tuple[list[_Paragraph | _Table], str]:
    try:
        content = _python_docx_content(path)
        return content, "python-docx"
    except ImportError:
        try:
            return _ooxml_content(path), "ooxml"
        except Exception as exc:
            raise CorruptedDocumentError(
                f"Cannot open '{path.name}' as a Word document. "
                "Install a working python-docx dependency or verify the DOCX file."
            ) from exc
    except Exception as exc:
        raise CorruptedDocumentError(
            f"Cannot open '{path.name}' as a Word document. "
            "It may be corrupted, encrypted, or unreadable."
        ) from exc


def ingest_word_document(path: Path, document_id: str) -> IngestedDocument:
    """Extract DOCX paragraphs and tables in body order."""
    content, extraction_method = _load_content(path)
    sections: list[DocumentSection] = []
    tables: list[ExtractedTable] = []
    text_parts: list[str] = []
    paragraph_index = 0
    table_index = 0

    for item in content:
        if isinstance(item, _Paragraph):
            paragraph_index += 1
            if not item.text.strip():
                continue
            location_type = "heading" if item.heading_level is not None else "paragraph"
            sections.append(
                DocumentSection(
                    text=item.text,
                    location=SourceLocation(
                        location_type=location_type,
                        location_value=f"paragraph:{paragraph_index}",
                        paragraph_index=paragraph_index,
                        heading_level=item.heading_level,
                        element_type=location_type,
                        element_index=paragraph_index,
                    ),
                )
            )
            text_parts.append(
                f"{'#' * item.heading_level} {item.text}"
                if item.heading_level is not None
                else item.text
            )
            continue

        table_index += 1
        rendered_rows: list[str] = []
        for row_index, values in enumerate(item.rows, start=1):
            rendered_rows.append(" | ".join(values))
            for column_index, value in enumerate(values, start=1):
                cell_reference = f"T{table_index}R{row_index}C{column_index}"
                sections.append(
                    DocumentSection(
                        text=value,
                        location=SourceLocation(
                            location_type="cell",
                            location_value=cell_reference,
                            table_index=table_index,
                            row=row_index,
                            column=column_index,
                            cell_reference=cell_reference,
                            element_type="table_cell",
                            element_index=table_index,
                        ),
                    )
                )

        headers = item.rows[0] if item.has_header and item.rows else []
        data_start = 1 if headers else 0
        table_text = "\n".join(rendered_rows)
        tables.append(
            ExtractedTable(
                text=table_text,
                location=SourceLocation(
                    location_type="table",
                    location_value=f"table:{table_index}",
                    table_index=table_index,
                    element_type="table",
                    element_index=table_index,
                ),
                headers=headers,
                rows=item.rows[data_start:],
                row_numbers=list(range(data_start + 1, len(item.rows) + 1)),
                column_names=headers,
            )
        )
        text_parts.append(f"Table {table_index}:\n{table_text}")

    if not any(part.strip() for part in text_parts):
        raise NoUsableTextError(
            f"No usable paragraphs or tables were found in '{path.name}'."
        )

    return IngestedDocument(
        document_id=document_id,
        original_filename=path.name,
        file_type="docx",
        extracted_text="\n\n".join(text_parts),
        sections=sections,
        extracted_tables=tables,
        extraction_method=extraction_method,
    )
