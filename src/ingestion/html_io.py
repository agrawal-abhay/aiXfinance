"""Local HTML ingestion using Python's built-in HTML parser."""
from __future__ import annotations

from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
import re

from ingestion.document import DocumentSection, ExtractedTable, IngestedDocument, SourceLocation
from ingestion.errors import CorruptedDocumentError, DocumentReadError, NoUsableTextError


_VOID_ELEMENTS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
    "meta", "param", "source", "track", "wbr",
}
_IGNORED_ELEMENTS = {"script", "style", "nav", "footer", "noscript"}
_BLOCK_ELEMENTS = {"p", "li", "table", "title", "h1", "h2", "h3", "h4", "h5", "h6"}


@dataclass
class _HTMLNode:
    tag: str
    attributes: dict[str, str | None]
    index: int
    children: list["_HTMLNode | str"] = field(default_factory=list)


class _DocumentParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = _HTMLNode("document", {}, 0)
        self.stack = [self.root]
        self.skipped: list[str] = []
        self._next_index = 1

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if self.skipped:
            if tag not in _VOID_ELEMENTS:
                self.skipped.append(tag)
            return

        style = (attributes.get("style") or "").replace(" ", "").lower()
        hidden = (
            "hidden" in attributes
            or (attributes.get("aria-hidden") or "").lower() == "true"
            or "display:none" in style
            or "visibility:hidden" in style
        )
        if tag in _IGNORED_ELEMENTS or hidden:
            if tag not in _VOID_ELEMENTS:
                self.skipped.append(tag)
            return

        node = _HTMLNode(tag, attributes, self._next_index)
        self._next_index += 1
        self.stack[-1].children.append(node)
        if tag not in _VOID_ELEMENTS:
            self.stack.append(node)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in _VOID_ELEMENTS:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if self.skipped:
            for index in range(len(self.skipped) - 1, -1, -1):
                if self.skipped[index] == tag:
                    del self.skipped[index:]
                    break
            return

        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                break

    def handle_data(self, data: str) -> None:
        if not self.skipped:
            self.stack[-1].children.append(data)


def _text_content(node: _HTMLNode) -> str:
    parts: list[str] = []
    for child in node.children:
        parts.append(child if isinstance(child, str) else _text_content(child))
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


def _contains_block(node: _HTMLNode) -> bool:
    for child in node.children:
        if isinstance(child, _HTMLNode):
            if child.tag in _BLOCK_ELEMENTS or _contains_block(child):
                return True
    return False


def _descendants(node: _HTMLNode, tag: str) -> list[_HTMLNode]:
    matches: list[_HTMLNode] = []

    def visit(current: _HTMLNode) -> None:
        for child in current.children:
            if not isinstance(child, _HTMLNode):
                continue
            if child.tag == "table":
                continue
            if child.tag == tag:
                matches.append(child)
            visit(child)

    visit(node)
    return matches


def _table_data(
    node: _HTMLNode,
    table_index: int,
) -> tuple[ExtractedTable, list[DocumentSection], str]:
    rows = _descendants(node, "tr")
    values_by_row: list[list[str]] = []
    header_flags: list[bool] = []
    sections: list[DocumentSection] = []

    for row_index, row in enumerate(rows, start=1):
        cells = _descendants(row, "th") + _descendants(row, "td")
        cells.sort(key=lambda cell: cell.index)
        values = [_text_content(cell) for cell in cells]
        values_by_row.append(values)
        header_flags.append(any(cell.tag == "th" for cell in cells))

        for column_index, (cell, value) in enumerate(zip(cells, values), start=1):
            cell_reference = f"T{table_index}R{row_index}C{column_index}"
            sections.append(
                DocumentSection(
                    text=value,
                    location=SourceLocation(
                        location_type="cell",
                        location_value=cell_reference,
                        row=row_index,
                        column=column_index,
                        cell_reference=cell_reference,
                        table_index=table_index,
                        element_type=cell.tag,
                        element_index=cell.index,
                        element_id=cell.attributes.get("id"),
                    ),
                )
            )

    has_header = bool(values_by_row and header_flags[0])
    headers = values_by_row[0] if has_header else []
    data_start = 1 if has_header else 0
    data_rows = values_by_row[data_start:]
    row_numbers = list(range(data_start + 1, len(values_by_row) + 1))
    max_columns = max((len(row) for row in values_by_row), default=0)
    columns = headers or [f"Column {index + 1}" for index in range(max_columns)]
    rendered = "\n".join(" | ".join(row) for row in values_by_row)

    table = ExtractedTable(
        text=rendered,
        location=SourceLocation(
            location_type="table",
            location_value=f"table:{table_index}",
            table_index=table_index,
            element_type="table",
            element_index=node.index,
            element_id=node.attributes.get("id"),
        ),
        headers=headers,
        rows=data_rows,
        row_numbers=row_numbers,
        column_names=columns,
    )
    return table, sections, rendered


def ingest_html_document(
    path: Path,
    file_bytes: bytes,
    document_id: str,
) -> IngestedDocument:
    """Extract useful HTML text and tables while preserving DOM order."""
    try:
        html_text = file_bytes.decode("utf-8-sig")
        warnings: list[str] = []
    except UnicodeDecodeError:
        try:
            html_text = file_bytes.decode("cp1252")
        except UnicodeDecodeError as exc:
            raise DocumentReadError(
                f"Cannot decode HTML file '{path.name}' as UTF-8 or Windows-1252."
            ) from exc
        warnings = ["HTML was not valid UTF-8; decoded using Windows-1252."]

    parser = _DocumentParser()
    try:
        parser.feed(html_text)
        parser.close()
    except Exception as exc:
        raise CorruptedDocumentError(
            f"Could not parse HTML file '{path.name}'."
        ) from exc

    nodes: list[_HTMLNode] = []

    def collect(node: _HTMLNode) -> None:
        for child in node.children:
            if isinstance(child, _HTMLNode):
                nodes.append(child)
                collect(child)

    collect(parser.root)
    title_node = next((node for node in nodes if node.tag == "title"), None)
    title = _text_content(title_node) if title_node else ""
    sections: list[DocumentSection] = []
    tables: list[ExtractedTable] = []
    text_parts: list[str] = []

    if title:
        sections.append(
            DocumentSection(
                text=title,
                location=SourceLocation(
                    location_type="section",
                    location_value="title",
                    element_type="title",
                    element_index=title_node.index,
                    element_id=title_node.attributes.get("id"),
                ),
            )
        )
        text_parts.append(f"Title: {title}")

    table_index = 0
    emitted_nodes: set[int] = set()

    def emit(node: _HTMLNode) -> None:
        nonlocal table_index
        if node.tag == "title":
            return

        if node.tag == "table":
            table_index += 1
            table, cell_sections, table_text = _table_data(node, table_index)
            tables.append(table)
            sections.extend(cell_sections)
            if table_text:
                text_parts.append(f"Table {table_index}:\n{table_text}")
            emitted_nodes.add(node.index)
            return

        text = _text_content(node)
        if not text:
            return

        if node.tag.startswith("h") and len(node.tag) == 2 and node.tag[1].isdigit():
            level = int(node.tag[1])
            location_type = "heading"
            location_value = node.attributes.get("id") or f"{node.tag}:{node.index}"
            sections.append(
                DocumentSection(
                    text=text,
                    location=SourceLocation(
                        location_type=location_type,
                        location_value=location_value,
                        heading_level=level,
                        element_type=node.tag,
                        element_index=node.index,
                        element_id=node.attributes.get("id"),
                    ),
                )
            )
            text_parts.append(f"{'#' * level} {text}")
        elif node.tag == "li":
            sections.append(
                DocumentSection(
                    text=text,
                    location=SourceLocation(
                        location_type="list_item",
                        location_value=f"li:{node.index}",
                        element_type="li",
                        element_index=node.index,
                        element_id=node.attributes.get("id"),
                    ),
                )
            )
            text_parts.append(f"- {text}")
        else:
            sections.append(
                DocumentSection(
                    text=text,
                    location=SourceLocation(
                        location_type="paragraph",
                        location_value=f"p:{node.index}",
                        element_type=node.tag,
                        element_index=node.index,
                        element_id=node.attributes.get("id"),
                    ),
                )
            )
            text_parts.append(text)

        emitted_nodes.add(node.index)

    def walk(node: _HTMLNode) -> None:
        pending: list[str] = []

        def flush() -> None:
            text = re.sub(r"\s+", " ", " ".join(pending)).strip()
            pending.clear()
            if text:
                sections.append(
                    DocumentSection(
                        text=text,
                        location=SourceLocation(
                            location_type="element",
                            location_value=f"element:{node.index}",
                            element_type=node.tag,
                            element_index=node.index,
                            element_id=node.attributes.get("id"),
                        ),
                    )
                )
                text_parts.append(text)

        for child in node.children:
            if isinstance(child, str):
                pending.append(child)
                continue
            if child.tag in _BLOCK_ELEMENTS:
                flush()
                if child.index not in emitted_nodes:
                    emit(child)
            elif _contains_block(child):
                flush()
                walk(child)
            else:
                pending.append(_text_content(child))
        flush()

    walk(parser.root)
    if not any(part.strip() for part in text_parts):
        raise NoUsableTextError(
            f"No usable text or tables were found in '{path.name}'."
        )

    return IngestedDocument(
        document_id=document_id,
        original_filename=path.name,
        file_type=path.suffix.lower().lstrip("."),
        extracted_text="\n\n".join(text_parts),
        sections=sections,
        extracted_tables=tables,
        extraction_method="html.parser",
        warnings=warnings,
    )
