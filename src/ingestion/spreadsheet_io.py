"""Local Excel and CSV ingestion with spreadsheet source references."""
from __future__ import annotations

import csv
import io
import zipfile
from datetime import date, datetime, time
from pathlib import Path
from typing import TypeAlias
from xml.etree import ElementTree

from ingestion.document import (
    DocumentSection,
    ExtractedTable,
    FormulaCell,
    IngestedDocument,
    SourceLocation,
)
from ingestion.errors import CorruptedDocumentError, DocumentReadError, NoUsableTextError


CellValue: TypeAlias = str | int | float | bool | None
_DELIMITERS = ",;\t|"


def _format_cell_value(value: object) -> CellValue:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (date, datetime, time)):
        return value.isoformat()
    return str(value)


def _display_value(value: CellValue) -> str:
    return "" if value is None else str(value)


def _is_empty_row(values: list[CellValue]) -> bool:
    return not any(value is not None and str(value).strip() for value in values)


def _cell_location(
    *,
    worksheet: str | None,
    row: int,
    column: int,
    cell_reference: str,
) -> SourceLocation:
    prefix = f"{worksheet}!" if worksheet is not None else ""
    return SourceLocation(
        location_type="cell",
        location_value=f"{prefix}{cell_reference}",
        worksheet=worksheet,
        row=row,
        column=column,
        cell_reference=cell_reference,
        start=row,
        end=row,
    )


def _make_text_line(row_number: int, columns: list[str], values: list[str]) -> str:
    items = [
        f"{columns[index]} ({row_number},{index + 1})={value}"
        for index, value in enumerate(values)
        if value
    ]
    return f"Row {row_number}: " + " | ".join(items) if items else f"Row {row_number}:"


def _read_merged_ranges(path: Path, worksheet) -> tuple[list[str], str | None]:
    """Read merged-cell references from the worksheet XML without loading cells."""
    sheet_path = getattr(worksheet, "_worksheet_path", None)
    if not sheet_path:
        return [], None

    merged: list[str] = []
    try:
        with zipfile.ZipFile(path) as archive, archive.open(sheet_path) as xml_file:
            for _, element in ElementTree.iterparse(xml_file, events=("end",)):
                if element.tag.rsplit("}", 1)[-1] == "mergeCell":
                    reference = element.attrib.get("ref")
                    if reference:
                        merged.append(reference)
                element.clear()
    except (OSError, KeyError, zipfile.BadZipFile, ElementTree.ParseError):
        return [], "Merged-cell metadata could not be read for this worksheet."
    return merged, None


def _ingest_xlsx(
    path: Path,
    document_id: str,
) -> IngestedDocument:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise DocumentReadError(
            "Excel ingestion requires openpyxl. Install it with "
            "'python -m pip install openpyxl'."
        ) from exc

    try:
        formula_workbook = load_workbook(path, read_only=True, data_only=False)
        cached_workbook = load_workbook(path, read_only=True, data_only=True)
    except Exception as exc:
        raise CorruptedDocumentError(
            f"Cannot open '{path.name}' as an Excel workbook. "
            "It may be corrupted, encrypted, or unreadable."
        ) from exc

    sections: list[DocumentSection] = []
    tables: list[ExtractedTable] = []
    text_parts: list[str] = []
    warnings: list[str] = []
    populated_workbook = False

    try:
        if not formula_workbook.sheetnames:
            raise NoUsableTextError(f"The workbook '{path.name}' has no worksheets.")

        for sheet_name in formula_workbook.sheetnames:
            formula_sheet = formula_workbook[sheet_name]
            cached_sheet = cached_workbook[sheet_name]
            table_rows: list[list[CellValue]] = []
            row_numbers: list[int] = []
            formulas: list[FormulaCell] = []
            rendered_rows: list[str] = []
            formula_rows = formula_sheet.iter_rows()
            cached_rows = cached_sheet.iter_rows()
            for row_number, (formula_row, cached_row) in enumerate(
                zip(formula_rows, cached_rows),
                start=1,
            ):
                formula_values: list[CellValue] = []
                display_values: list[str] = []

                for column_number, formula_cell in enumerate(formula_row, start=1):
                    cached_cell = (
                        cached_row[column_number - 1]
                        if column_number <= len(cached_row)
                        else None
                    )
                    formula_value = formula_cell.value
                    cached_value = (
                        _format_cell_value(cached_cell.value)
                        if cached_cell is not None
                        else None
                    )

                    if isinstance(formula_value, str) and formula_value.startswith("="):
                        formulas.append(
                            FormulaCell(
                                cell_reference=formula_cell.coordinate,
                                formula=formula_value,
                                cached_value=cached_value,
                            )
                        )
                        if cached_value is None:
                            value: CellValue = formula_value
                            display = f"{formula_value} (cached value unavailable)"
                        else:
                            value = cached_value
                            display = f"{formula_value} (cached value: {_display_value(cached_value)})"
                    else:
                        value = _format_cell_value(formula_value)
                        display = _display_value(value)

                    formula_values.append(value)
                    display_values.append(display)

                    if display:
                        sections.append(
                            DocumentSection(
                                text=f"{sheet_name}!{formula_cell.coordinate}: {display}",
                                location=_cell_location(
                                    worksheet=sheet_name,
                                    row=row_number,
                                    column=column_number,
                                    cell_reference=formula_cell.coordinate,
                                ),
                            )
                        )

                if _is_empty_row(formula_values):
                    continue
                populated_workbook = True
                table_rows.append(formula_values)
                row_numbers.append(row_number)
                rendered_rows.append(
                    _make_text_line(
                        row_number,
                        [f"Column {i}" for i in range(1, len(display_values) + 1)],
                        display_values,
                    )
                )

            merged_ranges, merged_warning = _read_merged_ranges(path, formula_sheet)
            if merged_warning:
                warnings.append(f"Worksheet '{sheet_name}': {merged_warning}")
            if not table_rows:
                warnings.append(f"Worksheet '{sheet_name}' is empty.")
                text_parts.append(f"Worksheet: {sheet_name}\n[Empty worksheet]")
                tables.append(
                    ExtractedTable(
                        text="[Empty worksheet]",
                        location=SourceLocation(
                            location_type="worksheet",
                            location_value=sheet_name,
                            worksheet=sheet_name,
                        ),
                        worksheet_name=sheet_name,
                        merged_ranges=merged_ranges,
                    )
                )
                continue

            first_row = [_display_value(value) for value in table_rows[0]]
            second_row = (
                [_display_value(value) for value in table_rows[1]]
                if len(table_rows) > 1
                else None
            )
            has_header = _looks_like_header(first_row, second_row)
            column_count = max(len(row) for row in table_rows)
            if has_header:
                headers = [
                    value or f"Column {index + 1}"
                    for index, value in enumerate(first_row)
                ]
            else:
                headers = [f"Column {index + 1}" for index in range(column_count)]
            headers.extend(
                f"Column {index + 1}"
                for index in range(len(headers), column_count)
            )
            first_data_index = 1 if has_header else 0
            table_text = "\n".join(rendered_rows)
            tables.append(
                ExtractedTable(
                    text=table_text,
                    location=SourceLocation(
                        location_type="worksheet",
                        location_value=sheet_name,
                        worksheet=sheet_name,
                    ),
                    headers=headers,
                    rows=table_rows[first_data_index:],
                    row_numbers=row_numbers[first_data_index:],
                    column_names=headers,
                    worksheet_name=sheet_name,
                    merged_ranges=merged_ranges,
                    formulas=formulas,
                )
            )

            text_parts.append(
                f"Worksheet: {sheet_name}\n"
                f"Headers: {' | '.join(headers)}\n"
                + "\n".join(rendered_rows)
            )
            if merged_ranges:
                text_parts.append(
                    f"Merged cells: {', '.join(merged_ranges)}"
                )

    finally:
        formula_workbook.close()
        cached_workbook.close()

    if not populated_workbook:
        raise NoUsableTextError(
            f"No usable cell data was found in '{path.name}'."
        )

    return IngestedDocument(
        document_id=document_id,
        original_filename=path.name,
        file_type="xlsx",
        extracted_text="\n\n".join(text_parts),
        sections=sections,
        extracted_tables=tables,
        extraction_method="openpyxl",
        status="success",
        warnings=warnings,
    )


def _decode_csv(file_bytes: bytes) -> tuple[str, str, list[str]]:
    warnings: list[str] = []
    encodings = ("utf-8-sig", "cp1252", "latin-1")

    for index, encoding in enumerate(encodings):
        try:
            text = file_bytes.decode(encoding)
            if index:
                warnings.append(
                    f"CSV encoding was not UTF-8; decoded using {encoding}."
                )
            return text, encoding, warnings
        except UnicodeDecodeError:
            continue

    raise DocumentReadError("The CSV file could not be decoded.")


def _detect_delimiter(sample: str) -> tuple[str, list[str]]:
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=_DELIMITERS)
        return dialect.delimiter, []
    except csv.Error:
        return ",", [
            "CSV delimiter could not be determined confidently; assumed comma."
        ]


def _looks_like_header(first: list[str], second: list[str] | None) -> bool:
    nonempty = [value.strip() for value in first if value.strip()]
    if not nonempty or len(nonempty) != len(first):
        return False
    if len(set(nonempty)) != len(nonempty):
        return False
    if second is None:
        return all(not _looks_numeric(value) for value in nonempty)
    first_textual = all(not _looks_numeric(value) for value in nonempty)
    second_has_data = any(value.strip() for value in second)
    return first_textual and second_has_data


def _looks_numeric(value: str) -> bool:
    try:
        float(value.replace(",", "").replace("%", "").strip())
        return True
    except ValueError:
        return False


def _ingest_csv(path: Path, file_bytes: bytes, document_id: str) -> IngestedDocument:
    if not file_bytes:
        raise NoUsableTextError(f"The CSV file '{path.name}' is empty.")

    text, encoding, warnings = _decode_csv(file_bytes)
    delimiter, delimiter_warnings = _detect_delimiter(text[:8192])
    warnings.extend(delimiter_warnings)

    try:
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
        raw_rows = list(reader)
    except csv.Error as exc:
        raise CorruptedDocumentError(
            f"Could not parse CSV file '{path.name}': malformed quoting or row data."
        ) from exc

    if not raw_rows or not any(any(value.strip() for value in row) for row in raw_rows):
        raise NoUsableTextError(f"No usable rows were found in '{path.name}'.")

    first_nonempty_index = next(
        index for index, row in enumerate(raw_rows)
        if any(value.strip() for value in row)
    )
    first = raw_rows[first_nonempty_index]
    second = next(
        (row for row in raw_rows[first_nonempty_index + 1:] if any(v.strip() for v in row)),
        None,
    )
    has_header = _looks_like_header(first, second)
    width = max(len(row) for row in raw_rows)
    expected_width = len(first) if has_header else width
    headers = (
        [value.strip() or f"Column {index + 1}" for index, value in enumerate(first)]
        if has_header
        else [f"Column {index + 1}" for index in range(width)]
    )
    if len(headers) < width:
        headers.extend(f"Column {index + 1}" for index in range(len(headers), width))

    data_rows: list[list[CellValue]] = []
    data_row_numbers: list[int] = []
    sections: list[DocumentSection] = []
    row_text: list[str] = []
    malformed_rows = 0

    if has_header:
        for column_number, value in enumerate(first, start=1):
            if not value.strip():
                continue
            cell_reference = f"R{first_nonempty_index + 1}C{column_number}"
            sections.append(
                DocumentSection(
                    text=f"Header {cell_reference}: {value}",
                    location=_cell_location(
                        worksheet=None,
                        row=first_nonempty_index + 1,
                        column=column_number,
                        cell_reference=cell_reference,
                    ),
                )
            )

    for row_number, raw_row in enumerate(raw_rows, start=1):
        if has_header and row_number == first_nonempty_index + 1:
            continue
        if not any(value.strip() for value in raw_row):
            continue
        if len(raw_row) != expected_width:
            malformed_rows += 1
            warnings.append(
                f"CSV row {row_number} has {len(raw_row)} fields; expected {expected_width}. "
                "All available fields were retained."
            )

        values: list[CellValue] = list(raw_row)
        data_rows.append(values)
        data_row_numbers.append(row_number)
        row_values = raw_row + [""] * (width - len(raw_row))
        row_text.append(_make_text_line(row_number, headers, row_values))

        for column_number, value in enumerate(raw_row, start=1):
            if not value.strip():
                continue
            cell_reference = f"R{row_number}C{column_number}"
            sections.append(
                DocumentSection(
                    text=f"{cell_reference}: {value}",
                    location=_cell_location(
                        worksheet=None,
                        row=row_number,
                        column=column_number,
                        cell_reference=cell_reference,
                    ),
                )
            )

    if not data_rows:
        raise NoUsableTextError(f"No usable data rows were found in '{path.name}'.")

    table_text = "\n".join(row_text)
    table = ExtractedTable(
        text=table_text,
        location=SourceLocation(
            location_type="section",
            location_value="CSV table",
        ),
        headers=headers,
        rows=data_rows,
        row_numbers=data_row_numbers,
        column_names=headers,
    )

    return IngestedDocument(
        document_id=document_id,
        original_filename=path.name,
        file_type="csv",
        extracted_text=(
            f"CSV file: {path.name}\n"
            f"Encoding: {encoding}\n"
            f"Delimiter: {repr(delimiter)}\n"
            f"Headers: {' | '.join(headers)}\n"
            f"{table_text}"
        ),
        sections=sections,
        extracted_tables=[table],
        extraction_method=f"csv:{encoding}",
        status="partial" if malformed_rows else "success",
        warnings=warnings,
    )


def ingest_spreadsheet(
    path: Path,
    *,
    file_bytes: bytes | None,
    document_id: str,
) -> IngestedDocument:
    if path.suffix.lower() == ".xlsx":
        return _ingest_xlsx(path, document_id)
    if file_bytes is None:
        raise DocumentReadError(f"Cannot read CSV file '{path.name}'.")
    return _ingest_csv(path, file_bytes, document_id)
