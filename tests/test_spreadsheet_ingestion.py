import pytest
from openpyxl import Workbook
from unittest.mock import Mock, patch

from ingestion.errors import (
    CorruptedDocumentError,
    DocumentReadError,
    NoUsableTextError,
)
from ingestion.report_io import (
    chunk_text,
    ingest_document,
    load_report_text,
    rank_financial_chunks,
)


def _make_workbook(path):
    workbook = Workbook()
    first = workbook.active
    first.title = "Summary"
    first.append(["Metric", "Current", "Previous"])
    first.append(["Revenue", 120, 100])
    first.append(["Profit", 25, 20])
    first["D2"] = "=B2+C2"
    first.merge_cells("A5:B5")
    first["A5"] = "Merged note"

    empty = workbook.create_sheet("Notes")
    empty.append([None, None])

    details = workbook.create_sheet("Segments")
    details.append(["Segment", "Sales"])
    details.append(["Retail", 50])
    workbook.save(path)
    workbook.close()


def test_xlsx_preserves_sheet_order_tables_and_cell_references(tmp_path):
    path = tmp_path / "report.xlsx"
    _make_workbook(path)

    document = ingest_document(path)

    assert document.file_type == "xlsx"
    assert document.extraction_method == "openpyxl"
    assert [table.worksheet_name for table in document.extracted_tables] == [
        "Summary",
        "Notes",
        "Segments",
    ]
    assert "Worksheet: Notes\n[Empty worksheet]" in document.extracted_text
    assert "Worksheet: Summary" in document.extracted_text
    assert document.warnings == ["Worksheet 'Notes' is empty."]
    revenue_cell = next(section for section in document.sections if section.location.cell_reference == "A2")
    assert revenue_cell.location.worksheet == "Summary"
    assert revenue_cell.location.row == 2
    assert revenue_cell.location.column == 1
    assert "Summary!A2" in revenue_cell.location.location_value


def test_xlsx_formula_and_unavailable_cached_value_are_explicit(tmp_path):
    path = tmp_path / "formulas.xlsx"
    _make_workbook(path)

    document = ingest_document(path)
    table = document.extracted_tables[0]
    formula = next(item for item in table.formulas if item.cell_reference == "D2")

    assert formula.formula == "=B2+C2"
    assert formula.cached_value is None
    assert "=B2+C2 (cached value unavailable)" in document.extracted_text


def test_xlsx_formula_cached_value_is_kept_when_available(tmp_path):
    path = tmp_path / "cached.xlsx"
    path.write_bytes(b"test workbook")

    def cell(value, coordinate):
        return Mock(value=value, coordinate=coordinate)

    formula_sheet = Mock()
    formula_sheet.iter_rows.return_value = iter([
        (cell("Metric", "A1"), cell("Amount", "B1")),
        (cell("Revenue", "A2"), cell("=SUM(10, 20)", "B2")),
    ])
    cached_sheet = Mock()
    cached_sheet.iter_rows.return_value = iter([
        (cell("Metric", "A1"), cell("Amount", "B1")),
        (cell("Revenue", "A2"), cell(30, "B2")),
    ])
    formula_workbook = Mock(sheetnames=["Results"])
    formula_workbook.__getitem__ = Mock(return_value=formula_sheet)
    cached_workbook = Mock(sheetnames=["Results"])
    cached_workbook.__getitem__ = Mock(return_value=cached_sheet)

    with patch(
        "openpyxl.load_workbook",
        side_effect=[formula_workbook, cached_workbook],
    ):
        document = ingest_document(path)

    formula = document.extracted_tables[0].formulas[0]
    assert formula.formula == "=SUM(10, 20)"
    assert formula.cached_value == 30
    assert "=SUM(10, 20) (cached value: 30)" in document.extracted_text


def test_xlsx_merged_cell_ranges_are_preserved(tmp_path):
    path = tmp_path / "merged.xlsx"
    _make_workbook(path)

    document = ingest_document(path)

    assert "A5:B5" in document.extracted_tables[0].merged_ranges
    assert "Merged cells: A5:B5" in document.extracted_text


def test_empty_workbook_has_no_usable_data(tmp_path):
    path = tmp_path / "empty.xlsx"
    workbook = Workbook()
    workbook.active.title = "Blank"
    workbook.save(path)
    workbook.close()

    with pytest.raises(NoUsableTextError):
        ingest_document(path)


def test_corrupt_workbook_has_clear_error(tmp_path):
    path = tmp_path / "corrupt.xlsx"
    path.write_bytes(b"not an xlsx archive")

    with pytest.raises(CorruptedDocumentError):
        ingest_document(path)


def test_missing_xlsx_file_preserves_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        ingest_document(tmp_path / "missing.xlsx")


def test_standard_csv_preserves_headers_rows_and_coordinates(tmp_path):
    path = tmp_path / "results.csv"
    path.write_text(
        "Metric,Current,Previous\nRevenue,120,100\nProfit,25,20\n",
        encoding="utf-8",
    )

    document = ingest_document(path)
    table = document.extracted_tables[0]

    assert table.headers == ["Metric", "Current", "Previous"]
    assert table.rows == [["Revenue", "120", "100"], ["Profit", "25", "20"]]
    assert table.row_numbers == [2, 3]
    assert "Headers: Metric | Current | Previous" in document.extracted_text
    revenue = next(
        section for section in document.sections
        if section.location.cell_reference == "R2C1"
    )
    assert revenue.location.row == 2
    assert revenue.location.column == 1


def test_csv_utf8_bom_and_quoted_commas(tmp_path):
    path = tmp_path / "quoted.csv"
    path.write_text(
        'Name,Comment\nCompany,"Revenue, including services"\n',
        encoding="utf-8-sig",
    )

    document = ingest_document(path)

    assert document.extracted_tables[0].headers[0] == "Name"
    assert document.extracted_tables[0].rows[0][1] == "Revenue, including services"
    assert "Revenue, including services" in document.extracted_text
    assert document.extraction_method == "csv:utf-8-sig"


def test_csv_semicolon_delimiter_detected(tmp_path):
    path = tmp_path / "semicolon.csv"
    path.write_text("Name;Value\nRevenue;100\n", encoding="utf-8")

    document = ingest_document(path)

    assert document.extracted_tables[0].headers == ["Name", "Value"]
    assert document.extracted_tables[0].rows == [["Revenue", "100"]]
    assert "Delimiter: ';'" in document.extracted_text


def test_csv_non_utf8_encoding_uses_warned_fallback(tmp_path):
    path = tmp_path / "legacy.csv"
    path.write_bytes("Name,City\nCafe,München\n".encode("cp1252"))

    document = ingest_document(path)

    assert document.extraction_method == "csv:cp1252"
    assert any("decoded using cp1252" in warning for warning in document.warnings)


def test_empty_csv_has_no_usable_text(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_bytes(b"")

    with pytest.raises(NoUsableTextError):
        ingest_document(path)


def test_whitespace_csv_has_no_usable_data(tmp_path):
    path = tmp_path / "blank.csv"
    path.write_text(" \n,\n", encoding="utf-8")

    with pytest.raises(NoUsableTextError):
        ingest_document(path)


def test_malformed_csv_row_is_retained_and_marked_partial(tmp_path):
    path = tmp_path / "ragged.csv"
    path.write_text("Name,Value\nRevenue,100,extra\nProfit,20\n", encoding="utf-8")

    document = ingest_document(path)

    assert document.status == "partial"
    assert document.extracted_tables[0].rows[0] == ["Revenue", "100", "extra"]
    assert any("row 2" in warning.lower() for warning in document.warnings)
    assert "extra" in document.extracted_text


def test_csv_with_malformed_quoting_raises_corrupted_document_error(tmp_path):
    path = tmp_path / "broken.csv"
    path.write_text('Name,Comment\nCompany,"unfinished\n', encoding="utf-8")

    with pytest.raises(CorruptedDocumentError):
        ingest_document(path)


def test_load_report_text_and_chunking_work_for_spreadsheets(tmp_path):
    path = tmp_path / "chunkable.csv"
    path.write_text(
        "Metric,Current\nRevenue,100\nProfit,20\n",
        encoding="utf-8",
    )

    report_text = load_report_text(path)
    chunks = chunk_text(report_text, size=300, overlap=20)

    assert "CSV file: chunkable.csv" in report_text
    assert chunks
    assert rank_financial_chunks(chunks, top_k=1)


def test_supported_format_set_integration(tmp_path):
    txt = tmp_path / "report.txt"
    md = tmp_path / "report.md"
    csv_path = tmp_path / "report.csv"
    xlsx = tmp_path / "report.xlsx"
    pdf = tmp_path / "report.pdf"
    txt.write_text("A simple local report.", encoding="utf-8")
    md.write_text("# A simple local report", encoding="utf-8")
    csv_path.write_text("Metric,Value\nRevenue,10\n", encoding="utf-8")
    pdf.write_bytes(b"%PDF-1.4")
    workbook = Workbook()
    workbook.active.append(["Metric", "Value"])
    workbook.active.append(["Revenue", 10])
    workbook.save(xlsx)
    workbook.close()

    pages = [Mock(extract_text=Mock(return_value="A readable PDF report page."))]
    with patch("pypdf.PdfReader", return_value=Mock(pages=pages)):
        file_types = [
            ingest_document(path).file_type
            for path in (pdf, txt, md, csv_path, xlsx)
        ]
    assert file_types == ["pdf", "txt", "md", "csv", "xlsx"]
