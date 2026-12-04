import hashlib
import html
from pathlib import Path
import zipfile

import pytest

from ingestion.errors import CorruptedDocumentError, NoUsableTextError
from ingestion.report_io import (
    are_documents_duplicates,
    chunk_text,
    ingest_document,
    load_report_text,
    rank_financial_chunks,
)


def _paragraph_xml(text, style=None):
    ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f"<w:p>{ppr}<w:r><w:t>{html.escape(text)}</w:t></w:r></w:p>"


def _table_xml(rows):
    table_rows = []
    for row in rows:
        cells = "".join(
            f"<w:tc><w:tcPr/><w:p><w:r><w:t>{html.escape(value)}</w:t></w:r></w:p></w:tc>"
            for value in row
        )
        table_rows.append(f"<w:tr><w:trPr/>{cells}</w:tr>")
    return f"<w:tbl><w:tblPr/><w:tblGrid/>{''.join(table_rows)}</w:tbl>"


def _write_docx(path: Path, body):
    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}<w:sectPr/></w:body></w:document>"
    )
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:style w:type="paragraph" w:styleId="Normal"><w:name w:val="Normal"/></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/>'
        '<w:pPr><w:outlineLvl w:val="0"/></w:pPr></w:style></w:styles>'
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
        "</Types>"
    )
    relationships = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/></Relationships>'
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", relationships)
        archive.writestr("word/document.xml", document_xml)
        archive.writestr("word/styles.xml", styles_xml)


def _create_word_report(path):
    body = "".join([
        _paragraph_xml("Opening discussion."),
        _paragraph_xml("Financial results", "Heading1"),
        _paragraph_xml("Revenue increased during the period."),
        _table_xml([
            ["Metric", "Q1", "Q2"],
            ["Revenue", "100", ""],
        ]),
        _paragraph_xml("Intervening paragraph."),
        _table_xml([["Cash flow", "Positive"]]),
        _paragraph_xml("Closing discussion."),
    ])
    _write_docx(path, body)


def test_docx_preserves_paragraph_heading_table_and_body_order(tmp_path):
    path = tmp_path / "report.docx"
    _create_word_report(path)

    result = ingest_document(path)

    assert result.file_type == "docx"
    assert result.extraction_method in {"python-docx", "ooxml"}
    assert len(result.extracted_tables) == 2
    assert result.extracted_tables[0].headers == ["Metric", "Q1", "Q2"]
    assert result.extracted_tables[0].rows == [["Revenue", "100", ""]]
    assert result.extracted_tables[0].row_numbers == [2]
    assert (
        result.extracted_text.index("Opening discussion")
        < result.extracted_text.index("Financial results")
        < result.extracted_text.index("Table 1")
        < result.extracted_text.index("Intervening paragraph")
        < result.extracted_text.index("Table 2")
        < result.extracted_text.index("Closing discussion")
    )


def test_docx_preserves_paragraph_heading_and_cell_source_references(tmp_path):
    path = tmp_path / "references.docx"
    _create_word_report(path)

    result = ingest_document(path)
    heading = next(
        section for section in result.sections
        if section.location.heading_level == 1
    )
    cell = next(
        section for section in result.sections
        if section.location.cell_reference == "T1R2C2"
    )

    assert heading.location.location_type == "heading"
    assert heading.location.paragraph_index is not None
    assert cell.location.table_index == 1
    assert cell.location.row == 2
    assert cell.location.column == 2
    assert cell.text == "100"
    assert not hasattr(cell.location, "page_number")


def test_empty_and_corrupted_docx_are_reported(tmp_path):
    empty = tmp_path / "empty.docx"
    _write_docx(empty, "")
    with pytest.raises(NoUsableTextError):
        ingest_document(empty)

    corrupted = tmp_path / "corrupt.docx"
    corrupted.write_bytes(b"not a DOCX package")
    with pytest.raises(CorruptedDocumentError):
        ingest_document(corrupted)


def test_missing_docx_preserves_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        ingest_document(tmp_path / "missing.docx")


def test_html_extracts_title_headings_paragraphs_and_lists_in_order(tmp_path):
    path = tmp_path / "report.html"
    path.write_text(
        """<!doctype html><html><head><title>Quarter results</title></head>
        <body><h1 id="overview">Overview</h1><p>Revenue increased.</p>
        <ul><li>Operating margin improved.</li><li>Cash flow was stable.</li></ul>
        <h2 id="risks">Risks</h2><p>Costs remain elevated.</p></body></html>""",
        encoding="utf-8",
    )

    result = ingest_document(path)

    assert result.file_type == "html"
    assert result.extraction_method == "html.parser"
    assert "Title: Quarter results" in result.extracted_text
    assert result.extracted_text.index("# Overview") < result.extracted_text.index("Revenue increased")
    assert result.extracted_text.index("Revenue increased") < result.extracted_text.index("- Operating margin")
    assert result.extracted_text.index("- Cash flow") < result.extracted_text.index("## Risks")
    heading = next(
        section for section in result.sections
        if section.location.element_id == "risks"
    )
    assert heading.location.location_type == "heading"
    assert heading.location.heading_level == 2


def test_html_tables_preserve_boundaries_headers_rows_and_source_refs(tmp_path):
    path = tmp_path / "tables.htm"
    path.write_text(
        """<html><body><p>Before</p><table id="results">
        <tr><th>Metric</th><th>Value</th></tr>
        <tr><td>Revenue</td><td>100</td></tr></table>
        <p>Between</p><table><tr><td>Risk</td><td></td></tr></table>
        <p>After</p></body></html>""",
        encoding="utf-8",
    )

    result = ingest_document(path)

    assert result.file_type == "htm"
    assert len(result.extracted_tables) == 2
    assert result.extracted_tables[0].headers == ["Metric", "Value"]
    assert result.extracted_tables[0].rows == [["Revenue", "100"]]
    assert result.extracted_tables[1].rows == [["Risk", ""]]
    assert (
        result.extracted_text.index("Before")
        < result.extracted_text.index("Table 1")
        < result.extracted_text.index("Between")
        < result.extracted_text.index("Table 2")
        < result.extracted_text.index("After")
    )
    revenue_cell = next(
        section for section in result.sections
        if section.location.cell_reference == "T1R2C1"
    )
    assert revenue_cell.location.table_index == 1
    assert revenue_cell.location.row == 2
    assert revenue_cell.location.element_type == "td"


def test_html_ignores_scripts_styles_navigation_and_hidden_content(tmp_path):
    path = tmp_path / "filtered.html"
    path.write_text(
        """<html><head><style>.x { display:none }</style>
        <script>secret_script()</script></head><body>
        <nav>Navigation boilerplate</nav><footer>Footer boilerplate</footer>
        <div hidden>Hidden financial text</div>
        <p>Visible financial disclosure.</p></body></html>""",
        encoding="utf-8",
    )

    result = ingest_document(path)

    assert "Visible financial disclosure" in result.extracted_text
    for excluded in ("secret_script", "Navigation boilerplate", "Footer boilerplate", "Hidden financial text"):
        assert excluded not in result.extracted_text


def test_empty_and_malformed_html_handling(tmp_path):
    empty = tmp_path / "empty.html"
    empty.write_text("   \n", encoding="utf-8")
    with pytest.raises(NoUsableTextError):
        ingest_document(empty)

    malformed = tmp_path / "malformed.html"
    malformed.write_text("<html><body><h1>Results<p>Revenue increased", encoding="utf-8")
    result = ingest_document(malformed)
    assert "Results" in result.extracted_text
    assert "Revenue increased" in result.extracted_text


def test_missing_html_preserves_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        ingest_document(tmp_path / "missing.html")


def test_content_hashes_and_duplicate_detection_ignore_filenames(tmp_path):
    first = tmp_path / "first.txt"
    second = tmp_path / "renamed.md"
    different = tmp_path / "different.txt"
    identical_bytes = b"Same local document content."
    first.write_bytes(identical_bytes)
    second.write_bytes(identical_bytes)
    different.write_text("Different content.", encoding="utf-8")

    first_document = ingest_document(first)
    second_document = ingest_document(second)
    repeated_document = ingest_document(first)
    different_document = ingest_document(different)

    assert first_document.document_id == hashlib.sha256(identical_bytes).hexdigest()
    assert first_document.document_id == second_document.document_id
    assert first_document.document_id == repeated_document.document_id
    assert are_documents_duplicates(first_document, second_document)
    assert are_documents_duplicates(first_document, repeated_document)
    assert not are_documents_duplicates(first_document, different_document)


def test_word_and_html_text_work_with_legacy_text_consumers(tmp_path):
    word_path = tmp_path / "report.docx"
    _create_word_report(word_path)
    html_path = tmp_path / "report.html"
    html_path.write_text(
        "<html><body><p>Revenue grew by 12%.</p></body></html>",
        encoding="utf-8",
    )

    for path in (word_path, html_path):
        text = load_report_text(path)
        assert text
        assert chunk_text(text)
        assert rank_financial_chunks(chunk_text(text), top_k=1)
