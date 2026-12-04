
import pytest
from unittest.mock import Mock, patch

from ingestion.report_io import (
    load_report_text,
    chunk_text,
    rank_financial_chunks,
    ingest_document,
)

from ingestion.report_io import (
    CorruptedDocumentError,
    DocumentReadError,
    NoUsableTextError,
    UnsupportedFormatError,
)
from ingestion.ocr import OCRResult


def test_load_txt_report(tmp_path):
    report = tmp_path / "sample.txt"
    report.write_text("Revenue increased by 15%. " * 20, encoding="utf-8")

    text = load_report_text(report)

    assert "Revenue increased" in text
    assert len(text) >= 200


def test_load_missing_report():
    with pytest.raises(FileNotFoundError):
        load_report_text("nonexistent_report.txt")


def test_load_unsupported_file(tmp_path):
    report = tmp_path / "sample.rtf"
    report.write_text("sample data")

    with pytest.raises(ValueError):
        load_report_text(report)


def test_chunk_text():
    text = "This is a financial report.\n" * 100

    chunks = chunk_text(text, size=300, overlap=50)

    assert len(chunks) > 1
    assert all(len(chunk) > 0 for chunk in chunks)


def test_rank_financial_chunks():
    chunks = [
        "The company organised an employee event.",
        "Revenue increased 20% and net profit grew 15%. EBITDA margin improved.",
        "The office relocated to a new building.",
    ]

    ranked = rank_financial_chunks(chunks, top_k=1)

    assert len(ranked) == 1
    assert "Revenue increased" in ranked[0]


def test_ingest_txt_document_has_common_structure(tmp_path):
    report = tmp_path / "technology_report.txt"
    report.write_text("Technology revenue increased by 15%. " * 12, encoding="utf-8")

    document = ingest_document(report)

    assert document.original_filename == "technology_report.txt"
    assert document.file_type == "txt"
    assert document.extraction_method == "utf-8-text"
    assert document.status == "success"
    assert len(document.document_id) == 64
    assert "Technology revenue" in document.extracted_text
    assert document.sections
    assert document.sections[0].location.location_type == "line"


def test_ingest_markdown_document_preserves_line_locations(tmp_path):
    report = tmp_path / "quarter_report.md"
    report.write_text("# Quarterly report\n\nRevenue reached 10 million.\n" * 20)

    document = ingest_document(report)

    assert document.file_type == "md"
    assert document.sections
    assert all(section.location.location_type == "line" for section in document.sections)


def test_pdf_multiple_readable_pages_preserve_page_metadata(tmp_path):
    report = tmp_path / "mock_report.pdf"
    report.write_bytes(b"%PDF-1.4")
    pages = [
        Mock(extract_text=Mock(return_value="Revenue increased to 100 million.")),
        Mock(extract_text=Mock(return_value="Net profit increased to 20 million.")),
    ]

    with patch("pypdf.PdfReader", return_value=Mock(pages=pages)):
        document = ingest_document(report)

    assert document.status == "success"
    assert len(document.sections) == 2
    assert len(document.page_metadata) == 2
    assert [page.page_number for page in document.page_metadata] == [1, 2]
    assert all(page.has_extractable_text for page in document.page_metadata)
    assert all(page.character_count > 0 for page in document.page_metadata)


def test_pdf_mixed_readable_and_empty_pages_is_partial(tmp_path):
    report = tmp_path / "mixed_report.pdf"
    report.write_bytes(b"%PDF-1.4")
    pages = [
        Mock(extract_text=Mock(return_value="A long readable financial statement." * 3)),
        Mock(extract_text=Mock(return_value="")),
    ]

    with patch("pypdf.PdfReader", return_value=Mock(pages=pages)):
        document = ingest_document(report)

    assert document.status == "partial"
    assert len(document.sections) == 2
    assert document.page_metadata[0].has_extractable_text
    assert not document.page_metadata[1].has_extractable_text
    assert "[Page 2]" in document.extracted_text
    assert document.warnings


def test_pdf_with_all_empty_pages_has_no_usable_text(tmp_path):
    report = tmp_path / "empty.pdf"
    report.write_bytes(b"%PDF-1.4")
    pages = [
        Mock(extract_text=Mock(return_value="")),
        Mock(extract_text=Mock(return_value="   ")),
    ]

    with patch("pypdf.PdfReader", return_value=Mock(pages=pages)):
        with pytest.raises(NoUsableTextError):
            ingest_document(report)


def test_very_short_valid_text_document_is_accepted(tmp_path):
    report = tmp_path / "short.txt"
    report.write_text("Hi", encoding="utf-8")

    document = ingest_document(report)

    assert document.status == "success"
    assert document.extracted_text == "Hi"


def test_very_short_valid_pdf_page_is_accepted(tmp_path):
    report = tmp_path / "short.pdf"
    report.write_bytes(b"%PDF-1.4")
    pages = [Mock(extract_text=Mock(return_value="Hi"))]

    with patch("pypdf.PdfReader", return_value=Mock(pages=pages)):
        document = ingest_document(report)

    assert document.status == "success"
    assert document.page_metadata[0].warning is not None


@pytest.mark.parametrize("filename", ["empty.txt", "empty.md", "whitespace.txt"])
def test_whitespace_only_text_documents_raise(tmp_path, filename):
    report = tmp_path / filename
    report.write_text("  \n\t  ", encoding="utf-8")

    with pytest.raises(NoUsableTextError):
        ingest_document(report)


def test_corrupted_pdf_is_reported_clearly(tmp_path):
    report = tmp_path / "corrupted.pdf"
    report.write_bytes(b"not a pdf")

    with patch("pypdf.PdfReader", side_effect=RuntimeError("malformed xref")):
        with pytest.raises(CorruptedDocumentError) as exc:
            ingest_document(report)

    assert "corrupted or malformed" in str(exc.value)


def test_missing_file_preserves_file_not_found():
    with pytest.raises(FileNotFoundError):
        ingest_document("missing_report.pdf")


def test_unsupported_extension_is_reported_clearly(tmp_path):
    report = tmp_path / "report.rtf"
    report.write_text("value\n1", encoding="utf-8")

    with pytest.raises(UnsupportedFormatError):
        ingest_document(report)


def test_pdf_partial_page_exception_is_preserved(tmp_path):
    report = tmp_path / "partial.pdf"
    report.write_bytes(b"%PDF-1.4")
    bad_page = Mock()
    bad_page.extract_text.side_effect = RuntimeError("page stream failure")
    pages = [
        Mock(extract_text=Mock(return_value="This page is readable.")),
        bad_page,
    ]

    with patch("pypdf.PdfReader", return_value=Mock(pages=pages)):
        document = ingest_document(report)

    assert document.status == "partial"
    assert document.page_metadata[1].character_count == 0
    assert document.errors
    assert document.warnings


def test_unreadable_text_file_is_reported(tmp_path):
    report = tmp_path / "invalid_utf8.txt"
    report.write_bytes(b"\xff\xfe\xfa")

    with pytest.raises(DocumentReadError):
        ingest_document(report)


def test_load_report_text_remains_compatible_for_mixed_pdf(tmp_path):
    report = tmp_path / "mixed_report.pdf"
    report.write_bytes(b"%PDF-1.4")
    pages = [
        Mock(extract_text=Mock(return_value="First readable page.")),
        Mock(extract_text=Mock(return_value="")),
    ]

    with patch("pypdf.PdfReader", return_value=Mock(pages=pages)):
        text = load_report_text(report)

    assert "[Page 1]" in text


class MockOCREngine:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def ocr_page(self, pdf_path, page_number):
        self.calls.append((pdf_path, page_number))
        return self.results[page_number]


def test_normal_digital_pdf_does_not_invoke_ocr(tmp_path):
    report = tmp_path / "digital.pdf"
    report.write_bytes(b"%PDF-1.4")
    pages = [
        Mock(extract_text=Mock(
            return_value="This is a sufficiently detailed digital financial report."
        ))
    ]

    engine = MockOCREngine({1: OCRResult("", False, "tesseract", "should not be used")})

    with patch("pypdf.PdfReader", return_value=Mock(pages=pages)):
        document = ingest_document(report, ocr_engine=engine)

    assert document.status == "success"
    assert engine.calls == []
    assert not document.page_metadata[0].ocr_attempted


def test_fully_scanned_pdf_uses_ocr_on_all_pages(tmp_path):
    report = tmp_path / "scanned.pdf"
    report.write_bytes(b"%PDF-1.4")
    pages = [
        Mock(extract_text=Mock(return_value="")),
        Mock(extract_text=Mock(return_value="")),
    ]
    engine = MockOCREngine({
        1: OCRResult("Scanned revenue statement", True, "tesseract"),
        2: OCRResult("Scanned profit statement", True, "tesseract"),
    })

    with patch("pypdf.PdfReader", return_value=Mock(pages=pages)):
        document = ingest_document(report, ocr_engine=engine)

    assert document.status == "success"
    assert document.extraction_method == "pypdf+ocr"
    assert [call[1] for call in engine.calls] == [1, 2]
    assert all(page.ocr_attempted for page in document.page_metadata)
    assert all(page.ocr_succeeded for page in document.page_metadata)
    assert "Scanned revenue" in document.sections[0].text
    assert "Scanned profit" in document.sections[1].text


def test_mixed_digital_and_scanned_pdf_only_ocr_empty_page(tmp_path):
    report = tmp_path / "mixed.pdf"
    report.write_bytes(b"%PDF-1.4")
    pages = [
        Mock(extract_text=Mock(
            return_value="Digital page with a sufficiently long financial narrative."
        )),
        Mock(extract_text=Mock(return_value="")),
    ]
    engine = MockOCREngine({
        2: OCRResult("Scanned page revenue details", True, "tesseract"),
    })

    with patch("pypdf.PdfReader", return_value=Mock(pages=pages)):
        document = ingest_document(report, ocr_engine=engine)

    assert document.status == "success"
    assert [call[1] for call in engine.calls] == [2]
    assert document.page_metadata[0].ocr_attempted is False
    assert document.page_metadata[1].ocr_succeeded is True
    assert [page.page_number for page in document.page_metadata] == [1, 2]


def test_individual_page_ocr_failure_is_partial(tmp_path):
    report = tmp_path / "partial_scan.pdf"
    report.write_bytes(b"%PDF-1.4")
    pages = [
        Mock(extract_text=Mock(
            return_value="Readable digital text with enough content to avoid OCR."
        )),
        Mock(extract_text=Mock(return_value="")),
    ]
    engine = MockOCREngine({
        2: OCRResult("", False, "tesseract", "Page 2 OCR timed out."),
    })

    with patch("pypdf.PdfReader", return_value=Mock(pages=pages)):
        document = ingest_document(report, ocr_engine=engine)

    assert document.status == "partial"
    assert document.page_metadata[1].ocr_attempted
    assert not document.page_metadata[1].ocr_succeeded
    assert "OCR timed out" in "\n".join(document.warnings)
    assert "[Page 1]" in document.extracted_text


def test_missing_tesseract_dependency_is_reported_as_warning(tmp_path):
    report = tmp_path / "scanned.pdf"
    report.write_bytes(b"%PDF-1.4")
    pages = [
        Mock(extract_text=Mock(
            return_value="This digital page has a sufficiently complete financial statement."
        )),
        Mock(extract_text=Mock(return_value="")),
    ]
    engine = MockOCREngine({
        2: OCRResult(
            "",
            False,
            "tesseract",
            "Tesseract executable was not found.",
        ),
    })

    with patch("pypdf.PdfReader", return_value=Mock(pages=pages)):
        document = ingest_document(report, ocr_engine=engine)

    assert document.status == "partial"
    assert "Tesseract executable" in document.page_metadata[1].ocr_warning


def test_ocr_empty_text_is_not_marked_success(tmp_path):
    report = tmp_path / "blank_scan.pdf"
    report.write_bytes(b"%PDF-1.4")
    pages = [Mock(extract_text=Mock(return_value=""))]
    engine = MockOCREngine({
        1: OCRResult("", False, "tesseract", "OCR returned no usable text."),
    })

    with patch("pypdf.PdfReader", return_value=Mock(pages=pages)):
        with pytest.raises(NoUsableTextError):
            ingest_document(report, ocr_engine=engine)
