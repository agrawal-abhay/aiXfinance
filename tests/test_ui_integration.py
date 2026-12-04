from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from config import WorkflowModules
from graph import WorkflowServices
from ingestion.document import IngestedDocument
from ui.integration import (
    AnalysisRequest,
    UploadedReport,
    build_workflow_input,
    run_analysis,
)


def _modules(**overrides: bool) -> WorkflowModules:
    values = {
        "ingestion": False,
        "financial": False,
        "qualitative": False,
        "market": False,
        "news": False,
        "synthesis": False,
        "investment_outlook": False,
    }
    values.update(overrides)
    return WorkflowModules(**values)


def test_analysis_request_rejects_missing_company_and_unsupported_upload():
    with pytest.raises(ValueError, match="company name"):
        AnalysisRequest(company_name="  ").validate()

    with pytest.raises(ValueError, match="Unsupported file format"):
        UploadedReport(filename="report.exe", content=b"not a report")


def test_request_maps_date_ranges_and_company_context_without_changing_modules():
    request = AnalysisRequest(
        company_name="Example Motors",
        aliases=("Example Auto",),
        ticker="EXAMPLE",
        exchange="NSE",
        country="India",
        industry="Automotive",
        competitors=("Other Motors",),
        modules=_modules(market=True, news=True),
        news_categories=("company", "industry"),
        news_start_date=date(2025, 1, 1),
        news_end_date=date(2025, 1, 31),
        market_start_date=date(2024, 1, 1),
        market_end_date=date(2024, 12, 31),
    )

    workflow_input = build_workflow_input(request, ())

    assert workflow_input.company_name == "Example Motors"
    assert workflow_input.aliases == ("Example Auto",)
    assert workflow_input.industry == "Automotive"
    assert workflow_input.competitors == ("Other Motors",)
    assert workflow_input.config.modules == request.modules
    assert workflow_input.config.news_categories == ("company", "industry")
    assert workflow_input.market_start_date == date(2024, 1, 1)
    assert workflow_input.market_end_date == date(2025, 1, 1)
    assert workflow_input.news_published_from is not None
    assert workflow_input.news_published_from.date() == date(2025, 1, 1)
    assert workflow_input.news_published_to is not None
    assert workflow_input.news_published_to.date() == date(2025, 1, 31)


def test_uploaded_document_metadata_reaches_existing_ingestion_output():
    seen_paths: list[Path] = []

    def ingest(path: str | Path) -> IngestedDocument:
        resolved = Path(path)
        seen_paths.append(resolved)
        return IngestedDocument(
            document_id="doc-1",
            original_filename=resolved.name,
            file_type="txt",
            extracted_text="Revenue was reported in this document.",
        )

    request = AnalysisRequest(
        company_name="Example Motors",
        reports=(
            UploadedReport(
                filename="annual.txt",
                content=b"Revenue was reported in this document.",
                document_type="annual_report",
                reporting_period="FY2025",
                financial_year="FY2025",
                description="Annual filing",
            ),
        ),
        modules=_modules(ingestion=True),
    )
    result = run_analysis(
        request,
        services=WorkflowServices(ingest_document=ingest),
    )

    assert len(seen_paths) == 1
    assert not seen_paths[0].exists()
    assert len(result.documents) == 1
    record = result.documents[0]
    assert record.original_filename == "annual.txt"
    assert record.document_type == "annual_report"
    assert record.reporting_period == "FY2025"
    assert record.financial_year == "FY2025"
    assert record.description == "Annual filing"
