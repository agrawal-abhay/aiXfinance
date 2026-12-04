from __future__ import annotations

from datetime import date, datetime, timezone
from io import BytesIO
import json

from pypdf import PdfReader

from models.news import NewsArticle, NewsSearchResult
from models.synthesis import (
    EngineCoverage,
    SynthesisCitation,
    SynthesisCompany,
    SynthesisDataQuality,
    SynthesisEvidenceReference,
    SynthesisFinding,
    SynthesisResult,
)
from state import WorkflowDataQuality, WorkflowResult
from reports.report_generator import generate_json_export, generate_pdf_report


_NOW = datetime(2025, 3, 1, 12, tzinfo=timezone.utc)


def _result(*, with_evidence: bool = True) -> WorkflowResult:
    references = ()
    synthesis = None
    articles = ()
    if with_evidence:
        reference = SynthesisEvidenceReference(
            reference_id="financial:revenue:1",
            engine="financial",
            source_kind="report",
            source_reference="annual.txt",
            title="Revenue",
            description="Reported annual revenue.",
            evidence_text="Revenue was INR 100 crore in FY2025.",
            source_document_name="annual.txt",
            url="https://example.test/annual",
            period="FY2025",
            validation_status="verified",
            raw_metadata={"api_key": "do-not-export-this"},
        )
        finding = SynthesisFinding(
            finding_id="finding-1",
            title="Revenue disclosure",
            description="The report states revenue of INR 100 crore.",
            category="financial",
            relationship="observation",
            related_entity="Example Motors",
            reporting_period="FY2025",
            observation_date=None,
            supporting_evidence=(
                SynthesisCitation(
                    reference_id=reference.reference_id,
                    quote="Revenue was INR 100 crore in FY2025.",
                ),
            ),
            contradicting_evidence=(),
            contextual_evidence=(),
            confidence="high",
            confidence_reason="Directly reported.",
            materiality="medium",
            materiality_reason="Reported financial metric.",
            uncertainty=None,
            why_it_matters="Provides a period-specific revenue observation.",
            validation_status="verified",
        )
        synthesis = SynthesisResult(
            company=SynthesisCompany(name="Example Motors"),
            analysis_date=date(2025, 3, 1),
            reporting_period="FY2025",
            engine_coverage=(
                EngineCoverage(
                    engine="financial",
                    status="available",
                    evidence_count=1,
                ),
            ),
            data_quality=SynthesisDataQuality(
                level="moderate",
                explanation="One source is available.",
                verified_references=1,
                unverified_references=0,
                available_engines=("financial",),
                missing_engines=("market", "news", "qualitative"),
            ),
            source_references=(reference,),
            findings=(finding,),
            missing_information=(),
        )
        articles = (
            NewsArticle(
                article_id="article-1",
                title="Example Motors reports quarterly results",
                url="https://example.test/article",
                provider="gnews",
                retrieved_at=_NOW,
                published_at=_NOW,
                category="company",
                description="A source-backed example article.",
                publisher="Example News",
                raw_metadata={"private_token": "do-not-export-this-either"},
            ),
        )

    return WorkflowResult(
        run_id="run-report-test",
        company=SynthesisCompany(name="Example Motors", industry="Automotive"),
        analysis_date=date(2025, 3, 1),
        reporting_period="FY2025" if with_evidence else None,
        started_at=_NOW,
        ended_at=_NOW,
        status="completed",
        documents=(),
        stages=(),
        data_quality=WorkflowDataQuality(),
        news_search_result=NewsSearchResult(articles=articles),
        synthesis_result=synthesis,
        source_references=synthesis.source_references if synthesis else (),
    )


def test_pdf_export_supports_no_outlook_empty_data_and_includes_cited_evidence():
    result = _result()

    pdf = generate_pdf_report(result)
    text = "\n".join(page.extract_text() or "" for page in PdfReader(BytesIO(pdf)).pages)

    assert pdf.startswith(b"%PDF")
    assert "Investment outlook unavailable" in text
    assert "Revenue was INR 100 crore in FY2025." in text
    assert "financial:revenue:1" in text
    assert "Example News" in text
    assert "quarterly" in text


def test_pdf_export_handles_a_run_with_no_optional_results():
    result = _result(with_evidence=False)

    pdf = generate_pdf_report(result)
    text = "\n".join(page.extract_text() or "" for page in PdfReader(BytesIO(pdf)).pages)

    assert pdf.startswith(b"%PDF")
    assert "No extracted financial observations were available." in text
    assert "No daily market price observations were available." in text
    assert "No news articles were available." in text


def test_json_export_is_complete_and_redacts_credential_like_metadata():
    payload = json.loads(generate_json_export(_result()))
    serialized = json.dumps(payload)

    assert payload["run_id"] == "run-report-test"
    assert payload["source_references"][0]["reference_id"] == "financial:revenue:1"
    assert "do-not-export-this" not in serialized
    assert payload["source_references"][0]["raw_metadata"]["api_key"] == "[REDACTED]"
    assert (
        payload["news_search_result"]["articles"][0]["raw_metadata"]["private_token"]
        == "[REDACTED]"
    )
