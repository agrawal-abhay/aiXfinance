from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from io import BytesIO

from pypdf import PdfReader

from ingestion.document import IngestedDocument
from ipo.models import (
    IPOAmount,
    IPOCompany,
    IPODataProvenance,
    IPODiscoveryQuery,
    IPOIssue,
    IPOProviderResult,
    IPOWorkflowConfig,
    IPOWorkflowInput,
)
from ipo.workflow import IPOWorkflowServices, run_ipo_workflow


_NOW = datetime(2026, 3, 10, 12, tzinfo=timezone.utc)


def _issue() -> IPOIssue:
    return IPOIssue(
        ipo_id="EXAMPLE-2026",
        company=IPOCompany(
            name="Example Manufacturing",
            industry="Manufacturing",
            business_model="industrial components",
        ),
        exchange="NSE",
        board="mainboard",
        status="upcoming",
        issue_type="fresh_issue",
        price_band_lower=Decimal("100"),
        price_band_upper=Decimal("110"),
        currency="INR",
        fresh_issue=IPOAmount(Decimal("100000000"), "INR", "rupees"),
        pre_issue_shares=Decimal("9000000"),
        fresh_issue_shares=Decimal("1000000"),
        post_issue_shares=Decimal("10000000"),
        provenance=(
            IPODataProvenance(
                provider="official-snapshot",
                retrieved_at=_NOW,
                source_reference="official issue reference",
            ),
        ),
        validation_status="partially_verified",
    )


def _config(**overrides) -> IPOWorkflowConfig:
    options = {
        "run_discovery": False,
        "analyze_documents": False,
        "analyze_financials": False,
        "analyze_qualitative": False,
        "analyze_peers": False,
        "analyze_market_environment": False,
        "analyze_subscription": False,
        "run_synthesis": False,
        "run_assessment": True,
        "local_llm_enabled": False,
    }
    options.update(overrides)
    return IPOWorkflowConfig(**options)


def test_workflow_builds_independent_report_and_redacted_json(tmp_path):
    issue = _issue()
    result = run_ipo_workflow(
        IPOWorkflowInput(
            issue=issue,
            config=_config(generate_report=True),
        ),
        services=IPOWorkflowServices(
            discovery_providers=(),
            subscription_providers=(),
        ),
    )

    assert result.issue == issue
    assert result.assessment is not None
    assert result.ipo_synthesis is not None
    assert result.ipo_synthesis.findings
    assert result.report_pdf is not None
    assert result.report_pdf.startswith(b"%PDF")
    assert result.stages[-1].name == "report_generation"
    assert result.stages[-1].status == "completed"
    report_text = "\n".join(
        page.extract_text() or ""
        for page in PdfReader(BytesIO(result.report_pdf)).pages
    )
    assert "not actual grey-market GMP" in report_text
    assert "Example Manufacturing" in report_text
    assert "Cross-source synthesis" in report_text
    assert "recommendation" in result.assessment.explanation
    payload = result.to_json()
    assert "report_pdf" not in payload
    assert "BINARY DATA" not in payload


def test_workflow_uses_shared_local_document_ingestion_without_upload_persistence(tmp_path):
    issue = _issue()
    document = tmp_path / "rhp.txt"
    document.write_text("Revenue and issue terms stated in this disclosure.", encoding="utf-8")
    result = run_ipo_workflow(
        IPOWorkflowInput(
            issue=issue,
            document_paths=(document,),
            config=_config(analyze_documents=True),
        ),
        services=IPOWorkflowServices(
            discovery_providers=(),
            subscription_providers=(),
        ),
    )

    assert len(result.documents) == 1
    assert result.documents[0].filename == "rhp.txt"
    assert result.documents[0].document_type == "rhp"
    assert result.documents[0].source_reference
    assert "Revenue and issue terms" not in result.to_json()


def test_discovery_provider_failure_does_not_discard_successful_provider_result():
    issue = _issue()

    class FailingProvider:
        provider_name = "failing-provider"

        def discover(self, query: IPODiscoveryQuery) -> IPOProviderResult:
            raise RuntimeError("temporary outage")

    class SuccessfulProvider:
        provider_name = "successful-provider"

        def discover(self, query: IPODiscoveryQuery) -> IPOProviderResult:
            return IPOProviderResult(
                provider=self.provider_name,
                status="available",
                issues=(issue,),
                retrieved_at=_NOW,
                source_reference="official reference",
            )

    result = run_ipo_workflow(
        IPOWorkflowInput(
            issue_id=issue.ipo_id,
            config=_config(run_discovery=True),
        ),
        services=IPOWorkflowServices(
            discovery_providers=(FailingProvider(), SuccessfulProvider()),  # type: ignore[arg-type]
            subscription_providers=(),
        ),
    )

    discovery = next(stage for stage in result.stages if stage.name == "discovery")
    assert result.issue == issue
    assert discovery.status == "completed_with_warnings"
    assert discovery.output_available
    assert len(result.discovery) == 2
    assert result.status == "completed_with_warnings"


def test_default_exchange_discovery_is_explicitly_unavailable_offline():
    result = run_ipo_workflow(
        IPOWorkflowInput(
            issue=_issue(),
            config=_config(run_discovery=True),
        )
    )

    discovery = next(stage for stage in result.stages if stage.name == "discovery")
    assert discovery.status == "unavailable"
    assert any("verified public exchange API" in item for item in discovery.warnings)


def test_disabling_local_ollama_skips_llm_extraction_without_calling_it(tmp_path):
    calls: list[str] = []
    document = IngestedDocument(
        document_id="local-doc",
        original_filename="prospectus.txt",
        file_type="txt",
        extracted_text="A locally ingested prospectus disclosure.",
    )

    def forbidden_extractor(_document):
        calls.append("financial")
        raise AssertionError("financial LLM extraction should not run")

    def forbidden_qualitative(_document, **_kwargs):
        calls.append("qualitative")
        raise AssertionError("qualitative LLM analysis should not run")

    result = run_ipo_workflow(
        IPOWorkflowInput(
            issue=_issue(),
            document_paths=(tmp_path / "prospectus.txt",),
            config=_config(
                analyze_documents=True,
                analyze_financials=True,
                analyze_qualitative=True,
                local_llm_enabled=False,
            ),
        ),
        services=IPOWorkflowServices(
            discovery_providers=(),
            subscription_providers=(),
            ingest=lambda _path: document,
            extract_financial=forbidden_extractor,
            analyze_qualitative=forbidden_qualitative,
        ),
    )

    assert calls == []
    assert next(stage for stage in result.stages if stage.name == "financial_extraction").status == "unavailable"
    assert next(stage for stage in result.stages if stage.name == "qualitative_analysis").status == "unavailable"
