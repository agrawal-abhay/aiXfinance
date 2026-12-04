from __future__ import annotations

import json
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Callable, Sequence

import pytest

from agents.investment_outlook_agent import assess_investment_outlook
from agents.synthesis_agent import synthesize_intelligence
from config import WorkflowConfig, WorkflowModules
from graph import WorkflowServices, run_workflow
from ingestion.document import IngestedDocument, SourceLocation
from models.financial import (
    DerivedMetric,
    FinancialAnalysisResult,
    FinancialExtractionResult,
    FinancialNormalizationResult,
    FinancialObservation,
    NormalizedObservation,
    NormalizedPeriod,
)
from models.investment_outlook import OutlookScoringConfig
from models.market import (
    HistoricalMarketData,
    MarketInstrument,
    MarketInterval,
    MarketBar,
    MarketDataProvenance,
    PriceBasis,
)
from models.news import (
    NewsAnalysisResult,
    NewsArticle,
    NewsAssessment,
    NewsSearchResult,
)
from models.qualitative import (
    QualitativeAnalysisResult,
    QualitativeDocumentMetadata,
    QualitativeObservation,
    ResolvedQualitativeMetadata,
)
from models.synthesis import SynthesisInput
from state import WorkflowInput, WorkflowResult, WorkflowStageResult


_NOW = datetime(2025, 1, 10, 12, tzinfo=timezone.utc)


def _document(path: str | Path, *, text: str | None = None) -> IngestedDocument:
    report_path = Path(path)
    return IngestedDocument(
        document_id=f"doc-{report_path.stem}",
        original_filename=report_path.name,
        file_type=report_path.suffix.lstrip("."),
        extracted_text=text or f"Revenue was reported in {report_path.name}.",
    )


def _financial_result(document: IngestedDocument) -> FinancialExtractionResult:
    observation = FinancialObservation(
        metric_name="Revenue",
        original_label="Revenue",
        value=Decimal("100"),
        original_value="100",
        unit="INR crore",
        currency="INR",
        reporting_period="FY2025",
        context="consolidated",
        statement_type="income statement",
        segment=None,
        ambiguity=None,
        value_origin="reported",
        validation_status="verified",
        source_document_id=document.document_id,
        source_document_name=document.original_filename,
        source_location=SourceLocation(
            location_type="page",
            location_value="1",
        ),
        evidence="Revenue was reported as INR 100 crore for FY2025.",
    )
    return FinancialExtractionResult(observations=[observation])


def _normalization(
    extraction: FinancialExtractionResult,
) -> FinancialNormalizationResult:
    observation = extraction.observations[0]
    normalized = NormalizedObservation(
        reference_id=f"normalized:{observation.source_document_id}:revenue",
        original=observation,
        normalized_value=observation.value,
        normalized_unit="INR crore",
        unit_kind="currency",
        conversion_factor=Decimal("1"),
        currency="INR",
        period=NormalizedPeriod(
            original_text="FY2025",
            period_type="annual",
            basis="fiscal_year",
            year=2025,
            status="valid",
        ),
        scope_type="consolidated",
        scope_label="consolidated",
        original_scope="consolidated",
        validation_status="valid",
    )
    return FinancialNormalizationResult(observations=(normalized,))


def _calculation(
    normalization: FinancialNormalizationResult,
) -> FinancialAnalysisResult:
    observation = normalization.observations[0]
    return FinancialAnalysisResult(
        derived_metrics=(
            DerivedMetric(
                metric_name="Revenue",
                calculation_kind="reported_value",
                value=observation.normalized_value,
                unit="INR crore",
                currency="INR",
                reporting_period="FY2025",
                reporting_scope="consolidated",
                formula="reported value",
                input_observations=(observation,),
                status="valid",
                explanation="Retained reported value.",
            ),
        )
    )


def _qualitative_result(
    document: IngestedDocument,
    metadata: QualitativeDocumentMetadata,
    _financial_observations: Sequence[FinancialObservation],
) -> QualitativeAnalysisResult:
    resolved = ResolvedQualitativeMetadata(
        company_name=metadata.company_name,
        company_identifier=metadata.company_identifier,
        ticker=metadata.ticker,
        document_type="unknown",
        document_type_source="unknown",
        reporting_period=document.reporting_period,
        publication_date=None,
        financial_year=None,
        quarter=None,
        scope="unknown",
        document_id=document.document_id,
        original_filename=document.original_filename,
    )
    evidence = "Management described continued investment in operations."
    return QualitativeAnalysisResult(
        metadata=resolved,
        observations=(
            QualitativeObservation(
                observation_id=f"qual:{document.document_id}",
                company_identifier=resolved.company_identifier,
                document_id=document.document_id,
                document_type="unknown",
                reporting_period=None,
                category="management_commentary",
                subcategory=None,
                claim="Management described continued investment in operations.",
                evidence_quote=evidence,
                source_id="paragraph-1",
                source_location=SourceLocation(
                    location_type="paragraph",
                    location_value="paragraph-1",
                    paragraph_index=1,
                ),
                speaker="management",
                claim_type="management_statement",
                sentiment="neutral",
                materiality="low",
                confidence=0.8,
                validation_status="verified",
            ),
        ),
    )


def _news_article(
    *,
    provider: str = "gnews",
    raw_metadata: dict[str, object] | None = None,
) -> NewsArticle:
    return NewsArticle(
        article_id=f"news-{provider}",
        title="Company reports operational update",
        url=f"https://example.test/{provider}",
        provider=provider,
        retrieved_at=_NOW,
        published_at=_NOW - timedelta(hours=1),
        category="company",
        description="The company reported an operational update.",
        publisher="Example Wire",
        related_entities=("Acme Industries",),
        company_identifier="acme",
        relevance="high",
        relevance_reason="Company identity matched.",
        raw_metadata=raw_metadata or {},
    )


def _news_analysis(
    articles: Sequence[NewsArticle],
    *,
    max_articles: int = 20,
) -> NewsAnalysisResult:
    article = articles[0]
    return NewsAnalysisResult(
        assessments=(
            NewsAssessment(
                article_id=article.article_id,
                main_topic="Company operations",
                category="company",
                related_entities=("Acme Industries",),
                claims=(),
                potential_business_impact=None,
                impact_evidence=(),
                sentiment="neutral",
                materiality="low",
                relevance="high",
                relevance_reason="The article identifies the selected company.",
                model_relevance="high",
                time_sensitivity="near_term",
                supporting_evidence=(article.description or article.title,),
                confidence=0.8,
                uncertainty=None,
                validation_status="verified",
            ),
        )
    )


class _NewsProvider:
    provider_name = "fixture"


class _MarketProvider:
    def fetch_daily_history(
        self,
        instrument: MarketInstrument,
        start_date: date,
        end_date: date,
        *,
        price_basis: PriceBasis,
        interval: MarketInterval = "1d",
    ) -> HistoricalMarketData:
        days = (start_date, start_date + timedelta(days=1), start_date + timedelta(days=2))
        bars = tuple(
            MarketBar(
                date=day,
                open=100.0 + index,
                high=102.0 + index,
                low=99.0 + index,
                close=101.0 + index,
                adjusted_close=101.0 + index,
                volume=1000,
            )
            for index, day in enumerate(days)
            if day < end_date
        )
        return HistoricalMarketData(
            instrument=instrument,
            bars=bars,
            provenance=MarketDataProvenance(
                provider="fixture",
                ticker=instrument.ticker,
                exchange=instrument.exchange,
                interval=interval,
                currency="INR",
                requested_start_date=start_date,
                requested_end_date=end_date,
                actual_start_date=bars[0].date,
                actual_end_date=bars[-1].date,
                retrieved_at=_NOW,
                price_basis=price_basis,
            ),
        )


def _services(
    *,
    ingest= _document,
    extract=_financial_result,
    normalize=_normalization,
    calculate=_calculation,
    qualitative=_qualitative_result,
    market_factory=lambda _timeout: _MarketProvider(),
    gnews_factory=lambda _config: _NewsProvider(),
    finnhub_factory=lambda _config: _NewsProvider(),
    news_collector=lambda _providers, _context, **_kwargs: NewsSearchResult(
        articles=(_news_article(),)
    ),
    news_analyzer=_news_analysis,
    synthesize=lambda source, _use_llm: synthesize_intelligence(
        source, use_llm=False
    ),
    assess_outlook=lambda synthesis, config: assess_investment_outlook(
        synthesis,
        replace(config or OutlookScoringConfig(), generate_narrative=False),
    ),
) -> WorkflowServices:
    from models.qualitative import QualitativeComparisonResult

    return replace(
        WorkflowServices(),
        ingest_document=ingest,
        extract_financial=extract,
        normalize_financial=normalize,
        calculate_financial=calculate,
        analyze_qualitative=qualitative,
        compare_qualitative=lambda _results: QualitativeComparisonResult(),
        market_provider_factory=market_factory,
        gnews_provider_factory=gnews_factory,
        finnhub_provider_factory=finnhub_factory,
        news_collector=news_collector,
        news_analyzer=news_analyzer,
        synthesize=synthesize,
        assess_outlook=assess_outlook,
    )


def _input(
    *,
    company_name: str = "Acme Industries",
    report_paths: tuple[Path, ...] = (Path("annual.pdf"),),
    config: WorkflowConfig | None = None,
) -> WorkflowInput:
    return WorkflowInput(
        company_name=company_name,
        company_identifier="acme",
        ticker="ACME",
        exchange="NSE",
        country="India",
        industry="manufacturing",
        report_paths=report_paths,
        analysis_date=date(2025, 1, 10),
        market_start_date=date(2025, 1, 2),
        market_end_date=date(2025, 1, 6),
        config=config or WorkflowConfig(
            news_providers=("gnews",),
            market_volatility_min_observations=2,
            outlook_scoring=OutlookScoringConfig(generate_narrative=False),
        ),
    )


def _stage(result: WorkflowResult, name: str) -> WorkflowStageResult:
    return next(stage for stage in result.stages if stage.name == name)


def _fail_extraction(_document):
    raise RuntimeError("extract failed")


def _fail_normalization(_extraction):
    raise RuntimeError("normalize failed")


def _fail_qualitative(*_args):
    raise RuntimeError("qualitative failed")


def _fail_news_analysis(*_args, **_kwargs):
    raise RuntimeError("news analysis failed")


def _services_with_extraction_failure() -> WorkflowServices:
    return _services(extract=_fail_extraction)


def _services_with_normalization_failure() -> WorkflowServices:
    return _services(normalize=_fail_normalization)


def _services_with_qualitative_failure() -> WorkflowServices:
    return _services(qualitative=_fail_qualitative)


def _services_with_news_analysis_failure() -> WorkflowServices:
    return _services(news_analyzer=_fail_news_analysis)


def test_complete_workflow_runs_all_engines_and_serializes_provenance():
    result = run_workflow(
        _input(report_paths=(Path("annual.pdf"), Path("quarterly.pdf"))),
        _services(),
    )

    assert len(result.documents) == 2
    assert len(result.financial_extractions) == 2
    assert len(result.financial_normalizations) == 2
    assert len(result.financial_analyses) == 2
    assert result.qualitative_analyses
    assert result.market_metrics
    assert result.news_search_result is not None
    assert result.news_analysis_result is not None
    assert result.synthesis_result is not None
    assert result.investment_outlook is not None
    assert result.source_references == result.synthesis_result.source_references
    assert all(stage.ended_at is not None for stage in result.stages if stage.started_at)
    serialized = json.loads(result.to_json())
    assert serialized["company"]["name"] == "Acme Industries"
    assert serialized["market_provenance"][0]["provider"] == "fixture"
    assert serialized["news_search_result"]["articles"][0]["url"].startswith(
        "https://example.test/"
    )


@pytest.mark.parametrize(
    ("modules", "report_paths", "ticker", "expected_stage"),
    [
        (
            WorkflowModules(
                ingestion=True,
                financial=True,
                qualitative=False,
                market=False,
                news=False,
                synthesis=True,
                investment_outlook=True,
            ),
            (Path("annual.pdf"),),
            "ACME",
            "financial_extraction",
        ),
        (
            WorkflowModules(
                ingestion=False,
                financial=False,
                qualitative=False,
                market=True,
                news=False,
                synthesis=True,
                investment_outlook=True,
            ),
            (),
            "ACME",
            "market_intelligence",
        ),
        (
            WorkflowModules(
                ingestion=False,
                financial=False,
                qualitative=False,
                market=False,
                news=True,
                synthesis=True,
                investment_outlook=True,
            ),
            (),
            None,
            "news_collection",
        ),
    ],
)
def test_single_engine_workflows_run_independently(
    modules: WorkflowModules,
    report_paths: tuple[Path, ...],
    ticker: str | None,
    expected_stage: str,
):
    config = replace(_input().config, modules=modules)
    workflow_input = replace(
        _input(config=config, report_paths=report_paths),
        ticker=ticker,
        exchange="NSE" if ticker else None,
    )

    result = run_workflow(workflow_input, _services())

    assert _stage(result, expected_stage).output_available
    assert result.synthesis_result is not None
    assert result.investment_outlook is not None
    assert result.status != "failed"


def test_duplicate_report_paths_are_processed_once():
    calls: list[Path] = []

    def ingest(path: str | Path) -> IngestedDocument:
        calls.append(Path(path))
        return _document(path)

    result = run_workflow(
        _input(report_paths=(Path("annual.pdf"), Path("annual.pdf"))),
        _services(ingest=ingest),
    )

    assert calls == [Path("annual.pdf")]
    assert len(result.financial_extractions) == 1
    assert any("Duplicate report path skipped" in item for item in result.warnings)


def test_provider_failure_does_not_discard_successful_provider_results():
    config = replace(
        _input().config,
        news_providers=("gnews", "finnhub"),
    )

    def fail_gnews(_config):
        raise RuntimeError("GNews unavailable")

    def collect(providers, _context, **_kwargs):
        assert providers[0].provider_name == "fixture"
        return NewsSearchResult(articles=(_news_article(provider="finnhub"),))

    result = run_workflow(
        _input(config=config),
        _services(gnews_factory=fail_gnews, news_collector=collect),
    )

    assert result.news_search_result is not None
    assert [item.provider for item in result.news_search_result.articles] == ["finnhub"]
    assert result.news_search_result.errors[0].provider == "gnews"
    assert _stage(result, "news_collection").status == "completed_with_warnings"
    assert result.synthesis_result is not None


def test_failed_market_branch_preserves_financial_and_news_synthesis():
    def fail_market(_timeout):
        raise RuntimeError("market service offline")

    result = run_workflow(
        _input(),
        _services(market_factory=fail_market),
    )

    assert _stage(result, "market_intelligence").status == "failed"
    assert _stage(result, "cross_source_synthesis").output_available
    assert result.synthesis_result is not None
    market_coverage = next(
        item
        for item in result.synthesis_result.engine_coverage
        if item.engine == "market"
    )
    assert market_coverage.status == "failed"
    assert result.status == "completed_with_warnings"


def test_market_benchmark_and_user_supplied_event_are_returned_with_provenance():
    workflow_input = replace(
        _input(),
        market_benchmark="NIFTY 50",
        market_event_date=date(2025, 1, 3),
        market_event_type="quarterly_results",
        market_event_source="exchange filing",
        market_event_source_reference="https://example.test/filing",
    )

    result = run_workflow(workflow_input, _services())

    assert result.market_data
    assert result.market_data[0].instrument.ticker == "ACME.NS"
    assert result.benchmark_data is not None
    assert result.benchmark_data.instrument.ticker == "^NSEI"
    assert result.market_event_analyses[0].event.event_date == date(2025, 1, 3)
    assert result.market_event_analyses[0].event.source_reference == (
        "https://example.test/filing"
    )
    assert len(result.market_provenance) == 2


@pytest.mark.parametrize(
    ("failed_stage", "service_factory", "skipped_stage"),
    [
        (
            "financial_extraction",
            _services_with_extraction_failure,
            "financial_normalization",
        ),
        (
            "financial_normalization",
            _services_with_normalization_failure,
            "financial_calculations",
        ),
        (
            "qualitative_analysis",
            _services_with_qualitative_failure,
            None,
        ),
        (
            "news_analysis",
            _services_with_news_analysis_failure,
            None,
        ),
    ],
)
def test_individual_engine_failures_are_reported_without_blocking_other_branches(
    failed_stage: str,
    service_factory: Callable[[], WorkflowServices],
    skipped_stage: str | None,
):
    result = run_workflow(
        _input(),
        service_factory(),
    )

    assert _stage(result, failed_stage).status == "failed"
    if skipped_stage:
        assert _stage(result, skipped_stage).status == "skipped"
    assert result.synthesis_result is not None
    assert result.status == "completed_with_warnings"


def test_llm_disabled_skips_llm_stages_and_keeps_deterministic_news_path():
    config = replace(
        _input().config,
        local_llm_enabled=False,
        modules=WorkflowModules(
            ingestion=True,
            financial=True,
            qualitative=True,
            market=False,
            news=True,
            synthesis=True,
            investment_outlook=True,
        ),
    )
    services = _services(
        extract=lambda _document: pytest.fail("Financial LLM stage should be skipped."),
        qualitative=lambda *_args: pytest.fail("Qualitative LLM stage should be skipped."),
        news_analyzer=lambda *_args, **_kwargs: pytest.fail(
            "News LLM stage should be skipped."
        ),
    )

    result = run_workflow(_input(config=config), services)

    assert _stage(result, "financial_extraction").skip_reason == "disabled"
    assert _stage(result, "qualitative_analysis").skip_reason == "disabled"
    assert _stage(result, "news_analysis").skip_reason == "disabled"
    assert _stage(result, "news_collection").output_available
    assert result.synthesis_result is not None
    assert result.investment_outlook is not None


def test_separate_company_runs_do_not_share_state():
    first = run_workflow(
        _input(company_name="Acme Industries"),
        _services(),
    )
    second_input = replace(
        _input(
            company_name="Northstar Pharma",
            report_paths=(Path("northstar.pdf"),),
        ),
        company_identifier="northstar",
        industry="pharmaceuticals",
    )
    second = run_workflow(second_input, _services())

    assert first.run_id != second.run_id
    assert first.company.name == "Acme Industries"
    assert second.company.name == "Northstar Pharma"
    assert second.company.identifier == "northstar"
    assert first.financial_extractions[0].observations[0].source_document_id != (
        second.financial_extractions[0].observations[0].source_document_id
    )
    assert first.financial_extractions is not second.financial_extractions


def test_synthesis_failure_is_explicit_and_outlook_is_dependency_skipped():
    def fail_synthesis(_source: SynthesisInput, _use_llm: bool):
        raise RuntimeError("synthesis unavailable")

    result = run_workflow(
        _input(),
        _services(synthesize=fail_synthesis),
    )

    assert _stage(result, "cross_source_synthesis").status == "failed"
    assert _stage(result, "investment_outlook").status == "skipped"
    assert _stage(result, "investment_outlook").skip_reason == "dependency_failed"
    assert result.status == "completed_with_warnings"


def test_outlook_failure_is_reported_without_erasing_synthesis():
    def fail_outlook(_synthesis, _config):
        raise RuntimeError("outlook unavailable")

    result = run_workflow(
        _input(),
        _services(assess_outlook=fail_outlook),
    )

    assert result.synthesis_result is not None
    assert _stage(result, "investment_outlook").status == "failed"
    assert result.status == "completed_with_warnings"


def test_credentials_are_redacted_from_stage_errors_and_serialized_result(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("WORKFLOW_TEST_KEY", "sensitive-value")
    config = replace(
        _input().config,
        gnews=replace(_input().config.gnews, api_key_env="WORKFLOW_TEST_KEY"),
        news_providers=("gnews", "finnhub"),
    )

    def leak_secret(_config):
        raise RuntimeError("api_key=sensitive-value")

    result = run_workflow(
        _input(config=config),
        _services(
            gnews_factory=leak_secret,
            news_collector=lambda *_args, **_kwargs: NewsSearchResult(
                articles=(
                    _news_article(
                        raw_metadata={
                            "api_key": "sensitive-value",
                            "token": "provider-token",
                            "id": "safe",
                        }
                    ),
                )
            ),
        ),
    )

    serialized = result.to_json()
    assert "sensitive-value" not in serialized
    assert "provider-token" not in serialized
    assert "[REDACTED]" in serialized
    assert _stage(result, "news_collection").errors[0].message == (
        "api_key=[REDACTED]"
    )


def test_disabled_modules_and_missing_market_inputs_are_explicit():
    config = WorkflowConfig(
        modules=WorkflowModules(
            ingestion=True,
            financial=False,
            qualitative=False,
            market=True,
            news=False,
            synthesis=False,
            investment_outlook=False,
        ),
        news_providers=(),
    )
    result = run_workflow(
        replace(_input(config=config), ticker=None, exchange=None),
        _services(),
    )

    assert _stage(result, "financial_extraction").skip_reason == "disabled"
    assert _stage(result, "market_intelligence").skip_reason == "missing_inputs"
    assert _stage(result, "news_collection").skip_reason == "disabled"
    assert _stage(result, "cross_source_synthesis").skip_reason == "disabled"
    assert result.data_quality.missing_inputs
