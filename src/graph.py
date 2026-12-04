"""Dependency-aware, synchronous orchestration of the intelligence engines."""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, replace
from datetime import datetime, time as day_time, timedelta, timezone
from pathlib import Path
from typing import Callable, Protocol, Sequence
from uuid import uuid4

from agents.financial_agent import (
    calculate_financial_metrics,
    extract_financial_observations,
    normalize_financial_observations,
)
from agents.finnhub_provider import FinnhubConfig, FinnhubProvider
from agents.gnews_provider import GNewsConfig, GNewsProvider
from agents.investment_outlook_agent import assess_investment_outlook
from agents.market_analysis import (
    analyze_earnings_event,
    calculate_cumulative_return,
    calculate_max_drawdown,
    calculate_volatility,
)
from agents.market_provider import MarketDataProvider
from agents.news_analysis import analyze_news_articles
from agents.news_intelligence import collect_news, deduplicate_news_articles
from agents.news_provider import NewsProvider
from agents.qualitative_agent import (
    analyze_qualitative_document,
    compare_qualitative_documents,
)
from agents.synthesis_agent import synthesize_intelligence
from agents.yfinance_provider import YFinanceProvider
from config import WorkflowConfig
from ingestion.document import IngestedDocument
from ingestion.report_io import are_documents_duplicates, ingest_document
from models.financial import (
    FinancialAnalysisResult,
    FinancialExtractionResult,
    FinancialNormalizationResult,
)
from models.investment_outlook import InvestmentOutlookResult, OutlookScoringConfig
from models.market import (
    EarningsEvent,
    MarketMetricResult,
    build_indian_instrument,
    get_indian_benchmark,
)
from models.news import (
    NewsAnalysisResult,
    NewsArticle,
    NewsCategory,
    NewsCompanyContext,
    NewsProviderFailure,
    NewsSearchResult,
)
from models.qualitative import (
    QualitativeAnalysisResult,
    QualitativeComparisonResult,
    QualitativeDocumentMetadata,
)
from models.synthesis import (
    MarketMetricInput,
    SynthesisCompany,
    SynthesisEngine,
    SynthesisEngineFailure,
    SynthesisInput,
    SynthesisResult,
)
from state import (
    WORKFLOW_STAGES,
    WorkflowDataQuality,
    WorkflowDocumentRecord,
    WorkflowError,
    WorkflowInput,
    WorkflowResult,
    WorkflowSkipReason,
    WorkflowStageName,
    WorkflowStageResult,
    WorkflowStageStatus,
    WorkflowState,
    WorkflowStatus,
)


_CREDENTIAL_ASSIGNMENT = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|token|authorization|"
    r"client[_-]?secret|password)\b\s*(?:=|:)\s*(?:bearer\s+)?"
    r"[^,\s;&]+"
)


class NewsCollector(Protocol):
    def __call__(
        self,
        providers: Sequence[NewsProvider],
        context: NewsCompanyContext,
        *,
        published_from: datetime | None = None,
        published_to: datetime | None = None,
        limit: int = 10,
        language: str | None = "en",
        categories: Sequence[NewsCategory] = (
            "company",
            "industry",
            "macroeconomic",
        ),
    ) -> NewsSearchResult: ...


class NewsAnalyzer(Protocol):
    def __call__(
        self,
        articles: Sequence[NewsArticle],
        *,
        max_articles: int = 20,
    ) -> NewsAnalysisResult: ...


def _market_provider_factory(timeout_seconds: float) -> MarketDataProvider:
    return YFinanceProvider(timeout_seconds=timeout_seconds)


def _synthesize(
    source: SynthesisInput,
    use_llm: bool,
) -> SynthesisResult:
    return synthesize_intelligence(source, use_llm=use_llm)


@dataclass(frozen=True)
class WorkflowServices:
    """Replaceable engine and provider entry points for offline testing."""

    ingest_document: Callable[[str | Path], IngestedDocument] = ingest_document
    extract_financial: Callable[[IngestedDocument], FinancialExtractionResult] = (
        extract_financial_observations
    )
    normalize_financial: Callable[
        [FinancialExtractionResult], FinancialNormalizationResult
    ] = normalize_financial_observations
    calculate_financial: Callable[
        [FinancialNormalizationResult], FinancialAnalysisResult
    ] = calculate_financial_metrics
    analyze_qualitative: Callable[..., QualitativeAnalysisResult] = (
        analyze_qualitative_document
    )
    compare_qualitative: Callable[
        [Sequence[QualitativeAnalysisResult]], QualitativeComparisonResult
    ] = compare_qualitative_documents
    market_provider_factory: Callable[[float], MarketDataProvider] = (
        _market_provider_factory
    )
    gnews_provider_factory: Callable[[GNewsConfig], NewsProvider] = GNewsProvider
    finnhub_provider_factory: Callable[[FinnhubConfig], NewsProvider] = FinnhubProvider
    news_collector: NewsCollector = collect_news
    news_analyzer: NewsAnalyzer = analyze_news_articles
    synthesize: Callable[[SynthesisInput, bool], SynthesisResult] = _synthesize
    assess_outlook: Callable[
        [SynthesisResult, OutlookScoringConfig | None], InvestmentOutlookResult
    ] = assess_investment_outlook


def run_workflow(
    workflow_input: WorkflowInput,
    services: WorkflowServices | None = None,
) -> WorkflowResult:
    """Run enabled branches serially and preserve every stage outcome."""
    runtime = services or WorkflowServices()
    start_time = datetime.now(timezone.utc)
    company = SynthesisCompany(
        name=workflow_input.company_name.strip(),
        identifier=workflow_input.company_identifier,
        ticker=workflow_input.ticker,
        aliases=workflow_input.aliases,
        industry=workflow_input.industry,
        country=workflow_input.country,
        market=workflow_input.market,
    )
    state = WorkflowState(
        inputs=workflow_input,
        run_id=str(uuid4()),
        company=company,
        started_at=start_time,
    )
    secrets = _configured_secrets(workflow_input.config)

    _run_ingestion(state, runtime, secrets)
    _run_financial_extraction(state, runtime, secrets)
    _run_financial_normalization(state, runtime, secrets)
    _run_financial_calculations(state, runtime, secrets)
    _run_qualitative_analysis(state, runtime, secrets)
    _run_market_intelligence(state, runtime, secrets)
    _run_news_collection(state, runtime, secrets)
    _run_news_analysis(state, runtime, secrets)
    _run_synthesis(state, runtime, secrets)
    _run_investment_outlook(state, runtime, secrets)

    ended_at = datetime.now(timezone.utc)
    stages = tuple(state.stages[name] for name in WORKFLOW_STAGES)
    status = _overall_status(state, stages)
    data_quality = _data_quality(state, stages)
    warnings = tuple(
        dict.fromkeys(
            warning
            for stage in stages
            for warning in stage.warnings
        )
    )
    synthesis = state.synthesis_result
    return WorkflowResult(
        run_id=state.run_id,
        company=state.company,
        analysis_date=workflow_input.analysis_date,
        reporting_period=workflow_input.reporting_period,
        started_at=start_time,
        ended_at=ended_at,
        status=status,
        documents=tuple(state.document_records),
        stages=stages,
        data_quality=data_quality,
        financial_extractions=tuple(state.financial_extractions),
        financial_normalizations=tuple(state.financial_normalizations),
        financial_analyses=tuple(state.financial_analyses),
        qualitative_analyses=tuple(state.qualitative_analyses),
        qualitative_comparisons=state.qualitative_comparisons,
        market_metrics=tuple(state.market_metrics),
        market_data=tuple(state.market_data),
        benchmark_data=state.benchmark_data,
        market_event_analyses=tuple(state.market_event_analyses),
        market_provenance=(
            tuple(item.provenance for item in state.market_data)
            + (
                (state.benchmark_data.provenance,)
                if state.benchmark_data is not None
                else ()
            )
        ),
        news_search_result=state.news_search_result,
        news_analysis_result=state.news_analysis_result,
        synthesis_result=synthesis,
        investment_outlook=state.investment_outlook,
        source_references=synthesis.source_references if synthesis else (),
        warnings=warnings,
    )


def _run_ingestion(
    state: WorkflowState,
    services: WorkflowServices,
    secrets: Sequence[str],
) -> None:
    config = state.inputs.config
    if not config.modules.ingestion:
        _skip_stage(state, "document_ingestion", "disabled", "Document ingestion was disabled.")
        return
    if not state.inputs.report_paths:
        _skip_stage(state, "document_ingestion", "missing_inputs", "No report paths were supplied.")
        return

    started = _start_stage(state, "document_ingestion", input_available=True)
    errors: list[WorkflowError] = []
    warnings: list[str] = []
    seen_paths: set[str] = set()
    seen_documents: list[IngestedDocument] = []
    for path in state.inputs.report_paths:
        path_key = os.path.normcase(os.path.abspath(str(path)))
        if path_key in seen_paths:
            warnings.append(f"Duplicate report path skipped: {path.name}.")
            continue
        seen_paths.add(path_key)
        try:
            document = services.ingest_document(path)
        except Exception as exc:
            issue = _exception_error("document_ingestion", exc, secrets)
            errors.append(issue)
            warnings.append(issue.message)
            state.document_records.append(
                WorkflowDocumentRecord(
                    document_id=None,
                    original_filename=path.name or str(path),
                    file_type=path.suffix.lstrip("."),
                    status="failed",
                    document_type=None,
                    reporting_period=state.inputs.reporting_period,
                    errors=(issue.message,),
                )
            )
            continue

        if any(are_documents_duplicates(document, previous) for previous in seen_documents):
            warnings.append(
                f"Duplicate document content skipped: {document.original_filename}."
            )
            state.document_records.append(
                WorkflowDocumentRecord(
                    document_id=document.document_id,
                    original_filename=document.original_filename,
                    file_type=document.file_type,
                    status="duplicate",
                    extraction_method=document.extraction_method,
                    document_type=document.document_type,
                    reporting_period=document.reporting_period,
                    financial_year=document.financial_year,
                    description=document.description,
                )
            )
            continue
        seen_documents.append(document)
        prepared = replace(
            document,
            company=state.inputs.company_name,
            reporting_period=state.inputs.reporting_period or document.reporting_period,
        )
        state.documents.append(prepared)
        warnings.extend(_safe_text(item, secrets) for item in prepared.warnings)
        errors.extend(
            _reported_error("document_ingestion", item, "partial_document", secrets)
            for item in prepared.errors
        )
        state.document_records.append(
            WorkflowDocumentRecord(
                document_id=prepared.document_id,
                original_filename=prepared.original_filename,
                file_type=prepared.file_type,
                status=prepared.status,
                extraction_method=prepared.extraction_method,
                document_type=prepared.document_type,
                reporting_period=prepared.reporting_period,
                financial_year=prepared.financial_year,
                description=prepared.description,
                warnings=tuple(_safe_text(item, secrets) for item in prepared.warnings),
                errors=tuple(_safe_text(item, secrets) for item in prepared.errors),
            )
        )

    usable = _usable_documents(state)
    if not usable:
        warnings.append("No ingested document contained usable text or table content.")
    _finish_stage(
        state,
        "document_ingestion",
        started,
        output_available=bool(usable),
        warnings=warnings,
        errors=errors,
        secrets=secrets,
    )


def _run_financial_extraction(
    state: WorkflowState,
    services: WorkflowServices,
    secrets: Sequence[str],
) -> None:
    if not state.inputs.config.modules.financial:
        _skip_stage(state, "financial_extraction", "disabled", "Financial intelligence was disabled.")
        return
    if not state.inputs.config.local_llm_enabled:
        _skip_stage(state, "financial_extraction", "disabled", "Financial extraction requires the local LLM, which is disabled.")
        return
    documents = _usable_documents(state)
    if not documents:
        reason = "dependency_failed" if state.inputs.report_paths else "missing_inputs"
        _skip_stage(
            state,
            "financial_extraction",
            reason,
            "No usable ingested reports are available for financial extraction.",
        )
        return

    started = _start_stage(state, "financial_extraction", input_available=True)
    errors: list[WorkflowError] = []
    warnings: list[str] = []
    for document in documents:
        try:
            result = services.extract_financial(document)
        except Exception as exc:
            issue = _exception_error("financial_extraction", exc, secrets)
            errors.append(issue)
            warnings.append(issue.message)
            continue
        state.financial_extractions.append(result)
        warnings.extend(_safe_text(item, secrets) for item in result.warnings)
        errors.extend(
            _reported_error("financial_extraction", item, "engine_reported_error", secrets)
            for item in result.errors
        )
    output_available = any(item.observations for item in state.financial_extractions)
    if not output_available:
        warnings.append("Financial extraction produced no observations.")
    _finish_stage(
        state,
        "financial_extraction",
        started,
        output_available=output_available,
        warnings=warnings,
        errors=errors,
        secrets=secrets,
    )


def _run_financial_normalization(
    state: WorkflowState,
    services: WorkflowServices,
    secrets: Sequence[str],
) -> None:
    if not state.inputs.config.modules.financial:
        _skip_stage(state, "financial_normalization", "disabled", "Financial intelligence was disabled.")
        return
    observations = [
        item
        for result in state.financial_extractions
        for item in result.observations
    ]
    if not state.financial_extractions:
        reason = (
            "dependency_failed"
            if state.stages["financial_extraction"].status == "failed"
            else "no_usable_data"
        )
        _skip_stage(
            state,
            "financial_normalization",
            reason,
            "No financial extraction results are available to normalize.",
        )
        return
    if not observations:
        _skip_stage(
            state,
            "financial_normalization",
            "no_usable_data",
            "Extraction returned no observations; normalization was not run.",
        )
        return

    started = _start_stage(state, "financial_normalization", input_available=True)
    errors: list[WorkflowError] = []
    warnings: list[str] = []
    for extraction in state.financial_extractions:
        if not extraction.observations:
            continue
        try:
            result = services.normalize_financial(extraction)
        except Exception as exc:
            issue = _exception_error("financial_normalization", exc, secrets)
            errors.append(issue)
            warnings.append(issue.message)
            continue
        state.financial_normalizations.append(result)
        warnings.extend(
            _safe_text(issue.message, secrets)
            for issue in result.issues
            if issue.status in {"warning", "invalid", "unresolved"}
        )
    output_available = any(
        result.observations for result in state.financial_normalizations
    )
    if not output_available:
        warnings.append("Normalization produced no observation records.")
    _finish_stage(
        state,
        "financial_normalization",
        started,
        output_available=output_available,
        warnings=warnings,
        errors=errors,
        secrets=secrets,
    )


def _run_financial_calculations(
    state: WorkflowState,
    services: WorkflowServices,
    secrets: Sequence[str],
) -> None:
    if not state.inputs.config.modules.financial:
        _skip_stage(state, "financial_calculations", "disabled", "Financial intelligence was disabled.")
        return
    if not state.financial_normalizations:
        reason = (
            "dependency_failed"
            if state.stages["financial_normalization"].status == "failed"
            else "no_usable_data"
        )
        _skip_stage(
            state,
            "financial_calculations",
            reason,
            "No normalized financial data is available for calculations.",
        )
        return
    usable = [
        item
        for result in state.financial_normalizations
        for item in result.observations
        if item.is_calculation_eligible
    ]
    if not usable:
        _skip_stage(
            state,
            "financial_calculations",
            "no_usable_data",
            "No normalized observations passed calculation eligibility checks.",
        )
        return

    started = _start_stage(state, "financial_calculations", input_available=True)
    errors: list[WorkflowError] = []
    warnings: list[str] = []
    for normalization in state.financial_normalizations:
        if not any(item.is_calculation_eligible for item in normalization.observations):
            continue
        try:
            result = services.calculate_financial(normalization)
        except Exception as exc:
            issue = _exception_error("financial_calculations", exc, secrets)
            errors.append(issue)
            warnings.append(issue.message)
            continue
        state.financial_analyses.append(result)
        warnings.extend(
            _safe_text(issue.reason, secrets)
            for issue in result.issues
            if issue.status in {"warning", "invalid", "unresolved"}
        )
    output_available = any(
        result.derived_metrics for result in state.financial_analyses
    )
    if not output_available:
        warnings.append("No derived financial metrics were available.")
    _finish_stage(
        state,
        "financial_calculations",
        started,
        output_available=output_available,
        warnings=warnings,
        errors=errors,
        secrets=secrets,
    )


def _run_qualitative_analysis(
    state: WorkflowState,
    services: WorkflowServices,
    secrets: Sequence[str],
) -> None:
    if not state.inputs.config.modules.qualitative:
        _skip_stage(state, "qualitative_analysis", "disabled", "Qualitative intelligence was disabled.")
        return
    if not state.inputs.config.local_llm_enabled:
        _skip_stage(state, "qualitative_analysis", "disabled", "Qualitative analysis requires the local LLM, which is disabled.")
        return
    documents = _usable_documents(state)
    if not documents:
        reason = "dependency_failed" if state.inputs.report_paths else "missing_inputs"
        _skip_stage(
            state,
            "qualitative_analysis",
            reason,
            "No usable ingested reports are available for qualitative analysis.",
        )
        return

    started = _start_stage(state, "qualitative_analysis", input_available=True)
    errors: list[WorkflowError] = []
    warnings: list[str] = []
    for document in documents:
        financial_observations = tuple(
            observation
            for result in state.financial_extractions
            for observation in result.observations
            if observation.source_document_id == document.document_id
        )
        metadata = QualitativeDocumentMetadata(
            company_name=state.inputs.company_name,
            company_identifier=state.inputs.company_identifier,
            ticker=state.inputs.ticker,
            document_type=document.document_type,
            reporting_period=(
                state.inputs.reporting_period or document.reporting_period
            ),
            financial_year=document.financial_year,
        )
        try:
            result = services.analyze_qualitative(
                document,
                metadata,
                financial_observations,
            )
        except Exception as exc:
            issue = _exception_error("qualitative_analysis", exc, secrets)
            errors.append(issue)
            warnings.append(issue.message)
            continue
        state.qualitative_analyses.append(result)
        warnings.extend(_safe_text(item, secrets) for item in result.warnings)
        errors.extend(
            _reported_error("qualitative_analysis", item, "engine_reported_error", secrets)
            for item in result.errors
        )

    if len(state.qualitative_analyses) > 1:
        try:
            state.qualitative_comparisons = services.compare_qualitative(
                state.qualitative_analyses
            )
            warnings.extend(
                _safe_text(issue.reason, secrets)
                for issue in state.qualitative_comparisons.issues
            )
        except Exception as exc:
            issue = _exception_error("qualitative_analysis", exc, secrets)
            errors.append(issue)
            warnings.append(issue.message)
    output_available = any(
        result.observations for result in state.qualitative_analyses
    )
    if not output_available:
        warnings.append("Qualitative analysis produced no observations.")
    _finish_stage(
        state,
        "qualitative_analysis",
        started,
        output_available=output_available,
        warnings=warnings,
        errors=errors,
        secrets=secrets,
    )


def _run_market_intelligence(
    state: WorkflowState,
    services: WorkflowServices,
    secrets: Sequence[str],
) -> None:
    if not state.inputs.config.modules.market:
        _skip_stage(state, "market_intelligence", "disabled", "Market intelligence was disabled.")
        return
    market_fields = (
        ("ticker", state.inputs.ticker),
        ("market date range", state.inputs.market_start_date and state.inputs.market_end_date),
    )
    missing = [name for name, value in market_fields if not value]
    if missing:
        _skip_stage(
            state,
            "market_intelligence",
            "missing_inputs",
            f"Missing required market input(s): {', '.join(missing)}.",
        )
        return
    assert state.inputs.ticker is not None
    assert state.inputs.market_start_date is not None
    assert state.inputs.market_end_date is not None
    if (
        state.inputs.exchange is None
        and not state.inputs.ticker.upper().endswith((".NS", ".BO"))
    ):
        _skip_stage(
            state,
            "market_intelligence",
            "missing_inputs",
            "An NSE/BSE exchange is required for an unsuffixed ticker.",
        )
        return

    started = _start_stage(state, "market_intelligence", input_available=True)
    errors: list[WorkflowError] = []
    warnings: list[str] = []
    data = None
    provider = None
    try:
        instrument = build_indian_instrument(
            ticker=state.inputs.ticker,
            exchange=state.inputs.exchange,
            company_identifier=state.inputs.company_identifier,
            company_name=state.inputs.company_name,
        )
        provider = services.market_provider_factory(
            state.inputs.config.market_data_timeout_seconds
        )
        data = provider.fetch_daily_history(
            instrument,
            state.inputs.market_start_date,
            state.inputs.market_end_date,
            price_basis=state.inputs.config.market_price_basis,
        )
        state.market_data.append(data)
        warnings.extend(_safe_text(item.message, secrets) for item in data.warnings)
        if not data.bars:
            warnings.append("Market provider returned no daily bars.")
        else:
            actual_start = min(item.date for item in data.bars)
            actual_end = max(item.date for item in data.bars)
            metrics: tuple[MarketMetricResult, ...] = (
                calculate_cumulative_return(
                    data,
                    actual_start,
                    actual_end,
                    state.inputs.config.market_price_basis,
                ),
                calculate_max_drawdown(
                    data,
                    actual_start,
                    actual_end,
                    state.inputs.config.market_price_basis,
                ),
                calculate_volatility(
                    data,
                    actual_start,
                    actual_end,
                    state.inputs.config.market_price_basis,
                    min_observations=state.inputs.config.market_volatility_min_observations,
                ),
            )
            state.market_metrics.extend(
                MarketMetricInput(
                    metric=metric,
                    instrument=data.instrument,
                    provenance=data.provenance,
                )
                for metric in metrics
            )
            warnings.extend(
                _safe_text(
                    f"{metric.metric_name}: {metric.reason}",
                    secrets,
                )
                for metric in metrics
                if not metric.sufficient and metric.reason
            )
    except Exception as exc:
        issue = _exception_error("market_intelligence", exc, secrets)
        errors.append(issue)
        warnings.append(issue.message)

    if data is not None and provider is not None and (
        state.inputs.market_benchmark or state.inputs.market_event_date
    ):
        if state.inputs.market_benchmark:
            try:
                benchmark = get_indian_benchmark(state.inputs.market_benchmark)
                state.benchmark_data = provider.fetch_daily_history(
                    benchmark,
                    state.inputs.market_start_date,
                    state.inputs.market_end_date,
                    price_basis=state.inputs.config.market_price_basis,
                )
                warnings.extend(
                    _safe_text(item.message, secrets)
                    for item in state.benchmark_data.warnings
                )
            except Exception as exc:
                issue = _exception_error("market_intelligence", exc, secrets)
                errors.append(issue)
                warnings.append(issue.message)

        if state.inputs.market_event_date:
            try:
                event = EarningsEvent(
                    company_identifier=state.inputs.company_identifier,
                    ticker=data.instrument.ticker,
                    event_date=state.inputs.market_event_date,
                    event_type=state.inputs.market_event_type or "unspecified",
                    source=state.inputs.market_event_source or "user supplied",
                    source_reference=state.inputs.market_event_source_reference,
                    reporting_period=state.inputs.reporting_period,
                )
                event_analysis = analyze_earnings_event(
                    data,
                    event,
                    state.benchmark_data,
                    price_basis=state.inputs.config.market_price_basis,
                )
                state.market_event_analyses.append(event_analysis)
                warnings.extend(
                    _safe_text(item.message, secrets)
                    for item in event_analysis.warnings
                )
            except Exception as exc:
                issue = _exception_error("market_intelligence", exc, secrets)
                errors.append(issue)
                warnings.append(issue.message)

    output_available = bool(state.market_data)
    _finish_stage(
        state,
        "market_intelligence",
        started,
        output_available=output_available,
        warnings=warnings,
        errors=errors,
        secrets=secrets,
    )


def _run_news_collection(
    state: WorkflowState,
    services: WorkflowServices,
    secrets: Sequence[str],
) -> None:
    config = state.inputs.config
    if not config.modules.news:
        _skip_stage(state, "news_collection", "disabled", "News intelligence was disabled.")
        return
    if not config.news_providers:
        _skip_stage(state, "news_collection", "missing_inputs", "No news providers are enabled.")
        return

    started = _start_stage(state, "news_collection", input_available=True)
    errors: list[WorkflowError] = []
    provider_failures: list[NewsProviderFailure] = []
    warnings: list[str] = []
    article_records: list[NewsArticle] = []
    duplicate_records = []
    successful_provider_runs = 0
    context = NewsCompanyContext(
        company_name=state.inputs.company_name,
        aliases=state.inputs.aliases,
        ticker=state.inputs.ticker,
        exchange=state.inputs.exchange,
        country=state.inputs.country,
        country_code=state.inputs.country_code,
        market=state.inputs.market,
        industry=state.inputs.industry,
        competitors=state.inputs.competitors,
        company_identifier=state.inputs.company_identifier,
        finnhub_symbol=state.inputs.finnhub_symbol,
    )
    published_from, published_to = _news_range(state.inputs)
    factories: dict[str, Callable[[], NewsProvider]] = {
        "gnews": lambda: services.gnews_provider_factory(config.gnews),
        "finnhub": lambda: services.finnhub_provider_factory(config.finnhub),
    }
    for provider_name in config.news_providers:
        try:
            provider = factories[provider_name]()
        except Exception as exc:
            issue = _exception_error("news_collection", exc, secrets)
            errors.append(issue)
            warnings.append(issue.message)
            provider_failures.append(
                NewsProviderFailure(
                    provider=provider_name,
                    code="provider_unavailable",
                    message=issue.message,
                    category="company",
                )
            )
            continue
        try:
            result = services.news_collector(
                (provider,),
                context,
                published_from=published_from,
                published_to=published_to,
                limit=config.news_limit,
                language=config.news_language,
                categories=config.news_categories,
            )
        except Exception as exc:
            issue = _exception_error("news_collection", exc, secrets)
            errors.append(issue)
            warnings.append(issue.message)
            provider_failures.append(
                NewsProviderFailure(
                    provider=provider_name,
                    code="provider_unavailable",
                    message=issue.message,
                    category="company",
                )
            )
            continue
        provider_failures.extend(
            replace(item, message=_safe_text(item.message, secrets))
            for item in result.errors
        )
        warnings.extend(_safe_text(item, secrets) for item in result.warnings)
        article_records.extend(result.articles)
        duplicate_records.extend(result.duplicates)
        if result.articles or not result.errors:
            successful_provider_runs += 1

    deduplicated_articles, cross_provider_duplicates = deduplicate_news_articles(
        article_records
    )
    duplicate_records.extend(cross_provider_duplicates)
    if not deduplicated_articles:
        warnings.append("No news articles were returned by the enabled providers.")
    if provider_failures:
        warnings.extend(
            f"{item.provider} {item.code}: {_safe_text(item.message, secrets)}"
            for item in provider_failures
        )
    state.news_search_result = NewsSearchResult(
        articles=deduplicated_articles,
        duplicates=tuple(duplicate_records),
        errors=tuple(provider_failures),
        warnings=tuple(dict.fromkeys(warnings)),
    )
    output_available = successful_provider_runs > 0
    if not output_available and not errors:
        errors.extend(
            _reported_error(
                "news_collection",
                f"{item.provider} {item.code}: {item.message}",
                f"provider_{item.code}",
                secrets,
            )
            for item in provider_failures
        )
    _finish_stage(
        state,
        "news_collection",
        started,
        output_available=output_available,
        warnings=warnings,
        errors=errors,
        secrets=secrets,
    )


def _run_news_analysis(
    state: WorkflowState,
    services: WorkflowServices,
    secrets: Sequence[str],
) -> None:
    if not state.inputs.config.modules.news:
        _skip_stage(state, "news_analysis", "disabled", "News intelligence was disabled.")
        return
    if not state.inputs.config.local_llm_enabled:
        _skip_stage(state, "news_analysis", "disabled", "News analysis requires the local LLM, which is disabled.")
        return
    search_result = state.news_search_result
    if search_result is None or not search_result.articles:
        reason = (
            "dependency_failed"
            if state.stages["news_collection"].status == "failed"
            else "no_usable_data"
        )
        _skip_stage(
            state,
            "news_analysis",
            reason,
            "No collected articles are available for news analysis.",
        )
        return

    started = _start_stage(state, "news_analysis", input_available=True)
    errors: list[WorkflowError] = []
    warnings: list[str] = []
    try:
        result = services.news_analyzer(
            search_result.articles,
            max_articles=state.inputs.config.news_analysis_max_articles,
        )
        state.news_analysis_result = result
        warnings.extend(_safe_text(item, secrets) for item in result.warnings)
        errors.extend(
            _reported_error("news_analysis", item, "engine_reported_error", secrets)
            for item in result.errors
        )
        if not result.assessments:
            warnings.append("News analysis produced no article assessments.")
    except Exception as exc:
        issue = _exception_error("news_analysis", exc, secrets)
        errors.append(issue)
        warnings.append(issue.message)
    _finish_stage(
        state,
        "news_analysis",
        started,
        output_available=bool(
            state.news_analysis_result
            and state.news_analysis_result.assessments
        ),
        warnings=warnings,
        errors=errors,
        secrets=secrets,
    )


def _run_synthesis(
    state: WorkflowState,
    services: WorkflowServices,
    secrets: Sequence[str],
) -> None:
    if not state.inputs.config.modules.synthesis:
        _skip_stage(state, "cross_source_synthesis", "disabled", "Cross-source synthesis was disabled.")
        return
    if not _has_usable_intelligence(state):
        _skip_stage(
            state,
            "cross_source_synthesis",
            "no_usable_data",
            "Synthesis requires at least one usable upstream intelligence result.",
        )
        return

    started = _start_stage(state, "cross_source_synthesis", input_available=True)
    errors: list[WorkflowError] = []
    warnings = [
        warning
        for stage in state.stages.values()
        for warning in stage.warnings
    ]
    engine_failures = _engine_failures(state)
    source = SynthesisInput(
        company=state.company,
        analysis_date=state.inputs.analysis_date,
        reporting_period=state.inputs.reporting_period,
        financial_extractions=tuple(state.financial_extractions),
        financial_normalizations=tuple(state.financial_normalizations),
        financial_analyses=tuple(state.financial_analyses),
        qualitative_analyses=tuple(state.qualitative_analyses),
        qualitative_comparisons=(
            (state.qualitative_comparisons,)
            if state.qualitative_comparisons
            else ()
        ),
        market_metrics=tuple(state.market_metrics),
        market_event_analyses=tuple(state.market_event_analyses),
        news_search_results=(
            (state.news_search_result,) if state.news_search_result else ()
        ),
        news_analyses=(
            (state.news_analysis_result,) if state.news_analysis_result else ()
        ),
        market_news_max_days=state.inputs.config.synthesis_market_news_max_days,
        engine_failures=engine_failures,
        warnings=tuple(warnings),
    )
    try:
        state.synthesis_result = services.synthesize(
            source,
            state.inputs.config.local_llm_enabled,
        )
    except Exception as exc:
        issue = _exception_error("cross_source_synthesis", exc, secrets)
        errors.append(issue)
        warnings.append(issue.message)
    if state.synthesis_result:
        warnings.extend(
            _safe_text(item, secrets)
            for item in (*state.synthesis_result.warnings, *state.synthesis_result.errors)
        )
    _finish_stage(
        state,
        "cross_source_synthesis",
        started,
        output_available=state.synthesis_result is not None,
        warnings=warnings,
        errors=errors,
        secrets=secrets,
    )


def _run_investment_outlook(
    state: WorkflowState,
    services: WorkflowServices,
    secrets: Sequence[str],
) -> None:
    if not state.inputs.config.modules.investment_outlook:
        _skip_stage(state, "investment_outlook", "disabled", "Investment outlook was disabled.")
        return
    if state.synthesis_result is None:
        _skip_stage(
            state,
            "investment_outlook",
            "dependency_failed",
            "Investment outlook requires a completed synthesis result.",
        )
        return

    started = _start_stage(state, "investment_outlook", input_available=True)
    warnings: list[str] = []
    errors: list[WorkflowError] = []
    scoring_config = state.inputs.config.outlook_scoring
    if not state.inputs.config.local_llm_enabled and scoring_config.generate_narrative:
        scoring_config = replace(scoring_config, generate_narrative=False)
    try:
        state.investment_outlook = services.assess_outlook(
            state.synthesis_result,
            scoring_config,
        )
        warnings.extend(
            _safe_text(item, secrets)
            for item in state.investment_outlook.warnings
        )
        if state.investment_outlook.overall_score is None:
            warnings.append("Outlook completed without a score because directional evidence was unavailable.")
    except Exception as exc:
        issue = _exception_error("investment_outlook", exc, secrets)
        errors.append(issue)
        warnings.append(issue.message)
    _finish_stage(
        state,
        "investment_outlook",
        started,
        output_available=state.investment_outlook is not None,
        warnings=warnings,
        errors=errors,
        secrets=secrets,
    )


def _start_stage(
    state: WorkflowState,
    name: WorkflowStageName,
    *,
    input_available: bool,
) -> float:
    now = datetime.now(timezone.utc)
    state.stages[name] = WorkflowStageResult(
        name=name,
        status="running",
        started_at=now,
        input_available=input_available,
    )
    return time.perf_counter()


def _finish_stage(
    state: WorkflowState,
    name: WorkflowStageName,
    started: float,
    *,
    output_available: bool,
    warnings: Sequence[str] = (),
    errors: Sequence[WorkflowError] = (),
    secrets: Sequence[str] = (),
) -> None:
    previous = state.stages[name]
    ended = datetime.now(timezone.utc)
    safe_warnings = tuple(dict.fromkeys(_safe_text(item, secrets) for item in warnings if item))
    safe_errors = tuple(
        replace(item, message=_safe_text(item.message, secrets))
        for item in errors
    )
    if safe_errors and not output_available:
        status: WorkflowStageStatus = "failed"
    elif safe_errors or safe_warnings or not output_available:
        status = "completed_with_warnings"
    else:
        status = "completed"
    state.stages[name] = replace(
        previous,
        status=status,
        ended_at=ended,
        duration_seconds=round(time.perf_counter() - started, 6),
        output_available=output_available,
        warnings=safe_warnings,
        errors=safe_errors,
    )


def _skip_stage(
    state: WorkflowState,
    name: WorkflowStageName,
    reason: WorkflowSkipReason,
    message: str,
) -> None:
    now = datetime.now(timezone.utc)
    state.stages[name] = WorkflowStageResult(
        name=name,
        status="skipped",
        skip_reason=reason,
        skip_message=message,
        started_at=now,
        ended_at=now,
        duration_seconds=0.0,
    )


def _exception_error(
    stage: WorkflowStageName,
    exc: Exception,
    secrets: Sequence[str],
) -> WorkflowError:
    code = getattr(exc, "code", None)
    return WorkflowError(
        stage=stage,
        code=code if isinstance(code, str) else f"{stage}_failed",
        message=_safe_text(str(exc) or "The stage failed without an error message.", secrets),
        exception_type=type(exc).__name__,
    )


def _reported_error(
    stage: WorkflowStageName,
    message: str,
    code: str,
    secrets: Sequence[str],
) -> WorkflowError:
    return WorkflowError(
        stage=stage,
        code=code,
        message=_safe_text(message, secrets),
    )


def _safe_text(value: str, secrets: Sequence[str]) -> str:
    message = value
    for secret in secrets:
        if secret:
            message = message.replace(secret, "[REDACTED]")
    return _CREDENTIAL_ASSIGNMENT.sub(
        lambda match: f"{match.group(1)}=[REDACTED]",
        message,
    )


def _configured_secrets(config: WorkflowConfig) -> tuple[str, ...]:
    names = (config.gnews.api_key_env, config.finnhub.api_key_env)
    return tuple(
        value
        for name in names
        if (value := os.environ.get(name))
    )


def _usable_documents(state: WorkflowState) -> list[IngestedDocument]:
    return [
        item
        for item in state.documents
        if item.status != "failed"
        and (item.extracted_text.strip() or item.extracted_tables)
    ]


def _news_range(workflow_input: WorkflowInput) -> tuple[datetime, datetime]:
    default_end = datetime.combine(
        workflow_input.analysis_date,
        day_time.max,
        tzinfo=timezone.utc,
    )
    end = workflow_input.news_published_to or default_end
    start = workflow_input.news_published_from or (
        end - timedelta(days=workflow_input.config.news_lookback_days)
    )
    return start, end


def _has_usable_intelligence(state: WorkflowState) -> bool:
    return bool(
        any(result.observations for result in state.financial_extractions)
        or any(result.observations for result in state.qualitative_analyses)
        or any(metric.metric.value is not None for metric in state.market_metrics)
        or (
            state.news_search_result
            and state.news_search_result.articles
        )
    )


def _engine_failures(state: WorkflowState) -> tuple[SynthesisEngineFailure, ...]:
    stage_engines: dict[WorkflowStageName, SynthesisEngine] = {
        "financial_extraction": "financial",
        "financial_normalization": "financial",
        "financial_calculations": "financial",
        "qualitative_analysis": "qualitative",
        "market_intelligence": "market",
        "news_collection": "news",
        "news_analysis": "news",
    }
    failures: list[SynthesisEngineFailure] = []
    for stage_name, engine in stage_engines.items():
        stage = state.stages[stage_name]
        if not stage.errors:
            continue
        for error in stage.errors:
            failures.append(
                SynthesisEngineFailure(
                    engine=engine,
                    message=error.message,
                    code=error.code,
                )
            )
    return tuple(failures)


def _overall_status(
    state: WorkflowState,
    stages: Sequence[WorkflowStageResult],
) -> WorkflowStatus:
    if not _has_usable_intelligence(state):
        return "failed"
    if any(stage.status in {"failed", "completed_with_warnings"} for stage in stages):
        return "completed_with_warnings"
    if any(
        stage.status == "skipped" and stage.skip_reason != "disabled"
        for stage in stages
    ):
        return "completed_with_warnings"
    return "completed"


def _data_quality(
    state: WorkflowState,
    stages: Sequence[WorkflowStageResult],
) -> WorkflowDataQuality:
    missing_inputs: list[str] = []
    if state.inputs.config.modules.ingestion and not state.inputs.report_paths:
        missing_inputs.append("No report paths were supplied.")
    if state.inputs.config.modules.market:
        if not state.inputs.ticker:
            missing_inputs.append("No market ticker was supplied.")
        if state.inputs.market_start_date is None or state.inputs.market_end_date is None:
            missing_inputs.append("A market date range was not supplied.")
    if state.inputs.config.modules.news and not state.inputs.config.news_providers:
        missing_inputs.append("No news provider is enabled.")

    failed = tuple(stage.name for stage in stages if stage.status == "failed")
    skipped = tuple(stage.name for stage in stages if stage.status == "skipped")
    partial = tuple(
        stage.name for stage in stages if stage.status == "completed_with_warnings"
    )
    limitations = [
        stage.skip_message
        for stage in stages
        if stage.status == "skipped"
        and stage.skip_reason != "disabled"
        and stage.skip_message
    ]
    limitations.extend(
        warning for stage in stages for warning in stage.warnings
    )
    coverage = (
        state.investment_outlook.coverage
        if state.investment_outlook
        else 0.0
    )
    return WorkflowDataQuality(
        missing_inputs=tuple(dict.fromkeys(missing_inputs)),
        failed_stages=failed,
        skipped_stages=skipped,
        partial_stages=partial,
        evidence_coverage=coverage,
        limitations=tuple(dict.fromkeys(limitations)),
    )
