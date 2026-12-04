"""Isolated IPO orchestration; the listed-company ``run_workflow`` stays unchanged."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence
from uuid import uuid4

from agents.financial_agent import (
    calculate_financial_metrics,
    extract_financial_observations,
    normalize_financial_observations,
)
from agents.market_provider import MarketDataProvider
from agents.qualitative_agent import analyze_qualitative_document
from agents.synthesis_agent import synthesize_intelligence
from agents.yfinance_provider import YFinanceProvider
from ingestion.document import IngestedDocument
from ingestion.report_io import are_documents_duplicates, ingest_document
from models.financial import (
    FinancialAnalysisResult,
    FinancialExtractionResult,
    FinancialNormalizationResult,
)
from models.market import HistoricalMarketData, get_indian_benchmark
from models.qualitative import QualitativeAnalysisResult
from models.synthesis import SynthesisCompany, SynthesisInput, SynthesisResult

from ipo.assessment import assess_ipo
from ipo.financial import build_financial_profile
from ipo.models import (
    IPOAssessment,
    IPOCrossSourceSynthesis,
    IPODocument,
    IPOEvidenceReference,
    IPOIssue,
    IPOPeerComparison,
    IPOProviderResult,
    IPOStageError,
    IPOStageName,
    IPOStageResult,
    IPOStageStatus,
    IPOSubscriptionProviderResult,
    IPOWorkflowInput,
    IPOWorkflowResult,
)
from ipo.peers import compare_peers
from ipo.providers import (
    BSEIPOProvider,
    BSESubscriptionProvider,
    IPOProvider,
    NSEIPOProvider,
    NSESubscriptionProvider,
    SubscriptionProvider,
    combine_discovery_results,
    validate_issue_metadata,
)
from ipo.subscription import summarize_subscriptions
from ipo.synthesis import synthesize_ipo_evidence
from ipo.valuation import calculate_eip, generate_scenarios, value_issue


_STAGE_ORDER: tuple[IPOStageName, ...] = (
    "discovery",
    "metadata_validation",
    "document_ingestion",
    "financial_extraction",
    "financial_normalization",
    "financial_analysis",
    "qualitative_analysis",
    "peer_analysis",
    "market_environment",
    "valuation",
    "scenarios",
    "eip",
    "subscription",
    "cross_source_synthesis",
    "assessment",
    "report_generation",
)
_SECRET_PATTERN = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|token|authorization|"
    r"client[_-]?secret|password)\b\s*(?:=|:)\s*(?:bearer\s+)?[^,\s;&]+"
)


@dataclass(frozen=True)
class IPOWorkflowServices:
    """Injectable engines/providers for deterministic offline testing."""

    discovery_providers: tuple[IPOProvider, ...] = field(
        default_factory=lambda: (NSEIPOProvider(), BSEIPOProvider())
    )
    subscription_providers: tuple[SubscriptionProvider, ...] = field(
        default_factory=lambda: (
            NSESubscriptionProvider(),
            BSESubscriptionProvider(),
        )
    )
    ingest: Callable[[str | Path], IngestedDocument] = ingest_document
    extract_financial: Callable[
        [IngestedDocument], FinancialExtractionResult
    ] = extract_financial_observations
    normalize_financial: Callable[
        [FinancialExtractionResult], FinancialNormalizationResult
    ] = normalize_financial_observations
    calculate_financial: Callable[
        [FinancialNormalizationResult], FinancialAnalysisResult
    ] = calculate_financial_metrics
    analyze_qualitative: Callable[..., QualitativeAnalysisResult] = (
        analyze_qualitative_document
    )
    market_provider_factory: Callable[[], MarketDataProvider] = YFinanceProvider
    synthesize: Callable[[SynthesisInput, bool], SynthesisResult] = (
        lambda source, use_llm: synthesize_intelligence(source, use_llm=use_llm)
    )


def run_ipo_workflow(
    workflow_input: IPOWorkflowInput,
    services: IPOWorkflowServices | None = None,
) -> IPOWorkflowResult:
    """Run isolated IPO stages serially and retain partial outputs on failure."""
    runtime = services or IPOWorkflowServices()
    started_at = datetime.now(timezone.utc)
    stages: dict[IPOStageName, IPOStageResult] = {}
    discovered: tuple[IPOProviderResult, ...] = ()
    issue = workflow_input.issue
    documents: list[IngestedDocument] = []
    document_records: list[IPODocument] = []
    extractions: list[FinancialExtractionResult] = []
    normalizations: list[FinancialNormalizationResult] = []
    calculations: list[FinancialAnalysisResult] = []
    qualitative: list[QualitativeAnalysisResult] = []
    profile = build_financial_profile(())
    peer_comparisons: tuple[IPOPeerComparison, ...] = ()
    market_environment: HistoricalMarketData | None = None
    valuation = None
    scenarios = None
    premium = None
    subscription = None
    synthesis = None
    ipo_synthesis: IPOCrossSourceSynthesis | None = None
    assessment: IPOAssessment | None = None
    report_pdf: bytes | None = None

    def run_stage(
        name: IPOStageName,
        action: Callable[[], object],
        *,
        enabled: bool = True,
        input_available: bool = True,
        missing_message: str = "Required inputs are unavailable.",
    ):
        if not enabled:
            stages[name] = _skip(name, "Stage disabled by workflow configuration.")
            return None
        if not input_available:
            stages[name] = _unavailable(name, missing_message)
            return None
        stage_start = datetime.now(timezone.utc)
        clock = time.perf_counter()
        try:
            value = action()
        except Exception as exc:
            ended = datetime.now(timezone.utc)
            stages[name] = IPOStageResult(
                name=name,
                status="failed",
                started_at=stage_start,
                ended_at=ended,
                duration_seconds=time.perf_counter() - clock,
                input_available=True,
                output_available=False,
                errors=(
                    IPOStageError(
                        code="stage_failure",
                        message=_safe_exception(exc),
                        exception_type=type(exc).__name__,
                    ),
                ),
            )
            return None
        ended = datetime.now(timezone.utc)
        warnings = tuple(getattr(value, "warnings", ()) or ())
        if getattr(value, "status", None) in {"failed", "unavailable"}:
            status: IPOStageStatus = (
                "failed" if getattr(value, "status") == "failed" else "unavailable"
            )
        elif warnings:
            status = "completed_with_warnings"
        else:
            status = "completed"
        stages[name] = IPOStageResult(
            name=name,
            status=status,
            started_at=stage_start,
            ended_at=ended,
            duration_seconds=time.perf_counter() - clock,
            input_available=True,
            output_available=value is not None,
            warnings=warnings,
        )
        return value

    def discover() -> tuple[IPOProviderResult, ...]:
        from ipo.models import IPODiscoveryQuery

        query = IPODiscoveryQuery(
            statuses=workflow_input.statuses,
            boards=workflow_input.boards,
            exchanges=workflow_input.exchanges,
            start_date=workflow_input.ipo_start_date,
            end_date=workflow_input.ipo_end_date,
            company_query=workflow_input.company_name,
        )
        results: list[IPOProviderResult] = []
        for provider in runtime.discovery_providers:
            try:
                results.append(provider.discover(query))
            except Exception as exc:
                results.append(
                    IPOProviderResult(
                        provider=getattr(provider, "provider_name", "unknown"),
                        status="failed",
                        error=f"Provider failed ({type(exc).__name__}).",
                    )
                )
        return tuple(results)

    discovery_value = run_stage(
        "discovery",
        discover,
        enabled=workflow_input.config.run_discovery,
    )
    if discovery_value is not None:
        discovered = discovery_value
        if issue is None:
            all_issues = combine_discovery_results(discovered)
            issue = _select_discovered_issue(
                all_issues,
                workflow_input.issue_id,
                workflow_input.company_name,
            )
            if issue is None and all_issues:
                stages["discovery"] = replace(
                    stages["discovery"],
                    status="completed_with_warnings",
                    warnings=stages["discovery"].warnings
                    + ("Multiple or no issue matches; select one or enter it manually.",),
                )
            elif issue is None and not all_issues:
                results_failed = any(item.status == "failed" for item in discovered)
                result_unavailable = any(
                    item.status == "unavailable" for item in discovered
                )
                stage_status: IPOStageStatus = (
                    "failed" if results_failed else
                    "unavailable" if result_unavailable else
                    "completed_with_warnings"
                )
                provider_messages = tuple(
                    warning
                    for item in discovered
                    for warning in item.warnings
                ) + tuple(item.error for item in discovered if item.error)
                stages["discovery"] = replace(
                    stages["discovery"],
                    status=stage_status,
                    output_available=False,
                    warnings=tuple(
                        dict.fromkeys(
                            stages["discovery"].warnings
                            + provider_messages
                            + ("No discoverable IPO records are currently available.",)
                        )
                    ),
                )
        if discovered and issue is not None:
            provider_warnings = tuple(
                warning
                for item in discovered
                for warning in item.warnings
            ) + tuple(item.error for item in discovered if item.error)
            unavailable = all(item.status == "unavailable" for item in discovered)
            partial = any(item.status in {"failed", "partial"} for item in discovered)
            if unavailable or partial or provider_warnings:
                stages["discovery"] = replace(
                    stages["discovery"],
                    status=(
                        "unavailable"
                        if unavailable
                        else "completed_with_warnings"
                    ),
                    output_available=any(item.issues for item in discovered),
                    warnings=tuple(dict.fromkeys(provider_warnings)),
                )
    elif issue is not None:
        stages["discovery"] = _completed_manual("discovery")
    elif not workflow_input.config.run_discovery:
        stages["discovery"] = _skip(
            "discovery",
            "Discovery disabled; a manual IPO issue may still be analyzed.",
        )

    if issue is not None:
        metadata_warnings = validate_issue_metadata(issue)
        stages["metadata_validation"] = IPOStageResult(
            name="metadata_validation",
            status="completed_with_warnings" if metadata_warnings else "completed",
            input_available=True,
            output_available=True,
            warnings=metadata_warnings,
        )
    else:
        stages["metadata_validation"] = _unavailable(
            "metadata_validation",
            "No issue was selected; enter issue metadata or import an official snapshot.",
        )

    def ingest_all() -> tuple[list[IngestedDocument], list[IPODocument], list[str]]:
        imported: list[IngestedDocument] = []
        records: list[IPODocument] = []
        warnings_found: list[str] = []
        seen: list[IngestedDocument] = []
        for path in workflow_input.document_paths:
            try:
                document = runtime.ingest(path)
            except Exception as exc:
                warnings_found.append(
                    f"{path.name}: document ingestion failed ({type(exc).__name__})."
                )
                continue
            if any(are_documents_duplicates(document, previous) for previous in seen):
                warnings_found.append(
                    f"Duplicate document content skipped: {document.original_filename}."
                )
                continue
            seen.append(document)
            imported.append(document)
            document_type = _document_type(path, workflow_input)
            records.append(
                IPODocument(
                    document_id=document.document_id,
                    filename=document.original_filename,
                    document_type=document_type,
                    source_reference=_source_reference_for_document(
                        document, issue, document_type
                    ),
                    reporting_period=document.reporting_period,
                    validation_status=(
                        "verified"
                        if document.status == "success"
                        else "partially_verified"
                        if document.status == "partial"
                        else "unverified"
                    ),
                )
            )
            warnings_found.extend(document.warnings)
            warnings_found.extend(document.errors)
        return imported, records, warnings_found

    ingestion_result = run_stage(
        "document_ingestion",
        ingest_all,
        enabled=workflow_input.config.analyze_documents,
        input_available=bool(workflow_input.document_paths),
        missing_message="No DRHP, RHP, prospectus or supporting document was supplied.",
    )
    if ingestion_result is not None:
        documents, document_records, ingestion_warnings = ingestion_result
        if ingestion_warnings:
            stages["document_ingestion"] = replace(
                stages["document_ingestion"],
                status="completed_with_warnings",
                warnings=tuple(ingestion_warnings),
                output_available=bool(documents),
            )

    def extract_all() -> tuple[list[FinancialExtractionResult], list[str]]:
        found: list[FinancialExtractionResult] = []
        warnings_found: list[str] = []
        for document in documents:
            try:
                found.append(runtime.extract_financial(document))
            except Exception as exc:
                warnings_found.append(
                    f"{document.original_filename}: extraction failed ({type(exc).__name__})."
                )
        return found, warnings_found

    extraction_result = run_stage(
        "financial_extraction",
        extract_all,
        enabled=workflow_input.config.analyze_financials,
        input_available=(
            bool(documents) and workflow_input.config.local_llm_enabled
        ),
        missing_message=(
            "Ingested disclosure documents or the local Ollama model are unavailable."
            if workflow_input.config.local_llm_enabled
            else "Financial extraction requires the enabled local Ollama model."
        ),
    )
    if extraction_result is not None:
        extractions, errors = extraction_result
        if errors:
            stages["financial_extraction"] = replace(
                stages["financial_extraction"],
                status="completed_with_warnings",
                warnings=tuple(errors),
                output_available=bool(extractions),
            )

    def normalize_all() -> tuple[list[FinancialNormalizationResult], list[str]]:
        found: list[FinancialNormalizationResult] = []
        warnings_found: list[str] = []
        for extraction in extractions:
            try:
                found.append(runtime.normalize_financial(extraction))
            except Exception as exc:
                warnings_found.append(
                    f"Financial normalization failed ({type(exc).__name__})."
                )
        return found, warnings_found

    normalization_result = run_stage(
        "financial_normalization",
        normalize_all,
        enabled=workflow_input.config.analyze_financials,
        input_available=bool(extractions),
        missing_message="No financial extraction output is available.",
    )
    if normalization_result is not None:
        normalizations, errors = normalization_result
        if errors:
            stages["financial_normalization"] = replace(
                stages["financial_normalization"],
                status="completed_with_warnings",
                warnings=tuple(errors),
                output_available=bool(normalizations),
            )
        profile = build_financial_profile(normalizations)
        # This stage reports profile conflicts and normalization gaps.
        if profile.warnings:
            stages["financial_normalization"] = replace(
                stages["financial_normalization"],
                status="completed_with_warnings",
                warnings=tuple(
                    dict.fromkeys(
                        stages["financial_normalization"].warnings
                        + profile.warnings
                    )
                ),
            )

    def calculate_all() -> tuple[list[FinancialAnalysisResult], list[str]]:
        found: list[FinancialAnalysisResult] = []
        warnings_found: list[str] = []
        for normalization in normalizations:
            try:
                found.append(runtime.calculate_financial(normalization))
            except Exception as exc:
                warnings_found.append(
                    f"Financial calculation failed ({type(exc).__name__})."
                )
        return found, warnings_found

    calculation_result = run_stage(
        "financial_analysis",
        calculate_all,
        enabled=workflow_input.config.analyze_financials,
        input_available=bool(normalizations),
        missing_message="No normalized financial observations are available.",
    )
    if calculation_result is not None:
        calculations, errors = calculation_result
        if errors:
            stages["financial_analysis"] = replace(
                stages["financial_analysis"],
                status="completed_with_warnings",
                warnings=tuple(errors),
                output_available=bool(calculations),
            )

    def qualitative_all() -> tuple[list[QualitativeAnalysisResult], list[str]]:
        found: list[QualitativeAnalysisResult] = []
        warnings_found: list[str] = []
        extraction_by_id = {
            document.document_id: extraction
            for document, extraction in zip(documents, extractions)
        }
        for document in documents:
            try:
                found.append(
                    runtime.analyze_qualitative(
                        document,
                        financial_observations=extraction_by_id.get(
                            document.document_id,
                            (),
                        ),
                    )
                )
            except Exception as exc:
                warnings_found.append(
                    f"{document.original_filename}: qualitative analysis failed "
                    f"({type(exc).__name__})."
                )
        return found, warnings_found

    qualitative_result = run_stage(
        "qualitative_analysis",
        qualitative_all,
        enabled=workflow_input.config.analyze_qualitative,
        input_available=(
            bool(documents) and workflow_input.config.local_llm_enabled
        ),
        missing_message=(
            "No ingested disclosure document or enabled local Ollama model is available."
            if workflow_input.config.local_llm_enabled
            else "Qualitative analysis requires the enabled local Ollama model."
        ),
    )
    if qualitative_result is not None:
        qualitative, errors = qualitative_result
        if errors:
            stages["qualitative_analysis"] = replace(
                stages["qualitative_analysis"],
                status="completed_with_warnings",
                warnings=tuple(errors),
                output_available=bool(qualitative),
            )

    peer_result = run_stage(
        "peer_analysis",
        lambda: compare_peers(issue, workflow_input.selected_peers),
        enabled=workflow_input.config.analyze_peers,
        input_available=issue is not None,
        missing_message="IPO issue context is unavailable.",
    )
    if peer_result is not None:
        peer_comparisons = peer_result
        if not peer_comparisons:
            stages["peer_analysis"] = replace(
                stages["peer_analysis"],
                status="unavailable",
                output_available=False,
                warnings=("No peer companies were supplied.",),
            )

    def retrieve_market_environment() -> HistoricalMarketData:
        if (
            workflow_input.market_start_date is None
            or workflow_input.market_end_date is None
        ):
            raise ValueError("Market date range is required when the stage is enabled.")
        provider = runtime.market_provider_factory()
        return provider.fetch_daily_history(
            get_indian_benchmark("NIFTY 50"),
            workflow_input.market_start_date,
            workflow_input.market_end_date,
        )

    market_result = run_stage(
        "market_environment",
        retrieve_market_environment,
        enabled=workflow_input.config.analyze_market_environment,
        input_available=(
            workflow_input.market_start_date is not None
            and workflow_input.market_end_date is not None
        ),
        missing_message="Market environment date range was not supplied.",
    )
    if market_result is not None:
        market_environment = market_result

    valuation_result = run_stage(
        "valuation",
        lambda: value_issue(
            issue,
            profile,
            peer_comparisons,
            workflow_input.config.valuation,
        ),
        enabled=True,
        input_available=issue is not None,
        missing_message="Issue metadata is not available.",
    )
    if valuation_result is not None:
        valuation = valuation_result
        if valuation.warnings:
            stages["valuation"] = replace(
                stages["valuation"],
                status="completed_with_warnings",
                warnings=valuation.warnings,
                output_available=bool(
                    any(method.scenario_fair_values_per_share for method in valuation.methods)
                ),
            )

    scenario_result = run_stage(
        "scenarios",
        lambda: generate_scenarios(
            valuation,
            configured_risks=tuple(
                item.description
                for analysis in qualitative
                for item in analysis.observations
                if item.category == "risks"
                and item.validation_status == "verified"
            ),
        ),
        input_available=valuation is not None,
        missing_message="No valuation results are available.",
    )
    if scenario_result is not None:
        scenarios = scenario_result
        if scenarios.warnings:
            stages["scenarios"] = replace(
                stages["scenarios"],
                status="completed_with_warnings",
                warnings=scenarios.warnings,
                output_available=any(
                    item.fair_value_per_share is not None
                    for item in scenarios.scenarios
                ),
            )

    eip_result = run_stage(
        "eip",
        lambda: calculate_eip(issue, scenarios),
        input_available=issue is not None and scenarios is not None,
        missing_message="Issue prices and valuation scenarios are required for EIP.",
    )
    if eip_result is not None:
        premium = eip_result
        if premium.warnings:
            stages["eip"] = replace(
                stages["eip"],
                status="completed_with_warnings",
                warnings=premium.warnings,
                output_available=bool(premium.estimates),
            )

    provider_subscription_results: list[IPOSubscriptionProviderResult] = []
    if issue is not None and workflow_input.config.analyze_subscription:
        for provider in runtime.subscription_providers:
            try:
                provider_subscription_results.append(provider.fetch(issue))
            except Exception as exc:
                provider_subscription_results.append(
                    IPOSubscriptionProviderResult(
                        provider=getattr(provider, "provider_name", "unknown"),
                        status="failed",
                        error=f"Provider failed ({type(exc).__name__}).",
                    )
                )
    subscription_result = run_stage(
        "subscription",
        lambda: summarize_subscriptions(
            workflow_input.subscription_observations,
            provider_subscription_results,
        ),
        enabled=workflow_input.config.analyze_subscription,
        input_available=issue is not None,
        missing_message="IPO issue context is unavailable.",
    )
    if subscription_result is not None:
        subscription = subscription_result
        failed_subscription = [
            item.error
            for item in provider_subscription_results
            if item.error
        ]
        warnings = list(subscription.warnings)
        warnings.extend(item for item in failed_subscription if item)
        if not subscription.observations:
            warnings.append(
                "Official subscription data unavailable; enter a timestamped sourced snapshot."
            )
        stages["subscription"] = replace(
            stages["subscription"],
            status=(
                "completed_with_warnings"
                if warnings
                else "completed"
            ),
            warnings=tuple(dict.fromkeys(warnings)),
            output_available=bool(subscription.observations),
        )

    def run_cross_source_synthesis() -> tuple[
        SynthesisResult | None,
        IPOCrossSourceSynthesis,
    ]:
        existing_synthesis = None
        if issue is not None and workflow_input.config.run_synthesis:
            company = SynthesisCompany(
                name=issue.company.name,
                identifier=issue.company.identifier,
                ticker=None,
                aliases=issue.company.aliases,
                industry=issue.company.industry,
                country="India",
                market=issue.exchange,
            )
            source = SynthesisInput(
                company=company,
                analysis_date=workflow_input.analysis_date,
                financial_extractions=tuple(extractions),
                financial_normalizations=tuple(normalizations),
                financial_analyses=tuple(calculations),
                qualitative_analyses=tuple(qualitative),
                warnings=tuple(profile.warnings),
            )
            existing_synthesis = runtime.synthesize(
                source,
                workflow_input.config.local_llm_enabled,
            )
        ipo_summary = synthesize_ipo_evidence(
            issue,
            profile,
            qualitative,
            peer_comparisons,
            scenarios,
            premium,
            subscription,
            market_environment,
            existing_synthesis,
        )
        return existing_synthesis, ipo_summary

    synthesis_result = run_stage(
        "cross_source_synthesis",
        run_cross_source_synthesis,
        enabled=True,
        input_available=(
            issue is not None
            or bool(profile.observations)
            or bool(qualitative)
            or bool(peer_comparisons)
        ),
        missing_message="No IPO source data are available for synthesis.",
    )
    if synthesis_result is not None:
        synthesis, ipo_synthesis = synthesis_result
        synthesis_warnings = (
            synthesis.errors + synthesis.warnings if synthesis is not None else ()
        )
        if (
            synthesis_warnings
            or ipo_synthesis.unresolved_conflicts
            or ipo_synthesis.uncovered_topics
        ):
            stages["cross_source_synthesis"] = replace(
                stages["cross_source_synthesis"],
                status="completed_with_warnings",
                warnings=tuple(
                    dict.fromkeys(
                        synthesis_warnings
                        + ipo_synthesis.unresolved_conflicts
                        + tuple(
                            f"Unavailable synthesis topic: {topic}."
                            for topic in ipo_synthesis.uncovered_topics
                        )
                    )
                ),
            )

    assessment_result = run_stage(
        "assessment",
        lambda: assess_ipo(
            issue,
            profile,
            qualitative,
            peer_comparisons,
            scenarios,
            premium,
            subscription,
            synthesis,
            market_environment,
        ),
        enabled=workflow_input.config.run_assessment,
    )
    if assessment_result is not None:
        assessment = assessment_result

    evidence = _build_evidence_references(
        issue,
        document_records,
        profile,
        qualitative,
        peer_comparisons,
        subscription,
        market_environment,
        synthesis,
    )
    ended_at = datetime.now(timezone.utc)
    all_warnings = tuple(
        dict.fromkeys(
            warning
            for stage in stages.values()
            for warning in stage.warnings
        )
    )
    result = IPOWorkflowResult(
        run_id=str(uuid4()),
        started_at=started_at,
        ended_at=ended_at,
        status=_workflow_status(stages, issue),
        issue=issue,
        discovery=discovered,
        documents=tuple(document_records),
        financial_extractions=tuple(extractions),
        financial_normalizations=tuple(normalizations),
        financial_analyses=tuple(calculations),
        financial_profile=profile,
        qualitative_analyses=tuple(qualitative),
        peers=peer_comparisons,
        market_environment=market_environment,
        valuation=valuation,
        scenarios=scenarios,
        premium=premium,
        subscription=subscription,
        synthesis=synthesis,
        ipo_synthesis=ipo_synthesis,
        assessment=assessment,
        source_references=synthesis.source_references if synthesis else (),
        ipo_evidence_references=evidence,
        stages=tuple(stages.get(name, _skip(name, "Stage was not run.")) for name in _STAGE_ORDER),
        warnings=all_warnings,
    )

    report_started = datetime.now(timezone.utc)
    report_clock = time.perf_counter()
    if workflow_input.config.generate_report:
        try:
            from ipo.reporting import generate_ipo_pdf

            report_pdf = generate_ipo_pdf(result)
            stages["report_generation"] = IPOStageResult(
                name="report_generation",
                status="completed",
                started_at=report_started,
                ended_at=datetime.now(timezone.utc),
                duration_seconds=time.perf_counter() - report_clock,
                input_available=True,
                output_available=True,
            )
        except Exception as exc:
            stages["report_generation"] = IPOStageResult(
                name="report_generation",
                status="failed",
                started_at=report_started,
                ended_at=datetime.now(timezone.utc),
                duration_seconds=time.perf_counter() - report_clock,
                input_available=True,
                output_available=False,
                errors=(
                    IPOStageError(
                        code="report_generation_failure",
                        message=_safe_exception(exc),
                        exception_type=type(exc).__name__,
                    ),
                ),
            )
    else:
        stages["report_generation"] = _skip(
            "report_generation",
            "PDF report generation was not requested.",
        )
    result_stages = tuple(stages.get(name, _skip(name, "Stage was not run.")) for name in _STAGE_ORDER)
    report_warnings = tuple(
        warning
        for stage in result_stages
        for warning in stage.warnings
    )
    return replace(
        result,
        ended_at=datetime.now(timezone.utc),
        status=_workflow_status(stages, issue),
        stages=result_stages,
        warnings=tuple(dict.fromkeys(report_warnings)),
        report_pdf=report_pdf,
    )


def _select_discovered_issue(
    issues: Sequence[IPOIssue],
    issue_id: str | None,
    company_name: str | None,
) -> IPOIssue | None:
    if issue_id:
        matches = [item for item in issues if item.ipo_id.casefold() == issue_id.casefold()]
    elif company_name:
        matches = [
            item for item in issues
            if item.company.name.casefold() == company_name.casefold()
        ]
    else:
        matches = list(issues) if len(issues) == 1 else []
    return matches[0] if len(matches) == 1 else None


def _document_type(path: Path, workflow_input: IPOWorkflowInput):
    configured = workflow_input.document_metadata.get(
        str(path),
        workflow_input.document_metadata.get(path.name),
    )
    if configured:
        return configured
    name = path.name.casefold()
    if "drhp" in name:
        return "drhp"
    if "rhp" in name:
        return "rhp"
    if "prospectus" in name:
        return "prospectus"
    return "supporting"


def _source_reference_for_document(
    document: IngestedDocument,
    issue: IPOIssue | None,
    document_type: str,
) -> str:
    return "|".join(
        item
        for item in (
            issue.ipo_id if issue else None,
            document_type,
            document.document_id,
        )
        if item
    )


def _build_evidence_references(
    issue: IPOIssue | None,
    documents: Sequence[IPODocument],
    profile,
    qualitative: Sequence[QualitativeAnalysisResult],
    peers: Sequence[IPOPeerComparison],
    subscription,
    market_environment: HistoricalMarketData | None,
    synthesis: SynthesisResult | None,
) -> tuple[IPOEvidenceReference, ...]:
    references: list[IPOEvidenceReference] = []
    if issue is not None:
        for provenance in issue.provenance:
            references.append(
                IPOEvidenceReference(
                    reference_id=f"issue:{issue.ipo_id}:{provenance.provider}",
                    source_kind="ipo_issue_metadata",
                    title=f"{issue.company.name} issue details",
                    evidence_text=(
                        f"IPO metadata supplied for {issue.company.name}; "
                        "individual unavailable fields remain unset."
                    ),
                    source_reference=provenance.source_reference or issue.ipo_id,
                    source_url=provenance.source_url,
                    retrieved_at=provenance.retrieved_at,
                    validation_status=issue.validation_status,
                )
            )
    for document in documents:
        references.append(
            IPOEvidenceReference(
                reference_id=f"document:{document.document_id}",
                source_kind=document.document_type,
                title=document.filename,
                evidence_text=f"Locally ingested {document.document_type} document.",
                source_reference=document.source_reference or document.document_id,
                source_url=document.source_url,
                source_document_id=document.document_id,
                source_document_name=document.filename,
                reporting_period=document.reporting_period,
                validation_status=document.validation_status,
            )
        )
    for observation in profile.observations:
        references.append(
            IPOEvidenceReference(
                reference_id=observation.observation_id,
                source_kind="financial_observation",
                title=observation.original_label,
                evidence_text=observation.evidence,
                source_reference=observation.observation_id,
                source_document_id=observation.source_document_id,
                source_document_name=observation.source_document_name,
                source_location=observation.source_location,
                reporting_period=observation.reporting_period,
                currency=observation.currency,
                unit=observation.reported_unit,
                validation_status=observation.validation_status,
            )
        )
    for analysis in qualitative:
        for observation in analysis.observations:
            references.append(
                IPOEvidenceReference(
                    reference_id=observation.source_id,
                    source_kind="qualitative_disclosure",
                    title=observation.category.replace("_", " ").title(),
                    evidence_text=observation.evidence_quote,
                    source_reference=observation.source_id,
                    source_document_id=observation.document_id,
                    source_location=observation.source_location,
                    reporting_period=observation.reporting_period,
                    validation_status=(
                        "verified"
                        if observation.validation_status == "verified"
                        else "partially_verified"
                        if observation.validation_status == "partially_verified"
                        else "unverified"
                    ),
                )
            )
    for comparison in peers:
        peer = comparison.peer
        for provenance in peer.provenance:
            references.append(
                IPOEvidenceReference(
                    reference_id=(
                        f"peer:{peer.ticker or peer.name}:{provenance.provider}"
                    ),
                    source_kind="listed_peer",
                    title=peer.name,
                    evidence_text=(
                        f"Peer data date: {peer.financials.as_of}; "
                        f"industry: {peer.industry or 'not supplied'}; "
                        f"currency: {peer.currency or 'not supplied'}."
                    ),
                    source_reference=provenance.source_reference or peer.name,
                    source_url=provenance.source_url,
                    retrieved_at=provenance.retrieved_at,
                    currency=peer.currency,
                    validation_status=peer.validation_status,
                )
            )
    if subscription is not None:
        for item in subscription.observations:
            references.append(
                IPOEvidenceReference(
                    reference_id=(
                        f"subscription:{item.exchange}:{item.category}:"
                        f"{item.observed_at.isoformat()}"
                    ),
                    source_kind="official_subscription",
                    title=f"{item.category.title()} subscription observation",
                    evidence_text=(
                        f"Subscription multiple: {item.subscription_multiple}; "
                        f"shares bid: {item.shares_bid}; shares offered: "
                        f"{item.shares_offered}; observed at "
                        f"{item.observed_at.isoformat()}."
                    ),
                    source_reference=(
                        item.provenance.source_reference
                        or item.provenance.source_url
                        or "manual source reference unavailable"
                    ),
                    source_url=item.provenance.source_url,
                    retrieved_at=item.provenance.retrieved_at,
                    validation_status=item.validation_status,
                )
            )
    if market_environment is not None:
        references.append(
            IPOEvidenceReference(
                reference_id="market-environment:nifty50",
                source_kind="market_environment",
                title="NIFTY 50 market environment",
                evidence_text=(
                    f"{len(market_environment.bars)} daily observations from "
                    f"{market_environment.provenance.actual_start_date} to "
                    f"{market_environment.provenance.actual_end_date}."
                ),
                source_reference=market_environment.provenance.ticker,
                source_url=None,
                retrieved_at=market_environment.provenance.retrieved_at,
                validation_status="partially_verified",
            )
        )
    for reference in synthesis.source_references if synthesis else ():
        references.append(
            IPOEvidenceReference(
                reference_id=reference.reference_id,
                source_kind=reference.source_kind,
                title=reference.title,
                evidence_text=reference.evidence_text,
                source_reference=reference.source_reference,
                source_url=reference.url,
                source_document_id=reference.source_document_id,
                source_document_name=reference.source_document_name,
                source_location=reference.source_location,
                reporting_period=reference.period,
                currency=reference.currency,
                unit=reference.unit,
                retrieved_at=reference.retrieved_at,
                validation_status=(
                    "verified" if reference.validation_status == "verified"
                    else "partially_verified"
                    if reference.validation_status == "partially_verified"
                    else "unverified"
                ),
            )
        )
    deduplicated: dict[str, IPOEvidenceReference] = {}
    for reference in references:
        deduplicated.setdefault(reference.reference_id, reference)
    return tuple(deduplicated.values())


def _skip(name: IPOStageName, message: str) -> IPOStageResult:
    return IPOStageResult(
        name=name,
        status="skipped",
        output_available=False,
        warnings=(message,),
    )


def _unavailable(name: IPOStageName, message: str) -> IPOStageResult:
    return IPOStageResult(
        name=name,
        status="unavailable",
        output_available=False,
        warnings=(message,),
    )


def _completed_manual(name: IPOStageName) -> IPOStageResult:
    return IPOStageResult(
        name=name,
        status="completed",
        input_available=True,
        output_available=True,
    )


def _safe_exception(exc: Exception) -> str:
    message = str(exc) or "No additional diagnostic."
    message = _SECRET_PATTERN.sub(r"\1=[REDACTED]", message)
    return f"{type(exc).__name__}: {message[:500]}"


def _workflow_status(
    stages: dict[IPOStageName, IPOStageResult],
    issue: IPOIssue | None,
):
    if issue is None and not any(
        stage.status in {"completed", "completed_with_warnings"}
        for name, stage in stages.items()
        if name == "discovery"
    ):
        return "failed"
    concerning = any(
        stage.status in {"completed_with_warnings", "failed", "unavailable"}
        for stage in stages.values()
        if stage.status != "skipped"
    )
    return "completed_with_warnings" if concerning else "completed"
