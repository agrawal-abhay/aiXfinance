"""Typed workflow inputs, per-run state, and serializable results."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, fields, is_dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Literal, Mapping

from config import WorkflowConfig
from ingestion.document import IngestedDocument
from models.financial import (
    FinancialAnalysisResult,
    FinancialExtractionResult,
    FinancialNormalizationResult,
)
from models.investment_outlook import InvestmentOutlookResult
from models.market import (
    EarningsEventAnalysis,
    HistoricalMarketData,
    MarketDataProvenance,
)
from models.news import NewsAnalysisResult, NewsSearchResult
from models.qualitative import QualitativeAnalysisResult, QualitativeComparisonResult
from models.synthesis import (
    MarketMetricInput,
    SynthesisCompany,
    SynthesisEvidenceReference,
    SynthesisResult,
)


WorkflowStageName = Literal[
    "document_ingestion",
    "financial_extraction",
    "financial_normalization",
    "financial_calculations",
    "qualitative_analysis",
    "market_intelligence",
    "news_collection",
    "news_analysis",
    "cross_source_synthesis",
    "investment_outlook",
]
WorkflowStageStatus = Literal[
    "pending",
    "running",
    "completed",
    "completed_with_warnings",
    "failed",
    "skipped",
]
WorkflowSkipReason = Literal[
    "disabled",
    "missing_inputs",
    "dependency_failed",
    "no_usable_data",
]
WorkflowStatus = Literal["completed", "completed_with_warnings", "failed"]

WORKFLOW_STAGES: tuple[WorkflowStageName, ...] = (
    "document_ingestion",
    "financial_extraction",
    "financial_normalization",
    "financial_calculations",
    "qualitative_analysis",
    "market_intelligence",
    "news_collection",
    "news_analysis",
    "cross_source_synthesis",
    "investment_outlook",
)


@dataclass(frozen=True)
class WorkflowInput:
    """Company context and optional local documents/market/news inputs."""

    company_name: str
    aliases: tuple[str, ...] = ()
    ticker: str | None = None
    exchange: str | None = None
    country: str | None = None
    country_code: str | None = None
    market: str | None = None
    industry: str | None = None
    company_identifier: str | None = None
    finnhub_symbol: str | None = None
    report_paths: tuple[Path, ...] = ()
    reporting_period: str | None = None
    analysis_date: date = field(default_factory=date.today)
    market_start_date: date | None = None
    market_end_date: date | None = None
    market_benchmark: str | None = None
    market_event_date: date | None = None
    market_event_type: str | None = None
    market_event_source: str | None = None
    market_event_source_reference: str | None = None
    news_published_from: datetime | None = None
    news_published_to: datetime | None = None
    competitors: tuple[str, ...] = ()
    config: WorkflowConfig = field(default_factory=WorkflowConfig)

    def __post_init__(self) -> None:
        if not isinstance(self.company_name, str) or not self.company_name.strip():
            raise ValueError("company_name must not be empty.")
        if isinstance(self.analysis_date, datetime) or not isinstance(
            self.analysis_date, date
        ):
            raise ValueError("analysis_date must be a date, not a datetime.")
        if self.country_code and (
            len(self.country_code) != 2 or not self.country_code.isalpha()
        ):
            raise ValueError("country_code must be a two-letter code.")
        if (self.market_start_date is None) != (self.market_end_date is None):
            raise ValueError("Both market_start_date and market_end_date are required together.")
        if (
            self.market_start_date is not None
            and self.market_end_date is not None
            and self.market_start_date >= self.market_end_date
        ):
            raise ValueError("market_start_date must precede market_end_date.")
        if self.market_event_date is not None and (
            not self.market_event_type or not self.market_event_source
        ):
            raise ValueError(
                "A market event date requires an event type and source."
            )
        for value in (self.news_published_from, self.news_published_to):
            if value is not None and (
                value.tzinfo is None or value.utcoffset() is None
            ):
                raise ValueError("News date filters must be timezone-aware.")
        if (
            self.news_published_from is not None
            and self.news_published_to is not None
            and self.news_published_from > self.news_published_to
        ):
            raise ValueError("news_published_from must not be after news_published_to.")

        paths = tuple(Path(path) for path in self.report_paths)
        if any(not str(path).strip() for path in paths):
            raise ValueError("report_paths must not contain empty paths.")
        object.__setattr__(self, "report_paths", paths)
        object.__setattr__(
            self,
            "aliases",
            tuple(value.strip() for value in self.aliases if value.strip()),
        )
        object.__setattr__(
            self,
            "competitors",
            tuple(value.strip() for value in self.competitors if value.strip()),
        )
        if not paths and not self.ticker and not (
            self.config.modules.news and self.config.news_providers
        ):
            raise ValueError(
                "Provide a report path, a market ticker, or an enabled news provider."
            )


@dataclass(frozen=True)
class WorkflowError:
    """Safe, structured stage error without a raw stack trace or credentials."""

    stage: WorkflowStageName
    code: str
    message: str
    exception_type: str | None = None


@dataclass(frozen=True)
class WorkflowStageResult:
    """Execution and output availability details for one workflow stage."""

    name: WorkflowStageName
    status: WorkflowStageStatus = "pending"
    skip_reason: WorkflowSkipReason | None = None
    skip_message: str | None = None
    started_at: datetime | None = None
    ended_at: datetime | None = None
    duration_seconds: float | None = None
    input_available: bool = False
    output_available: bool = False
    warnings: tuple[str, ...] = ()
    errors: tuple[WorkflowError, ...] = ()


@dataclass(frozen=True)
class WorkflowDocumentRecord:
    """Compact document status; report text remains local to the workflow state."""

    document_id: str | None
    original_filename: str
    file_type: str
    status: str
    extraction_method: str | None = None
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    document_type: str | None = None
    reporting_period: str | None = None
    financial_year: str | None = None
    description: str | None = None


@dataclass(frozen=True)
class WorkflowDataQuality:
    """Run-level view of missing inputs, failed stages, and partial evidence."""

    missing_inputs: tuple[str, ...] = ()
    failed_stages: tuple[WorkflowStageName, ...] = ()
    skipped_stages: tuple[WorkflowStageName, ...] = ()
    partial_stages: tuple[WorkflowStageName, ...] = ()
    evidence_coverage: float = 0.0
    limitations: tuple[str, ...] = ()


@dataclass
class WorkflowState:
    """Mutable state owned by exactly one call to ``run_workflow``."""

    inputs: WorkflowInput
    run_id: str
    company: SynthesisCompany
    started_at: datetime
    stages: dict[WorkflowStageName, WorkflowStageResult] = field(
        default_factory=lambda: {
            name: WorkflowStageResult(name=name) for name in WORKFLOW_STAGES
        }
    )
    documents: list[IngestedDocument] = field(default_factory=list)
    document_records: list[WorkflowDocumentRecord] = field(default_factory=list)
    financial_extractions: list[FinancialExtractionResult] = field(default_factory=list)
    financial_normalizations: list[FinancialNormalizationResult] = field(default_factory=list)
    financial_analyses: list[FinancialAnalysisResult] = field(default_factory=list)
    qualitative_analyses: list[QualitativeAnalysisResult] = field(default_factory=list)
    qualitative_comparisons: QualitativeComparisonResult | None = None
    market_data: list[HistoricalMarketData] = field(default_factory=list)
    benchmark_data: HistoricalMarketData | None = None
    market_metrics: list[MarketMetricInput] = field(default_factory=list)
    market_event_analyses: list[EarningsEventAnalysis] = field(default_factory=list)
    news_search_result: NewsSearchResult | None = None
    news_analysis_result: NewsAnalysisResult | None = None
    synthesis_result: SynthesisResult | None = None
    investment_outlook: InvestmentOutlookResult | None = None


@dataclass(frozen=True)
class WorkflowResult:
    """Complete, serializable output for one isolated workflow execution."""

    run_id: str
    company: SynthesisCompany
    analysis_date: date
    reporting_period: str | None
    started_at: datetime
    ended_at: datetime
    status: WorkflowStatus
    documents: tuple[WorkflowDocumentRecord, ...]
    stages: tuple[WorkflowStageResult, ...]
    data_quality: WorkflowDataQuality
    financial_extractions: tuple[FinancialExtractionResult, ...] = ()
    financial_normalizations: tuple[FinancialNormalizationResult, ...] = ()
    financial_analyses: tuple[FinancialAnalysisResult, ...] = ()
    qualitative_analyses: tuple[QualitativeAnalysisResult, ...] = ()
    qualitative_comparisons: QualitativeComparisonResult | None = None
    market_metrics: tuple[MarketMetricInput, ...] = ()
    market_data: tuple[HistoricalMarketData, ...] = ()
    benchmark_data: HistoricalMarketData | None = None
    market_event_analyses: tuple[EarningsEventAnalysis, ...] = ()
    market_provenance: tuple[MarketDataProvenance, ...] = ()
    news_search_result: NewsSearchResult | None = None
    news_analysis_result: NewsAnalysisResult | None = None
    synthesis_result: SynthesisResult | None = None
    investment_outlook: InvestmentOutlookResult | None = None
    source_references: tuple[SynthesisEvidenceReference, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Return JSON-compatible data with credential-like fields redacted."""
        return _serialize(self)

    def to_json(self, *, indent: int | None = None) -> str:
        """Serialize this result without including workflow/provider secrets."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


_SENSITIVE_FIELD = re.compile(
    r"(?:api[_-]?key|access[_-]?token|token|authorization|client[_-]?secret|password)",
    re.IGNORECASE,
)


def _serialize(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: _serialize(getattr(value, item.name))
            for item in fields(value)
            if not _SENSITIVE_FIELD.search(item.name)
        }
    if isinstance(value, Mapping):
        return {
            str(key): (
                "[REDACTED]"
                if _SENSITIVE_FIELD.search(str(key))
                else _serialize(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, (tuple, list, set)):
        return [_serialize(item) for item in value]
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return value.name
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)
