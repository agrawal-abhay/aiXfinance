"""Typed, evidence-referencing models for cross-source intelligence synthesis."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Literal, Mapping

from ingestion.document import SourceLocation
from models.financial import (
    FinancialAnalysisResult,
    FinancialExtractionResult,
    FinancialNormalizationResult,
)
from models.market import (
    EarningsEventAnalysis,
    MarketDataProvenance,
    MarketInstrument,
    MarketMetricResult,
)
from models.news import (
    NewsAnalysisResult,
    NewsEventAssociation,
    NewsProviderAttribution,
    NewsSearchResult,
)
from models.qualitative import (
    QualitativeAnalysisResult,
    QualitativeComparisonResult,
)


SynthesisEngine = Literal["financial", "qualitative", "market", "news"]
EngineCoverageStatus = Literal["available", "partial", "empty", "failed", "missing"]
SynthesisRelation = Literal[
    "observation",
    "agreement",
    "contradiction",
    "complementary",
    "unresolved",
]
SynthesisConfidence = Literal["high", "medium", "low", "unknown"]
SynthesisMateriality = Literal["high", "medium", "low", "unknown"]
SynthesisValidationStatus = Literal["verified", "partially_verified", "unverified"]
DataQualityLevel = Literal["strong", "moderate", "limited", "empty"]
CitationRole = Literal["supporting", "contradicting", "contextual"]


@dataclass(frozen=True)
class SynthesisCompany:
    """Company identity shared by otherwise independent engine outputs."""

    name: str
    identifier: str | None = None
    ticker: str | None = None
    aliases: tuple[str, ...] = ()
    industry: str | None = None
    country: str | None = None
    market: str | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Synthesis company name must not be empty.")


@dataclass(frozen=True)
class SynthesisEngineFailure:
    """An unavailable or failed source engine that should not block other inputs."""

    engine: SynthesisEngine
    message: str
    code: str | None = None


@dataclass(frozen=True)
class MarketMetricInput:
    """A standalone market metric paired with its existing instrument provenance."""

    metric: MarketMetricResult
    instrument: MarketInstrument
    provenance: MarketDataProvenance


@dataclass(frozen=True)
class SynthesisInput:
    """Optional outputs from all existing intelligence engines."""

    company: SynthesisCompany
    analysis_date: date
    reporting_period: str | None = None
    financial_extractions: tuple[FinancialExtractionResult, ...] = ()
    financial_normalizations: tuple[FinancialNormalizationResult, ...] = ()
    financial_analyses: tuple[FinancialAnalysisResult, ...] = ()
    qualitative_analyses: tuple[QualitativeAnalysisResult, ...] = ()
    qualitative_comparisons: tuple[QualitativeComparisonResult, ...] = ()
    market_metrics: tuple[MarketMetricInput, ...] = ()
    market_event_analyses: tuple[EarningsEventAnalysis, ...] = ()
    news_search_results: tuple[NewsSearchResult, ...] = ()
    news_analyses: tuple[NewsAnalysisResult, ...] = ()
    market_news_max_days: int = 5
    engine_failures: tuple[SynthesisEngineFailure, ...] = ()
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.analysis_date, datetime) or not isinstance(
            self.analysis_date, date
        ):
            raise ValueError("analysis_date must be a date, not a datetime.")
        if self.market_news_max_days < 0:
            raise ValueError("market_news_max_days must not be negative.")


@dataclass(frozen=True)
class SynthesisEvidenceReference:
    """Stable pointer and traceable evidence excerpt for one original source item."""

    reference_id: str
    engine: SynthesisEngine
    source_kind: str
    source_reference: str
    title: str
    description: str
    evidence_text: str
    source_document_id: str | None = None
    source_document_name: str | None = None
    source_location: SourceLocation | None = None
    url: str | None = None
    publisher: str | None = None
    provider: str | None = None
    period: str | None = None
    period_identity: str | None = None
    scope: str | None = None
    scope_identity: str | None = None
    metric_key: str | None = None
    value: Decimal | float | int | None = None
    normalized_value: Decimal | None = None
    value_text: str | None = None
    unit: str | None = None
    original_unit: str | None = None
    currency: str | None = None
    observation_date: date | None = None
    validation_status: str = "verified"
    confidence: float | None = None
    materiality: str | None = None
    independence_key: str | None = None
    aliases: tuple[str, ...] = ()
    related_reference_ids: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    value_origin: str | None = None
    market_provenance: MarketDataProvenance | None = None
    news_category: str | None = None
    published_at: datetime | None = None
    retrieved_at: datetime | None = None
    company_identifier: str | None = None
    related_entities: tuple[str, ...] = ()
    related_ticker: str | None = None
    country_or_market: str | None = None
    language: str | None = None
    topic_tags: tuple[str, ...] = ()
    association_reason: str | None = None
    provider_attributions: tuple[NewsProviderAttribution, ...] = ()
    raw_metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class SynthesisCitation:
    """Verbatim source excerpt tied to a stable synthesis evidence reference."""

    reference_id: str
    quote: str


@dataclass(frozen=True)
class SynthesisFinding:
    """A synthesis conclusion with explicit evidence on each side."""

    finding_id: str
    title: str
    description: str
    category: str
    relationship: SynthesisRelation
    related_entity: str | None
    reporting_period: str | None
    observation_date: date | None
    supporting_evidence: tuple[SynthesisCitation, ...]
    contradicting_evidence: tuple[SynthesisCitation, ...]
    contextual_evidence: tuple[SynthesisCitation, ...]
    confidence: SynthesisConfidence
    confidence_reason: str
    materiality: SynthesisMateriality
    materiality_reason: str
    uncertainty: str | None
    why_it_matters: str
    validation_status: SynthesisValidationStatus
    warnings: tuple[str, ...] = ()

    @property
    def source_references(self) -> tuple[str, ...]:
        """Return each cited evidence ID once, in displayed order."""
        return tuple(
            dict.fromkeys(
                citation.reference_id
                for citation in (
                    *self.supporting_evidence,
                    *self.contradicting_evidence,
                    *self.contextual_evidence,
                )
            )
        )


@dataclass(frozen=True)
class MissingInformation:
    """A material data gap or unresolved source-quality limitation."""

    gap_id: str
    title: str
    description: str
    category: str
    importance: SynthesisMateriality
    source_references: tuple[str, ...] = ()
    related_entity: str | None = None
    reporting_period: str | None = None


@dataclass(frozen=True)
class EngineCoverage:
    """Observed availability and errors for one intelligence engine."""

    engine: SynthesisEngine
    status: EngineCoverageStatus
    evidence_count: int
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class SynthesisDataQuality:
    """Explainable overall data coverage and evidence validation summary."""

    level: DataQualityLevel
    explanation: str
    verified_references: int
    unverified_references: int
    available_engines: tuple[SynthesisEngine, ...]
    missing_engines: tuple[SynthesisEngine, ...]


@dataclass(frozen=True)
class SynthesisResult:
    """Structured synthesis ready for later report or UI integration."""

    company: SynthesisCompany
    analysis_date: date
    reporting_period: str | None
    engine_coverage: tuple[EngineCoverage, ...]
    data_quality: SynthesisDataQuality
    source_references: tuple[SynthesisEvidenceReference, ...]
    findings: tuple[SynthesisFinding, ...]
    missing_information: tuple[MissingInformation, ...]
    open_questions: tuple[str, ...] = ()
    market_news_associations: tuple[NewsEventAssociation, ...] = ()
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    @property
    def agreements(self) -> tuple[SynthesisFinding, ...]:
        return tuple(
            item for item in self.findings if item.relationship == "agreement"
        )

    @property
    def contradictions(self) -> tuple[SynthesisFinding, ...]:
        return tuple(
            item for item in self.findings if item.relationship == "contradiction"
        )

    @property
    def complementary_observations(self) -> tuple[SynthesisFinding, ...]:
        return tuple(
            item for item in self.findings if item.relationship == "complementary"
        )

    @property
    def risks_and_opportunities(self) -> tuple[SynthesisFinding, ...]:
        return tuple(
            item
            for item in self.findings
            if item.category.casefold()
            in {"risk", "risks", "opportunity", "opportunities"}
        )
