"""Typed models for evidence-grounded qualitative observations."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

from ingestion.document import SourceLocation


DocumentType = Literal[
    "annual_report",
    "quarterly_report",
    "investor_presentation",
    "earnings_call_transcript",
    "unknown",
]
DocumentTypeSource = Literal["explicit", "document", "heuristic", "unknown"]
DocumentScope = Literal["standalone", "consolidated", "mixed", "unknown"]
QualitativeCategory = Literal[
    "business_overview",
    "performance_drivers",
    "management_commentary",
    "opportunities",
    "risks",
    "outlook_guidance",
    "competitive_position",
    "uncertainties_concerns",
]
ClaimType = Literal[
    "reported_fact",
    "management_statement",
    "analyst_question",
    "model_interpretation",
    "uncertain",
]
Sentiment = Literal["positive", "negative", "neutral", "mixed", "unclear"]
Materiality = Literal["high", "medium", "low", "unknown"]
QualitativeValidationStatus = Literal[
    "verified",
    "ambiguous",
    "unverified",
    "rejected",
]
ObservationDuplicateStatus = Literal[
    "unique",
    "exact_duplicate",
    "potential_duplicate",
]
ComparisonStatus = Literal[
    "repeated",
    "changed_commentary",
    "potential_contradiction",
    "unresolved",
]


@dataclass(frozen=True)
class QualitativeDocumentMetadata:
    """Caller-supplied document identity; unset fields may use document metadata."""

    company_name: str | None = None
    company_identifier: str | None = None
    ticker: str | None = None
    document_type: DocumentType | None = None
    reporting_period: str | None = None
    publication_date: date | None = None
    financial_year: str | None = None
    quarter: str | None = None
    scope: DocumentScope | None = None


@dataclass(frozen=True)
class ResolvedQualitativeMetadata:
    """Resolved metadata with its document-type classification provenance."""

    company_name: str | None
    company_identifier: str | None
    ticker: str | None
    document_type: DocumentType
    document_type_source: DocumentTypeSource
    reporting_period: str | None
    publication_date: date | None
    financial_year: str | None
    quarter: str | None
    scope: DocumentScope
    document_id: str
    original_filename: str


@dataclass(frozen=True)
class QualitativeObservation:
    """One qualitative claim linked to an exact source excerpt."""

    observation_id: str
    company_identifier: str | None
    document_id: str
    document_type: DocumentType
    reporting_period: str | None
    category: QualitativeCategory
    subcategory: str | None
    claim: str
    evidence_quote: str
    source_id: str
    source_location: SourceLocation | None
    speaker: str | None
    claim_type: ClaimType
    sentiment: Sentiment
    materiality: Materiality
    confidence: float | None
    validation_status: QualitativeValidationStatus
    warnings: tuple[str, ...] = ()
    related_financial_observation_ids: tuple[str, ...] = ()
    duplicate_status: ObservationDuplicateStatus = "unique"


@dataclass(frozen=True)
class QualitativeAnalysisResult:
    """All qualitative observations and validation messages for one document."""

    metadata: ResolvedQualitativeMetadata
    observations: tuple[QualitativeObservation, ...] = ()
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class QualitativeComparison:
    """A conservative comparison retaining both observations and references."""

    company_identifier: str
    category: QualitativeCategory
    subcategory: str
    status: ComparisonStatus
    observations: tuple[QualitativeObservation, ...]
    explanation: str


@dataclass(frozen=True)
class QualitativeComparisonIssue:
    """A document pair that could not be compared safely."""

    document_ids: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class QualitativeComparisonResult:
    """Deterministic cross-document comparisons and unresolved cases."""

    comparisons: tuple[QualitativeComparison, ...] = ()
    issues: tuple[QualitativeComparisonIssue, ...] = ()
