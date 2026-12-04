"""Typed models for evidence-grounded financial observations."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Literal

from ingestion.document import SourceLocation


ValueOrigin = Literal["reported", "calculated", "missing", "unverified"]
ValidationStatus = Literal[
    "verified",
    "missing",
    "unverified",
    "ambiguous",
    "conflict",
]
NormalizedStatus = Literal["valid", "warning", "invalid", "unresolved"]
DuplicateStatus = Literal[
    "unique",
    "exact_duplicate",
    "potential_duplicate",
    "conflict",
]
CalculationStatus = Literal["valid", "warning", "invalid", "unresolved"]
PeriodType = Literal[
    "quarterly",
    "half_year",
    "nine_month",
    "annual",
    "calendar_year",
    "monthly",
    "date_range",
    "unknown",
]
ScopeType = Literal[
    "standalone",
    "consolidated",
    "company_wide",
    "segment",
    "geographic",
    "subsidiary",
    "unknown",
]
UnitKind = Literal[
    "currency",
    "per_share",
    "percentage",
    "percentage_point",
    "ratio",
    "shares",
    "quantity",
    "unknown",
]


@dataclass(frozen=True)
class FinancialObservation:
    """One reported metric value tied to its source evidence."""

    metric_name: str
    original_label: str
    value: Decimal | None
    original_value: str | None
    unit: str | None
    currency: str | None
    reporting_period: str | None
    context: str | None
    statement_type: str | None
    segment: str | None
    ambiguity: str | None
    value_origin: ValueOrigin
    validation_status: ValidationStatus
    source_document_id: str
    source_document_name: str
    source_location: SourceLocation | None
    evidence: str


@dataclass
class FinancialExtractionResult:
    """All observations from one document, including validation warnings."""

    observations: list[FinancialObservation] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    model_name: str | None = None


@dataclass(frozen=True)
class NormalizedPeriod:
    """Conservative period interpretation; absent dates are never inferred."""

    original_text: str | None
    period_type: PeriodType
    basis: str | None = None
    year: int | None = None
    quarter: int | None = None
    half: int | None = None
    month: int | None = None
    period_start: date | None = None
    period_end: date | None = None
    cumulative: bool | None = None
    status: NormalizedStatus = "unresolved"
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class NormalizedObservation:
    """A normalized view that retains the immutable reported observation."""

    reference_id: str
    original: FinancialObservation
    normalized_value: Decimal | None
    normalized_unit: str | None
    unit_kind: UnitKind
    conversion_factor: Decimal
    currency: str | None
    period: NormalizedPeriod
    scope_type: ScopeType
    scope_label: str | None
    original_scope: str | None
    validation_status: NormalizedStatus
    duplicate_status: DuplicateStatus = "unique"
    issues: tuple[str, ...] = ()

    @property
    def is_calculation_eligible(self) -> bool:
        """Whether the observation has enough validated metadata for arithmetic."""
        has_period_identity = (
            self.period.year is not None
            or self.period.period_start is not None
            or self.period.period_end is not None
        )
        requires_currency = self.unit_kind in {"currency", "per_share"}
        return (
            self.validation_status in {"valid", "warning"}
            and self.duplicate_status == "unique"
            and self.original.validation_status == "verified"
            and self.normalized_value is not None
            and self.normalized_unit is not None
            and self.scope_type != "unknown"
            and self.period.period_type != "unknown"
            and self.period.status != "unresolved"
            and has_period_identity
            and (not requires_currency or self.currency is not None)
        )


@dataclass(frozen=True)
class NormalizationIssue:
    """A validation, normalization, duplicate, or conflict explanation."""

    reference_id: str
    status: NormalizedStatus
    message: str


@dataclass(frozen=True)
class FinancialNormalizationResult:
    """Normalized observations and explicit issues from one normalization run."""

    observations: tuple[NormalizedObservation, ...]
    issues: tuple[NormalizationIssue, ...] = ()


@dataclass(frozen=True)
class DerivedMetric:
    """A deterministic calculation with its source observations attached."""

    metric_name: str
    calculation_kind: str
    value: Decimal | None
    unit: str
    currency: str | None
    reporting_period: str | None
    reporting_scope: str
    formula: str
    input_observations: tuple[NormalizedObservation, ...]
    status: CalculationStatus
    explanation: str
    warnings: tuple[str, ...] = ()
    comparison_type: str | None = None


@dataclass(frozen=True)
class CalculationIssue:
    """An attempted calculation that could not be performed safely."""

    metric_name: str
    status: CalculationStatus
    reason: str
    input_observations: tuple[NormalizedObservation, ...] = ()


@dataclass(frozen=True)
class FinancialAnalysisResult:
    """Derived financial metrics and blocked-calculation explanations."""

    derived_metrics: tuple[DerivedMetric, ...]
    issues: tuple[CalculationIssue, ...] = ()
