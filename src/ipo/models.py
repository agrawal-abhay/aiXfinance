"""Typed, provenance-preserving Indian IPO research models."""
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

from ingestion.document import SourceLocation
from models.financial import (
    FinancialAnalysisResult,
    FinancialExtractionResult,
    FinancialNormalizationResult,
)
from models.investment_outlook import OutlookScoringConfig
from models.market import HistoricalMarketData
from models.qualitative import QualitativeAnalysisResult
from models.synthesis import SynthesisEvidenceReference, SynthesisResult


IPOExchange = Literal["NSE", "BSE"]
IPOBoard = Literal["mainboard", "sme"]
IPOStatus = Literal[
    "upcoming",
    "open",
    "closed",
    "allotment_pending",
    "listed",
    "withdrawn",
    "cancelled",
    "unknown",
]
IPOIssueType = Literal["fresh_issue", "ofs", "combined", "unknown"]
IPODocumentType = Literal["drhp", "rhp", "prospectus", "supporting"]
IPOValidationStatus = Literal[
    "verified",
    "partially_verified",
    "unverified",
    "conflict",
    "missing",
]
IPOStageName = Literal[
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
]
IPOStageStatus = Literal[
    "pending",
    "running",
    "completed",
    "completed_with_warnings",
    "failed",
    "skipped",
    "unavailable",
]
IPOWorkflowStatus = Literal["completed", "completed_with_warnings", "failed"]
ValuationMethod = Literal["PE", "PB", "EV_EBITDA", "EV_SALES", "DCF"]
ScenarioName = Literal["conservative", "base", "optimistic"]
IPOVerdict = Literal[
    "attractive", "mixed", "unattractive", "insufficient_evidence"
]
IPORating = Literal[
    "favorable", "unfavorable", "mixed", "neutral", "unavailable"
]
SubscriptionCategory = Literal[
    "retail", "nii", "qib", "employee", "shareholder", "total", "other"
]


@dataclass(frozen=True)
class IPODataProvenance:
    """Source identity and retrieval details for external or manual observations."""

    provider: str
    retrieved_at: datetime
    source_url: str | None = None
    source_reference: str | None = None
    notes: str | None = None

    def __post_init__(self) -> None:
        if not self.provider.strip():
            raise ValueError("Provenance provider must not be empty.")
        if self.retrieved_at.tzinfo is None or self.retrieved_at.utcoffset() is None:
            raise ValueError("Provenance retrieval time must be timezone-aware.")


@dataclass(frozen=True)
class IPOCompany:
    """Company identity for an IPO; no industry-specific fields are required."""

    name: str
    identifier: str | None = None
    industry: str | None = None
    business_model: str | None = None
    aliases: tuple[str, ...] = ()
    website: str | None = None
    provenance: tuple[IPODataProvenance, ...] = ()

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("IPO company name must not be empty.")
        object.__setattr__(
            self, "aliases", tuple(item.strip() for item in self.aliases if item.strip())
        )


@dataclass(frozen=True)
class IPOAmount:
    """Money in an explicitly named currency and unit; conversion is scale-only."""

    amount: Decimal | None
    currency: str | None
    unit: str | None

    def __post_init__(self) -> None:
        if self.amount is not None and not self.amount.is_finite():
            raise ValueError("Money amount must be finite.")
        if self.amount is not None and self.amount < 0:
            raise ValueError("Money amount must not be negative.")
        if self.currency:
            object.__setattr__(self, "currency", self.currency.upper().strip())
        if self.unit:
            object.__setattr__(self, "unit", self.unit.strip())

    def base_units(self) -> Decimal | None:
        """Return amount in the currency's base unit, never changing currency."""
        if self.amount is None:
            return None
        scale = _UNIT_SCALES.get((self.unit or "").casefold())
        return self.amount * scale if scale is not None else None


_UNIT_SCALES: dict[str, Decimal] = {
    "rupee": Decimal("1"),
    "rupees": Decimal("1"),
    "inr": Decimal("1"),
    "₹": Decimal("1"),
    "thousand": Decimal("1000"),
    "thousands": Decimal("1000"),
    "lakh": Decimal("100000"),
    "lakhs": Decimal("100000"),
    "lac": Decimal("100000"),
    "million": Decimal("1000000"),
    "mn": Decimal("1000000"),
    "crore": Decimal("10000000"),
    "crores": Decimal("10000000"),
    "cr": Decimal("10000000"),
    "billion": Decimal("1000000000"),
    "bn": Decimal("1000000000"),
}


@dataclass(frozen=True)
class IPOIssue:
    """Issue facts with missing values left as None."""

    ipo_id: str
    company: IPOCompany
    exchange: IPOExchange | None = None
    board: IPOBoard | None = None
    status: IPOStatus = "unknown"
    issue_type: IPOIssueType = "unknown"
    open_date: date | None = None
    close_date: date | None = None
    allotment_date: date | None = None
    listing_date: date | None = None
    price_band_lower: Decimal | None = None
    price_band_upper: Decimal | None = None
    final_issue_price: Decimal | None = None
    currency: str | None = None
    lot_size: int | None = None
    issue_size: IPOAmount | None = None
    fresh_issue: IPOAmount | None = None
    ofs: IPOAmount | None = None
    face_value: IPOAmount | None = None
    pre_issue_shares: Decimal | None = None
    fresh_issue_shares: Decimal | None = None
    post_issue_shares: Decimal | None = None
    promoter_holding_before: Decimal | None = None
    promoter_holding_after: Decimal | None = None
    promoters: tuple[str, ...] = ()
    lead_managers: tuple[str, ...] = ()
    registrar: str | None = None
    drhp_url: str | None = None
    rhp_url: str | None = None
    official_references: tuple[str, ...] = ()
    provenance: tuple[IPODataProvenance, ...] = ()
    validation_status: IPOValidationStatus = "unverified"
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.ipo_id.strip():
            raise ValueError("ipo_id must not be empty.")
        if self.close_date and self.open_date and self.close_date < self.open_date:
            raise ValueError("IPO close date must be on or after open date.")
        for field_name in (
            "price_band_lower",
            "price_band_upper",
            "final_issue_price",
            "pre_issue_shares",
            "fresh_issue_shares",
            "post_issue_shares",
            "promoter_holding_before",
            "promoter_holding_after",
        ):
            value = getattr(self, field_name)
            if value is not None and not value.is_finite():
                raise ValueError(f"{field_name} must be finite.")
        if (
            self.price_band_lower is not None
            and self.price_band_upper is not None
            and self.price_band_lower > self.price_band_upper
        ):
            raise ValueError("Lower price band must not exceed upper price band.")
        if self.final_issue_price is not None:
            if self.final_issue_price <= 0:
                raise ValueError("Final issue price must be positive.")
            if (
                self.price_band_lower is not None
                and self.final_issue_price < self.price_band_lower
            ):
                raise ValueError("Final price must not be below the price band.")
            if (
                self.price_band_upper is not None
                and self.final_issue_price > self.price_band_upper
            ):
                raise ValueError("Final price must not exceed the price band.")
        for field_name in (
            "price_band_lower",
            "price_band_upper",
            "pre_issue_shares",
            "fresh_issue_shares",
            "post_issue_shares",
        ):
            value = getattr(self, field_name)
            if value is not None and (not value.is_finite() or value < 0):
                raise ValueError(f"{field_name} must be finite and non-negative.")
        if self.price_band_lower is not None and self.price_band_lower <= 0:
            raise ValueError("Lower price band must be positive.")
        if self.price_band_upper is not None and self.price_band_upper <= 0:
            raise ValueError("Upper price band must be positive.")
        if self.lot_size is not None and self.lot_size <= 0:
            raise ValueError("lot_size must be positive.")
        for field_name in ("promoter_holding_before", "promoter_holding_after"):
            value = getattr(self, field_name)
            if value is not None and (not value.is_finite() or not 0 <= value <= 100):
                raise ValueError(f"{field_name} must be between 0 and 100.")
        if (
            self.post_issue_shares is not None
            and self.pre_issue_shares is not None
            and self.fresh_issue_shares is not None
            and self.post_issue_shares != self.pre_issue_shares + self.fresh_issue_shares
        ):
            raise ValueError(
                "post_issue_shares must equal pre_issue_shares plus fresh_issue_shares."
            )
        if self.currency:
            normalized_currency = self.currency.upper().strip()
            object.__setattr__(self, "currency", normalized_currency or None)

    @property
    def price_band_midpoint(self) -> Decimal | None:
        if self.price_band_lower is None or self.price_band_upper is None:
            return None
        return (self.price_band_lower + self.price_band_upper) / Decimal("2")

    @property
    def resolved_post_issue_shares(self) -> Decimal | None:
        if self.post_issue_shares is not None:
            return self.post_issue_shares
        if self.pre_issue_shares is not None and self.fresh_issue_shares is not None:
            return self.pre_issue_shares + self.fresh_issue_shares
        return None


@dataclass(frozen=True)
class IPODocument:
    """Document metadata and source references; file bytes remain temporary."""

    document_id: str
    filename: str
    document_type: IPODocumentType
    source_url: str | None = None
    source_reference: str | None = None
    reporting_period: str | None = None
    validation_status: IPOValidationStatus = "unverified"


@dataclass(frozen=True)
class IPOEvidenceReference:
    """Uniform traceability record for issue, filing, peer and subscription data."""

    reference_id: str
    source_kind: str
    title: str
    evidence_text: str
    source_reference: str
    source_url: str | None = None
    source_document_id: str | None = None
    source_document_name: str | None = None
    source_location: SourceLocation | None = None
    reporting_period: str | None = None
    currency: str | None = None
    unit: str | None = None
    retrieved_at: datetime | None = None
    validation_status: IPOValidationStatus = "unverified"


@dataclass(frozen=True)
class IPOFinancialObservation:
    """Original and normalized metric value with an evidence link."""

    observation_id: str
    metric_name: str
    original_label: str
    reported_value: Decimal | None
    original_value: str | None
    reported_unit: str | None
    currency: str | None
    normalized_value: Decimal | None
    normalized_unit: str | None
    reporting_period: str | None
    period_year: int | None
    period_type: str
    reporting_scope: str | None
    segment: str | None
    source_document_id: str
    source_document_name: str
    source_location: SourceLocation | None
    evidence: str
    validation_status: IPOValidationStatus
    duplicate_status: str = "unique"
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class IPOKPI:
    """A transparent, deterministic calculation with source observations."""

    metric_name: str
    value: Decimal | None
    unit: str
    reporting_period: str | None
    scope: str | None
    formula: str
    source_observation_ids: tuple[str, ...]
    status: Literal["valid", "warning", "unavailable", "conflict"]
    explanation: str


@dataclass(frozen=True)
class IPOFinancialProfile:
    observations: tuple[IPOFinancialObservation, ...] = ()
    kpis: tuple[IPOKPI, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class IPOFinancialSnapshot:
    """Comparable company financial datum in native currency."""

    revenue: Decimal | None = None
    ebitda: Decimal | None = None
    pat: Decimal | None = None
    eps: Decimal | None = None
    net_worth: Decimal | None = None
    debt: Decimal | None = None
    cash: Decimal | None = None
    market_cap: Decimal | None = None
    enterprise_value: Decimal | None = None
    shares_outstanding: Decimal | None = None
    reporting_period: str | None = None
    as_of: date | None = None
    unit: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "revenue",
            "ebitda",
            "pat",
            "eps",
            "net_worth",
            "debt",
            "cash",
            "market_cap",
            "enterprise_value",
            "shares_outstanding",
        ):
            value = getattr(self, name)
            if value is not None and not value.is_finite():
                raise ValueError(f"{name} must be finite.")
        if self.shares_outstanding is not None and self.shares_outstanding <= 0:
            raise ValueError("shares_outstanding must be positive.")


@dataclass(frozen=True)
class IPOPeer:
    name: str
    ticker: str | None
    exchange: str | None
    industry: str | None
    business_model: str | None
    currency: str | None
    financials: IPOFinancialSnapshot
    provenance: tuple[IPODataProvenance, ...] = ()
    selected: bool = True
    selection_note: str | None = None
    validation_status: IPOValidationStatus = "unverified"

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Peer name must not be empty.")
        if self.currency:
            object.__setattr__(self, "currency", self.currency.upper().strip())


@dataclass(frozen=True)
class IPOPeerComparison:
    peer: IPOPeer
    compatibility: Literal["compatible", "limited", "excluded"]
    reasons: tuple[str, ...]
    multiples: Mapping[ValuationMethod, Decimal | None]


@dataclass(frozen=True)
class DcfAssumptions:
    """All DCF inputs must be supplied explicitly; values are fractional rates."""

    revenue_growth: Decimal | None = None
    ebit_margin: Decimal | None = None
    tax_rate: Decimal | None = None
    depreciation_pct_revenue: Decimal | None = None
    capex_pct_revenue: Decimal | None = None
    working_capital_pct_revenue_change: Decimal | None = None
    discount_rate: Decimal | None = None
    terminal_growth: Decimal | None = None
    forecast_years: int = 5

    def validate(self) -> tuple[str, ...]:
        missing = tuple(
            name
            for name in (
                "revenue_growth",
                "ebit_margin",
                "tax_rate",
                "depreciation_pct_revenue",
                "capex_pct_revenue",
                "working_capital_pct_revenue_change",
                "discount_rate",
                "terminal_growth",
            )
            if getattr(self, name) is None
        )
        if missing:
            return tuple(f"Missing DCF assumption: {name}." for name in missing)
        values = (
            self.revenue_growth,
            self.ebit_margin,
            self.tax_rate,
            self.depreciation_pct_revenue,
            self.capex_pct_revenue,
            self.working_capital_pct_revenue_change,
            self.discount_rate,
            self.terminal_growth,
        )
        if any(value is None or not value.is_finite() for value in values):
            return ("DCF assumptions must be finite decimal values.",)
        assert self.tax_rate is not None
        assert self.terminal_growth is not None
        assert self.discount_rate is not None
        if not 0 <= self.tax_rate <= 1:
            return ("DCF tax_rate must be within 0..1.",)
        if (
            self.revenue_growth is None
            or not Decimal("-1") <= self.revenue_growth <= Decimal("2")
        ):
            return ("DCF revenue_growth must be within -100%..200%.",)
        if self.ebit_margin is None or not Decimal("-1") <= self.ebit_margin <= Decimal("1"):
            return ("DCF EBIT margin must be within -100%..100%.",)
        if (
            self.depreciation_pct_revenue is None
            or not Decimal(0) <= self.depreciation_pct_revenue <= Decimal(1)
            or self.capex_pct_revenue is None
            or not Decimal(0) <= self.capex_pct_revenue <= Decimal(1)
        ):
            return ("DCF depreciation and capex percentages must be within 0..100%.",)
        if (
            self.working_capital_pct_revenue_change is None
            or not Decimal("-1")
            <= self.working_capital_pct_revenue_change
            <= Decimal(1)
        ):
            return ("DCF working-capital assumption must be within -100%..100%.",)
        if self.discount_rate is None or self.discount_rate <= 0:
            return ("DCF discount_rate must be positive.",)
        if not 0 <= self.terminal_growth <= Decimal("0.05"):
            return ("DCF terminal_growth must be within 0..5%.",)
        if self.discount_rate <= self.terminal_growth:
            return ("DCF discount_rate must exceed terminal_growth.",)
        if not 1 <= self.forecast_years <= 10:
            return ("DCF forecast_years must be between 1 and 10.",)
        return ()


@dataclass(frozen=True)
class IPOValuationConfig:
    methods: tuple[ValuationMethod, ...] = ("PE", "PB", "EV_EBITDA", "EV_SALES")
    financial_period: str | None = None
    financial_scope: str | None = None
    method_weights: Mapping[ValuationMethod, Decimal] = field(default_factory=dict)
    dcf_scenarios: Mapping[ScenarioName, DcfAssumptions] = field(default_factory=dict)
    manual_scenario_multiples: Mapping[
        ValuationMethod, Mapping[ScenarioName, Decimal]
    ] = field(default_factory=dict)
    manual_multiple_rationales: Mapping[ValuationMethod, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(set(self.methods)) != len(self.methods):
            raise ValueError("Valuation methods must not contain duplicates.")
        if any(
            not weight.is_finite() or weight <= 0
            for weight in self.method_weights.values()
        ):
            raise ValueError("Valuation method weights must be finite and positive.")
        if self.method_weights and sum(self.method_weights.values()) <= 0:
            raise ValueError("At least one valuation method weight must be positive.")
        for method, scenario_values in self.manual_scenario_multiples.items():
            if set(scenario_values) != {"conservative", "base", "optimistic"}:
                raise ValueError(
                    f"{method} must provide conservative, base and optimistic multiples."
                )
            if any(
                not value.is_finite() or value <= 0
                for value in scenario_values.values()
            ):
                raise ValueError(
                    f"{method} scenario multiples must be finite and positive."
                )
            if not (
                scenario_values["conservative"]
                <= scenario_values["base"]
                <= scenario_values["optimistic"]
            ):
                raise ValueError(f"{method} scenario multiples must be ordered.")
            if not self.manual_multiple_rationales.get(method, "").strip():
                raise ValueError(
                    f"{method} manual multiples require an evidence-based rationale."
                )
        if self.dcf_scenarios:
            if set(self.dcf_scenarios) != {
                "conservative",
                "base",
                "optimistic",
            }:
                raise ValueError(
                    "DCF requires explicit assumptions for all three scenarios."
                )
            conservative = self.dcf_scenarios["conservative"]
            base = self.dcf_scenarios["base"]
            optimistic = self.dcf_scenarios["optimistic"]
            for name, assumptions in self.dcf_scenarios.items():
                errors = assumptions.validate()
                if errors:
                    raise ValueError(
                        f"Invalid {name} DCF assumptions: {'; '.join(errors)}"
                    )
            if (
                conservative == base
                or base == optimistic
                or conservative == optimistic
            ):
                raise ValueError("DCF scenario assumptions must be distinct.")
            if (
                conservative.revenue_growth is not None
                and base.revenue_growth is not None
                and optimistic.revenue_growth is not None
                and not (
                    conservative.revenue_growth
                    <= base.revenue_growth
                    <= optimistic.revenue_growth
                )
            ):
                raise ValueError("DCF scenario revenue growth must be ordered.")
            if (
                conservative.discount_rate is not None
                and base.discount_rate is not None
                and optimistic.discount_rate is not None
                and not (
                    conservative.discount_rate
                    >= base.discount_rate
                    >= optimistic.discount_rate
                )
            ):
                raise ValueError("DCF scenario discount rates must be ordered inversely.")


@dataclass(frozen=True)
class IPOValuationMethodResult:
    method: ValuationMethod
    status: Literal["available", "unavailable", "not_suitable", "warning"]
    scenario_fair_values_per_share: Mapping[ScenarioName, Decimal]
    enterprise_value: Decimal | None
    equity_value: Decimal | None
    applied_multiples: Mapping[ScenarioName, Decimal]
    peer_median: Decimal | None
    peer_names: tuple[str, ...]
    financial_period: str | None
    financial_scope: str | None
    assumptions: tuple[str, ...]
    evidence_references: tuple[str, ...]
    data_coverage: float
    confidence: str
    warnings: tuple[str, ...] = ()
    sensitivity: Mapping[str, Decimal] = field(default_factory=dict)


@dataclass(frozen=True)
class IPOValuationResult:
    currency: str | None
    post_issue_shares: Decimal | None
    methods: tuple[IPOValuationMethodResult, ...]
    method_weights: Mapping[ValuationMethod, Decimal]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class IPOValuationScenario:
    name: ScenarioName
    fair_value_per_share: Decimal | None
    valuation_range_low: Decimal | None
    valuation_range_high: Decimal | None
    methods_used: tuple[ValuationMethod, ...]
    method_weights: Mapping[ValuationMethod, Decimal]
    applied_multiples: Mapping[ValuationMethod, Decimal]
    assumptions: tuple[str, ...]
    evidence_references: tuple[str, ...]
    risk_factors: tuple[str, ...]
    evidence_coverage: float
    confidence: str
    sensitivity: Mapping[str, Decimal]
    validation_status: IPOValidationStatus
    explanation: str


@dataclass(frozen=True)
class IPOScenarioResult:
    scenarios: tuple[IPOValuationScenario, ...]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class IPOPremiumEstimate:
    scenario: ScenarioName
    price_basis: Literal[
        "lower_price_band",
        "upper_price_band",
        "price_band_midpoint",
        "final_issue_price",
    ]
    fair_value_per_share: Decimal
    issue_price: Decimal
    premium_amount: Decimal
    premium_percentage: Decimal
    currency: str


@dataclass(frozen=True)
class IPOPremiumResult:
    label: str = "AIxFinance Estimated IPO Premium — not actual grey-market GMP."
    estimates: tuple[IPOPremiumEstimate, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class IPOSubscriptionObservation:
    category: SubscriptionCategory
    subscription_multiple: Decimal | None
    shares_offered: Decimal | None
    shares_bid: Decimal | None
    observed_at: datetime
    exchange: IPOExchange
    provenance: IPODataProvenance
    validation_status: IPOValidationStatus = "verified"
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.observed_at.tzinfo is None or self.observed_at.utcoffset() is None:
            raise ValueError("Subscription observation time must be timezone-aware.")
        if self.provenance.retrieved_at.tzinfo is None:
            raise ValueError("Subscription provenance time must be timezone-aware.")
        for name in ("subscription_multiple", "shares_offered", "shares_bid"):
            value = getattr(self, name)
            if value is not None and (not value.is_finite() or value < 0):
                raise ValueError(f"{name} must be finite and non-negative.")
        if self.shares_offered is not None and self.shares_offered == 0:
            raise ValueError("shares_offered must be positive when supplied.")
        if self.shares_offered and self.shares_bid is not None:
            calculated = self.shares_bid / self.shares_offered
            if (
                self.subscription_multiple is not None
                and abs(calculated - self.subscription_multiple) > Decimal("0.01")
            ):
                object.__setattr__(
                    self,
                    "validation_status",
                    "conflict",
                )
                object.__setattr__(
                    self,
                    "warnings",
                    self.warnings
                    + ("Reported subscription multiple conflicts with shares bid/offered.",),
                )


@dataclass(frozen=True)
class IPOSubscriptionSummary:
    observations: tuple[IPOSubscriptionObservation, ...]
    latest_by_category: Mapping[SubscriptionCategory, Decimal | None]
    conflicts: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class IPORisk:
    category: str
    description: str
    reported_or_interpreted: Literal["reported", "interpretation", "uncertain"]
    evidence_references: tuple[str, ...]
    severity: Literal["high", "medium", "low", "unknown"]
    validation_status: IPOValidationStatus
    uncertainty: str | None = None


@dataclass(frozen=True)
class IPOAssessmentDimension:
    dimension: str
    rating: IPORating
    rationale: str
    evidence_references: tuple[str, ...]
    confidence: str
    unresolved: tuple[str, ...] = ()


@dataclass(frozen=True)
class IPOAssessment:
    classification: IPOVerdict
    dimensions: tuple[IPOAssessmentDimension, ...]
    supporting_arguments: tuple[str, ...]
    opposing_arguments: tuple[str, ...]
    risks: tuple[IPORisk, ...]
    opportunities: tuple[IPORisk, ...]
    valuation_concerns: tuple[str, ...]
    governance_concerns: tuple[str, ...]
    missing_information: tuple[str, ...]
    unresolved_conflicts: tuple[str, ...]
    evidence_coverage: float
    confidence: str
    explanation: str
    recommendation: None = None


@dataclass(frozen=True)
class IPOCrossSourceFinding:
    """One cross-source statement with its evidence and epistemic status."""

    topic: str
    statement: str
    statement_type: Literal["reported", "calculated", "interpretation", "uncertain"]
    evidence_references: tuple[str, ...]
    confidence: str
    uncertainty: str | None = None


@dataclass(frozen=True)
class IPOCrossSourceSynthesis:
    """Deterministic integration of IPO-specific source groups."""

    findings: tuple[IPOCrossSourceFinding, ...]
    unresolved_conflicts: tuple[str, ...]
    uncovered_topics: tuple[str, ...]
    summary: str


@dataclass(frozen=True)
class IPOProviderResult:
    provider: str
    status: Literal["available", "partial", "unavailable", "failed"]
    issues: tuple[IPOIssue, ...] = ()
    retrieved_at: datetime | None = None
    source_reference: str | None = None
    warnings: tuple[str, ...] = ()
    error: str | None = None

    def __post_init__(self) -> None:
        if not self.provider.strip():
            raise ValueError("Provider name must not be empty.")
        if (
            self.retrieved_at is not None
            and (
                self.retrieved_at.tzinfo is None
                or self.retrieved_at.utcoffset() is None
            )
        ):
            raise ValueError("Provider retrieval time must be timezone-aware.")


@dataclass(frozen=True)
class IPODiscoveryQuery:
    statuses: tuple[IPOStatus, ...] = ()
    boards: tuple[IPOBoard, ...] = ()
    exchanges: tuple[IPOExchange, ...] = ()
    start_date: date | None = None
    end_date: date | None = None
    company_query: str | None = None

    def __post_init__(self) -> None:
        if self.start_date and self.end_date and self.start_date > self.end_date:
            raise ValueError("Discovery start date must not be after end date.")


@dataclass(frozen=True)
class IPOSubscriptionProviderResult:
    provider: str
    status: Literal["available", "partial", "unavailable", "failed"]
    observations: tuple[IPOSubscriptionObservation, ...] = ()
    retrieved_at: datetime | None = None
    warnings: tuple[str, ...] = ()
    error: str | None = None

    def __post_init__(self) -> None:
        if not self.provider.strip():
            raise ValueError("Provider name must not be empty.")
        if (
            self.retrieved_at is not None
            and (
                self.retrieved_at.tzinfo is None
                or self.retrieved_at.utcoffset() is None
            )
        ):
            raise ValueError("Provider retrieval time must be timezone-aware.")


@dataclass(frozen=True)
class IPOStageError:
    code: str
    message: str
    exception_type: str | None = None


@dataclass(frozen=True)
class IPOStageResult:
    name: IPOStageName
    status: IPOStageStatus
    started_at: datetime | None = None
    ended_at: datetime | None = None
    duration_seconds: float | None = None
    input_available: bool = False
    output_available: bool = False
    warnings: tuple[str, ...] = ()
    errors: tuple[IPOStageError, ...] = ()

    def __post_init__(self) -> None:
        if (
            self.started_at is not None
            and (self.started_at.tzinfo is None or self.started_at.utcoffset() is None)
        ):
            raise ValueError("Stage start time must be timezone-aware.")
        if (
            self.ended_at is not None
            and (self.ended_at.tzinfo is None or self.ended_at.utcoffset() is None)
        ):
            raise ValueError("Stage end time must be timezone-aware.")
        if (
            self.duration_seconds is not None
            and (not math.isfinite(self.duration_seconds) or self.duration_seconds < 0)
        ):
            raise ValueError("Stage duration must be finite and non-negative.")


@dataclass(frozen=True)
class IPOWorkflowConfig:
    run_discovery: bool = True
    analyze_documents: bool = True
    analyze_financials: bool = True
    analyze_qualitative: bool = True
    analyze_peers: bool = True
    analyze_market_environment: bool = False
    analyze_subscription: bool = True
    run_synthesis: bool = True
    run_assessment: bool = True
    generate_report: bool = False
    local_llm_enabled: bool = True
    valuation: IPOValuationConfig = field(default_factory=IPOValuationConfig)
    outlook_scoring: OutlookScoringConfig = field(default_factory=OutlookScoringConfig)


@dataclass(frozen=True)
class IPOWorkflowInput:
    issue: IPOIssue | None = None
    company_name: str | None = None
    issue_id: str | None = None
    statuses: tuple[IPOStatus, ...] = (
        "upcoming",
        "open",
        "closed",
        "allotment_pending",
        "listed",
    )
    boards: tuple[IPOBoard, ...] = ("mainboard", "sme")
    exchanges: tuple[IPOExchange, ...] = ("NSE", "BSE")
    ipo_start_date: date | None = None
    ipo_end_date: date | None = None
    document_paths: tuple[Path, ...] = ()
    document_metadata: Mapping[str, IPODocumentType] = field(default_factory=dict)
    selected_peers: tuple[IPOPeer, ...] = ()
    subscription_observations: tuple[IPOSubscriptionObservation, ...] = ()
    market_start_date: date | None = None
    market_end_date: date | None = None
    analysis_date: date = field(default_factory=date.today)
    config: IPOWorkflowConfig = field(default_factory=IPOWorkflowConfig)

    def __post_init__(self) -> None:
        if isinstance(self.analysis_date, datetime):
            raise ValueError("analysis_date must be a date, not a datetime.")
        if self.ipo_start_date and self.ipo_end_date and self.ipo_start_date > self.ipo_end_date:
            raise ValueError("IPO date filter start must not be after end.")
        if (self.market_start_date is None) != (self.market_end_date is None):
            raise ValueError("Both market environment date boundaries are required.")
        if (
            self.market_start_date
            and self.market_end_date
            and self.market_start_date >= self.market_end_date
        ):
            raise ValueError("Market end date must be after start date.")
        object.__setattr__(
            self, "document_paths", tuple(Path(path) for path in self.document_paths)
        )


@dataclass(frozen=True)
class IPOWorkflowResult:
    run_id: str
    started_at: datetime
    ended_at: datetime
    status: IPOWorkflowStatus
    issue: IPOIssue | None
    discovery: tuple[IPOProviderResult, ...]
    documents: tuple[IPODocument, ...]
    financial_extractions: tuple[FinancialExtractionResult, ...]
    financial_normalizations: tuple[FinancialNormalizationResult, ...]
    financial_analyses: tuple[FinancialAnalysisResult, ...]
    financial_profile: IPOFinancialProfile
    qualitative_analyses: tuple[QualitativeAnalysisResult, ...]
    peers: tuple[IPOPeerComparison, ...]
    market_environment: HistoricalMarketData | None
    valuation: IPOValuationResult | None
    scenarios: IPOScenarioResult | None
    premium: IPOPremiumResult | None
    subscription: IPOSubscriptionSummary | None
    synthesis: SynthesisResult | None
    ipo_synthesis: IPOCrossSourceSynthesis | None
    assessment: IPOAssessment | None
    source_references: tuple[SynthesisEvidenceReference, ...]
    ipo_evidence_references: tuple[IPOEvidenceReference, ...]
    stages: tuple[IPOStageResult, ...]
    warnings: tuple[str, ...] = ()
    report_pdf: bytes | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, object]:
        return _serialize(self)

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def _serialize(value: object, key: str | None = None) -> object:
    if key and re.search(
        r"(?:api[_-]?key|access[_-]?token|token|authorization|"
        r"client[_-]?secret|password|report_pdf)",
        key,
        re.IGNORECASE,
    ):
        return "[REDACTED]"
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: _serialize(getattr(value, item.name), item.name)
            for item in fields(value)
            if item.name != "report_pdf"
        }
    if isinstance(value, Mapping):
        return {str(k): _serialize(v, str(k)) for k, v in value.items()}
    if isinstance(value, (tuple, list, set)):
        return [_serialize(item) for item in value]
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return value.name
    if isinstance(value, Decimal):
        return str(value) if value.is_finite() else None
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, bytes):
        return "[BINARY DATA OMITTED]"
    if value is None or isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    return str(value)
