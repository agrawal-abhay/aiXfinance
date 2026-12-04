"""Typed, evidence-linked models for deterministic investment outlooks."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Literal, Mapping

from models.synthesis import SynthesisCompany


OutlookDimension = Literal[
    "financial_health",
    "growth",
    "profitability",
    "management",
    "market_performance",
    "external_environment",
]
OutlookClassification = Literal[
    "bullish", "bearish", "neutral", "mixed", "insufficient_evidence"
]
DimensionClassification = Literal[
    "favorable", "unfavorable", "neutral", "mixed", "unavailable"
]
EvidenceDirection = Literal["supporting", "opposing"]
RiskOpportunityKind = Literal["risk", "opportunity"]
NarrativeStatus = Literal["generated", "unavailable", "rejected", "not_requested"]


@dataclass(frozen=True)
class OutlookScoringConfig:
    """Transparent scoring controls; scores are not probabilities or returns."""

    dimension_weights: Mapping[OutlookDimension, float] = field(
        default_factory=lambda: {
            "financial_health": 0.20,
            "growth": 0.20,
            "profitability": 0.15,
            "management": 0.15,
            "market_performance": 0.15,
            "external_environment": 0.15,
        }
    )
    max_dimension_weight: float = 0.35
    allow_dominant_dimension: bool = False
    dominant_dimension_justification: str | None = None
    neutral_prior_weight: float = 2.0
    evidence_coverage_target: int = 2
    bullish_threshold: float = 60.0
    bearish_threshold: float = 40.0
    minimum_dimensions_for_directional_classification: int = 3
    minimum_confidence_for_directional_classification: float = 0.35
    contradiction_dampening: float = 0.25
    validation_weights: Mapping[str, float] = field(
        default_factory=lambda: {
            "verified": 1.0,
            "partially_verified": 0.65,
            "unverified": 0.0,
            "rejected": 0.0,
        }
    )
    source_reliability: Mapping[str, float] = field(
        default_factory=lambda: {
            "financial": 1.0,
            "qualitative": 0.80,
            "market": 0.85,
            "news": 0.70,
            "finding": 0.65,
        }
    )
    materiality_weights: Mapping[str, float] = field(
        default_factory=lambda: {
            "high": 1.0,
            "medium": 0.75,
            "low": 0.50,
            "unknown": 0.35,
        }
    )
    recency_buckets_days: tuple[int, ...] = (90, 180, 365)
    recency_weights: tuple[float, ...] = (1.0, 0.8, 0.6, 0.4)
    generate_narrative: bool = True
    max_narrative_references: int = 12
    max_narrative_excerpt_chars: int = 500

    def __post_init__(self) -> None:
        dimensions = {
            "financial_health",
            "growth",
            "profitability",
            "management",
            "market_performance",
            "external_environment",
        }
        if set(self.dimension_weights) != dimensions:
            raise ValueError("dimension_weights must define all six outlook dimensions.")
        if any(value < 0 for value in self.dimension_weights.values()):
            raise ValueError("dimension_weights must not be negative.")
        if sum(self.dimension_weights.values()) <= 0:
            raise ValueError("At least one dimension weight must be positive.")
        if any(not 0 <= value <= 1 for value in self.dimension_weights.values()):
            raise ValueError("dimension_weights must be between 0 and 1.")
        if not 0 < self.max_dimension_weight <= 1:
            raise ValueError("max_dimension_weight must be in (0, 1].")
        dominant = max(self.dimension_weights.values())
        if dominant > self.max_dimension_weight and not (
            self.allow_dominant_dimension
            and self.dominant_dimension_justification
            and self.dominant_dimension_justification.strip()
        ):
            raise ValueError(
                "A dominant dimension weight requires explicit permission and justification."
            )
        if self.neutral_prior_weight <= 0:
            raise ValueError("neutral_prior_weight must be positive.")
        if self.evidence_coverage_target < 1:
            raise ValueError("evidence_coverage_target must be at least one.")
        if not 0 <= self.bearish_threshold < self.bullish_threshold <= 100:
            raise ValueError("Classification thresholds must be ordered within 0..100.")
        if not 1 <= self.minimum_dimensions_for_directional_classification <= 6:
            raise ValueError("minimum_dimensions_for_directional_classification must be 1..6.")
        if not 0 <= self.minimum_confidence_for_directional_classification <= 1:
            raise ValueError("minimum confidence must be between 0 and 1.")
        if self.contradiction_dampening < 0:
            raise ValueError("contradiction_dampening must not be negative.")
        if len(self.recency_weights) != len(self.recency_buckets_days) + 1:
            raise ValueError("recency_weights needs one value per age bucket.")
        if any(not 0 <= value <= 1 for value in self.recency_weights):
            raise ValueError("recency_weights must be between 0 and 1.")
        if tuple(sorted(self.recency_buckets_days)) != self.recency_buckets_days:
            raise ValueError("recency_buckets_days must be increasing.")
        for weight_map in (
            self.validation_weights,
            self.source_reliability,
            self.materiality_weights,
        ):
            if any(not 0 <= value <= 1 for value in weight_map.values()):
                raise ValueError("Scoring reliability weights must be between 0 and 1.")
        if self.max_narrative_references < 1 or self.max_narrative_excerpt_chars < 1:
            raise ValueError("Narrative context limits must be positive.")


@dataclass(frozen=True)
class OutlookCitation:
    """A verifiable quote attached to a synthesis reference."""

    reference_id: str
    quote: str


@dataclass(frozen=True)
class OutlookEvidenceContribution:
    """One traceable input to a dimension score."""

    reference_id: str
    direction: EvidenceDirection
    rationale: str
    weight: float
    independence_key: str


@dataclass(frozen=True)
class OutlookDimensionScore:
    """One scored dimension; ``score=None`` means evidence was unavailable."""

    dimension: OutlookDimension
    score: float | None
    classification: DimensionClassification
    confidence: float
    coverage: float
    effective_weight: float
    independent_evidence_count: int
    unresolved_conflicts: int
    contributions: tuple[OutlookEvidenceContribution, ...] = ()
    explanation: str = ""


@dataclass(frozen=True)
class OutlookRiskOpportunity:
    """A cited risk or opportunity, retaining its claim/interpretation status."""

    item_id: str
    kind: RiskOpportunityKind
    category: str
    description: str
    potential_impact: str | None
    claim_type: str | None
    is_interpretation: bool
    confidence: float | None
    materiality: str
    validation_status: str
    uncertainty: str | None
    citations: tuple[OutlookCitation, ...]


@dataclass(frozen=True)
class OutlookNarrativeClaim:
    """An LLM-authored statement retained only after evidence validation."""

    statement: str
    citations: tuple[OutlookCitation, ...]


@dataclass(frozen=True)
class OutlookNarrative:
    """Bounded narrative content; it has no authority over deterministic scores."""

    summary: OutlookNarrativeClaim | None
    supporting_arguments: tuple[OutlookNarrativeClaim, ...] = ()
    opposing_arguments: tuple[OutlookNarrativeClaim, ...] = ()


@dataclass(frozen=True)
class InvestmentOutlookResult:
    """Deterministic, evidence-backed outlook assessment for one company."""

    company: SynthesisCompany
    analysis_date: date
    overall_score: float | None
    classification: OutlookClassification
    confidence: float
    coverage: float
    dimensions: tuple[OutlookDimensionScore, ...]
    risks_and_opportunities: tuple[OutlookRiskOpportunity, ...]
    narrative: OutlookNarrative | None
    narrative_status: NarrativeStatus
    effective_dimension_weights: Mapping[OutlookDimension, float]
    summary: str
    methodology: str
    warnings: tuple[str, ...] = ()

    @property
    def available_dimensions(self) -> tuple[OutlookDimension, ...]:
        return tuple(
            item.dimension for item in self.dimensions if item.score is not None
        )
