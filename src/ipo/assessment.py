"""Conservative, non-recommendation IPO assessment over cited evidence."""
from __future__ import annotations

from decimal import Decimal
import re
from typing import Sequence

from models.qualitative import QualitativeAnalysisResult, QualitativeObservation
from models.market import HistoricalMarketData
from models.synthesis import SynthesisEvidenceReference, SynthesisResult

from ipo.models import (
    IPOAssessment,
    IPOAssessmentDimension,
    IPOFinancialProfile,
    IPOIssue,
    IPOPeerComparison,
    IPOPremiumResult,
    IPORisk,
    IPOScenarioResult,
    IPOSubscriptionSummary,
)


_GOVERNANCE_TERMS = re.compile(
    r"promoter|governance|auditor|audit qualification|litigation|"
    r"related.party|regulatory|compliance|fraud|investigation",
    re.IGNORECASE,
)
_RISK_SEVERITY = {"high": "high", "medium": "medium", "low": "low"}


def assess_ipo(
    issue: IPOIssue | None,
    financial_profile: IPOFinancialProfile,
    qualitative_analyses: Sequence[QualitativeAnalysisResult],
    peers: Sequence[IPOPeerComparison],
    scenarios: IPOScenarioResult | None,
    premium: IPOPremiumResult | None,
    subscription: IPOSubscriptionSummary | None,
    synthesis: SynthesisResult | None,
    market_environment: HistoricalMarketData | None = None,
) -> IPOAssessment:
    observations = tuple(
        item
        for analysis in qualitative_analyses
        for item in analysis.observations
    )
    refs = synthesis.source_references if synthesis else ()
    dimensions = (
        _business_quality(observations),
        _financial_health(financial_profile),
        _growth(financial_profile),
        _profitability(financial_profile),
        _management(observations),
        _valuation(issue, scenarios, premium),
        _structure(issue),
        _demand(subscription),
        _market_environment(market_environment),
        _risks_dimension(observations),
    )
    risks, opportunities = _risk_items(observations, refs)
    missing: list[str] = []
    conflicts = list(financial_profile.warnings)
    valuation_concerns: list[str] = []
    governance_concerns: list[str] = []

    if issue is None:
        missing.append("A selected or manually entered IPO issue is unavailable.")
    else:
        if issue.price_band_lower is None and issue.final_issue_price is None:
            missing.append("Issue price or price band is unavailable.")
            valuation_concerns.append(
                "EIP cannot be calculated without an issue price."
            )
        if issue.resolved_post_issue_shares is None:
            missing.append("Post-issue share count is unavailable.")
            valuation_concerns.append(
                "Per-share valuation is unavailable without post-issue shares."
            )
    if not financial_profile.observations:
        missing.append("No verified IPO financial observations are available.")
    if not peers:
        missing.append("No peer data were supplied or validated.")
    elif not any(item.compatibility == "compatible" for item in peers):
        missing.append("No compatible, provenance-backed peer was available.")
    if subscription is None or not subscription.observations:
        missing.append("Official subscription observations are unavailable.")
    if not observations:
        missing.append("No qualitative disclosures were validated from the documents.")
    if scenarios is None or not any(
        item.fair_value_per_share is not None for item in scenarios.scenarios
    ):
        valuation_concerns.append(
            "No supported valuation scenario is available; no fair value is inferred."
        )
    if premium is None or not premium.estimates:
        valuation_concerns.append(
            "No Estimated IPO Premium was calculated from a supported fair value."
        )

    for observation in observations:
        if observation.category == "risks" and _GOVERNANCE_TERMS.search(
            observation.claim + " " + observation.evidence_quote
        ):
            governance_concerns.append(
                f"{observation.claim} (source: {observation.source_id})"
            )
    conflicts.extend(
        item
        for analysis in qualitative_analyses
        for item in analysis.warnings
        if "conflict" in item.casefold() or "contradict" in item.casefold()
    )
    conflicts.extend(synthesis.errors if synthesis else ())
    conflicts = list(dict.fromkeys(conflicts))

    available = [
        item for item in dimensions if item.rating != "unavailable"
    ]
    coverage = Decimal(len(available)) / Decimal(len(dimensions))
    verdict = _classify(dimensions)
    confidence = (
        "high"
        if coverage >= Decimal("0.8") and not conflicts and len(risks) < 3
        else "medium"
        if coverage >= Decimal("0.5")
        else "low"
    )
    support = tuple(
        f"{item.dimension}: {item.rationale}"
        for item in dimensions
        if item.rating == "favorable"
    )
    opposition = tuple(
        f"{item.dimension}: {item.rationale}"
        for item in dimensions
        if item.rating == "unfavorable"
    )
    explanation = (
        f"{verdict.replace('_', ' ').title()} assessment based on "
        f"{len(available)} of {len(dimensions)} available dimensions. "
        "Business quality, financial health, valuation, demand and risks are "
        "reported separately; this is not a buy/sell/hold recommendation."
    )
    return IPOAssessment(
        classification=verdict,
        dimensions=dimensions,
        supporting_arguments=support,
        opposing_arguments=opposition,
        risks=risks,
        opportunities=opportunities,
        valuation_concerns=tuple(dict.fromkeys(valuation_concerns)),
        governance_concerns=tuple(dict.fromkeys(governance_concerns)),
        missing_information=tuple(dict.fromkeys(missing)),
        unresolved_conflicts=tuple(conflicts),
        evidence_coverage=float(coverage),
        confidence=confidence,
        explanation=explanation,
        recommendation=None,
    )


def _business_quality(
    observations: Sequence[QualitativeObservation],
) -> IPOAssessmentDimension:
    relevant = [
        item for item in observations
        if item.category in {
            "business_overview",
            "competitive_position",
            "performance_drivers",
            "opportunities",
        }
        and item.validation_status == "verified"
    ]
    return _dimension_from_evidence(
        "business_quality",
        relevant,
        "Business-quality commentary is limited to verified prospectus observations.",
    )


def _financial_health(profile: IPOFinancialProfile) -> IPOAssessmentDimension:
    relevant = [
        item for item in profile.kpis
        if item.metric_name in {
            "debt_to_equity",
            "cash_conversion",
            "ebitda_growth",
            "pat_growth",
        }
        and item.value is not None
        and item.status == "valid"
    ]
    if not relevant:
        return IPOAssessmentDimension(
            "financial_health",
            "unavailable",
            "No compatible, validated leverage, cash-conversion or earnings-trend KPI.",
            (),
            "low",
            ("Missing or incompatible financial statement inputs.",),
        )
    positive = sum(
        item.metric_name in {"ebitda_growth", "pat_growth"} and item.value >= 0
        or item.metric_name == "cash_conversion" and item.value >= 1
        or item.metric_name == "debt_to_equity" and item.value <= 1
        for item in relevant
    )
    negative = sum(
        item.metric_name in {"ebitda_growth", "pat_growth"} and item.value < 0
        or item.metric_name == "cash_conversion" and item.value < 0
        or item.metric_name == "debt_to_equity" and item.value > 2
        for item in relevant
    )
    rating = "mixed" if positive and negative else (
        "favorable" if positive and not negative else
        "unfavorable" if negative and not positive else "neutral"
    )
    refs = tuple(
        dict.fromkeys(
            reference
            for item in relevant
            for reference in item.source_observation_ids
        )
    )
    rationale = "; ".join(
        f"{item.metric_name}={item.value} {item.unit} ({item.reporting_period})"
        for item in relevant
    )
    return IPOAssessmentDimension(
        "financial_health",
        rating,
        rationale,
        refs,
        "medium",
    )


def _growth(profile: IPOFinancialProfile) -> IPOAssessmentDimension:
    kpis = [
        item for item in profile.kpis
        if item.metric_name in {"revenue_growth", "ebitda_growth", "pat_growth"}
        and item.value is not None
        and item.status == "valid"
    ]
    if not kpis:
        return IPOAssessmentDimension(
            "growth", "unavailable", "No compatible year-on-year growth data.",
            (), "low", ("At least two comparable annual periods are required.",)
        )
    values = [item.value for item in kpis if item.value is not None]
    has_positive = any(value > 0 for value in values)
    has_negative = any(value < 0 for value in values)
    rating = "mixed" if has_positive and has_negative else (
        "favorable" if has_positive else
        "unfavorable" if has_negative else "neutral"
    )
    return IPOAssessmentDimension(
        "growth",
        rating,
        "; ".join(f"{item.metric_name}={item.value}%" for item in kpis),
        tuple(
            dict.fromkeys(
                reference
                for item in kpis
                for reference in item.source_observation_ids
            )
        ),
        "medium",
    )


def _profitability(profile: IPOFinancialProfile) -> IPOAssessmentDimension:
    kpis = [
        item for item in profile.kpis
        if item.metric_name in {"ebitda_margin", "ebit_margin", "pat_margin"}
        and item.value is not None
        and item.status == "valid"
    ]
    if not kpis:
        return IPOAssessmentDimension(
            "profitability", "unavailable",
            "No compatible reported revenue and profit values for margins.",
            (), "low"
        )
    vals = [item.value for item in kpis if item.value is not None]
    positive = any(value > 0 for value in vals)
    negative = any(value < 0 for value in vals)
    rating = "mixed" if positive and negative else (
        "favorable" if positive else
        "unfavorable" if negative else "neutral"
    )
    return IPOAssessmentDimension(
        "profitability",
        rating,
        "; ".join(f"{item.metric_name}={item.value}%" for item in kpis),
        tuple(
            dict.fromkeys(
                reference
                for item in kpis
                for reference in item.source_observation_ids
            )
        ),
        "medium",
    )


def _management(
    observations: Sequence[QualitativeObservation],
) -> IPOAssessmentDimension:
    relevant = [
        item for item in observations
        if _GOVERNANCE_TERMS.search(item.claim + " " + item.evidence_quote)
        and item.validation_status == "verified"
    ]
    if not relevant:
        return IPOAssessmentDimension(
            "management_governance",
            "unavailable",
            "No verified management/governance disclosure was identified.",
            (),
            "low",
        )
    negative = [
        item for item in relevant
        if item.category == "risks" or item.sentiment in {"negative", "mixed"}
    ]
    rating = "unfavorable" if negative else "neutral"
    return _dimension_from_evidence(
        "management_governance",
        relevant,
        (
            "Verified governance disclosures include potential concerns."
            if negative
            else "Governance-related disclosures were found; absence of identified concerns is not an assurance."
        ),
        rating=rating,
    )


def _valuation(
    issue: IPOIssue | None,
    scenarios: IPOScenarioResult | None,
    premium: IPOPremiumResult | None,
) -> IPOAssessmentDimension:
    if issue is None or scenarios is None or premium is None:
        return IPOAssessmentDimension(
            "valuation", "unavailable", "Issue terms or supported valuation are unavailable.",
            (), "low"
        )
    base = next(
        (item for item in scenarios.scenarios if item.name == "base"),
        None,
    )
    midpoint_estimates = [
        item for item in premium.estimates
        if item.scenario == "base" and item.price_basis == "price_band_midpoint"
    ]
    if not base or base.fair_value_per_share is None or not midpoint_estimates:
        return IPOAssessmentDimension(
            "valuation",
            "unavailable",
            "A base fair value or price-band midpoint is unavailable.",
            (),
            "low",
        )
    estimate = midpoint_estimates[0]
    if estimate.premium_amount > 0:
        rating = "favorable"
        detail = "Midpoint issue price is below the base internal fair-value estimate."
    elif estimate.premium_amount < 0:
        rating = "unfavorable"
        detail = "Midpoint issue price is above the base internal fair-value estimate."
    else:
        rating = "neutral"
        detail = "Midpoint issue price equals the base internal fair-value estimate."
    return IPOAssessmentDimension(
        "valuation",
        rating,
        f"{detail} EIP is valuation-derived and is not actual grey-market GMP.",
        base.evidence_references,
        base.confidence,
    )


def _structure(issue: IPOIssue | None) -> IPOAssessmentDimension:
    if issue is None:
        return IPOAssessmentDimension(
            "ipo_structure", "unavailable", "IPO issue structure is unavailable.", (), "low"
        )
    fresh = issue.fresh_issue.amount if issue.fresh_issue else None
    ofs = issue.ofs.amount if issue.ofs else None
    if fresh is None and ofs is None:
        return IPOAssessmentDimension(
            "ipo_structure",
            "unavailable",
            "Fresh issue and OFS components were not provided.",
            (),
            "low",
        )
    return IPOAssessmentDimension(
        "ipo_structure",
        "neutral",
        f"Fresh issue amount: {fresh if fresh is not None else 'unavailable'} "
        f"{issue.fresh_issue.unit if issue.fresh_issue else ''}; "
        f"OFS amount: {ofs if ofs is not None else 'unavailable'} "
        f"{issue.ofs.unit if issue.ofs else ''}. OFS proceeds go to selling holders, "
        "not to the company.",
        tuple(item.source_reference or "" for item in issue.provenance),
        "medium" if issue.provenance else "low",
    )


def _demand(subscription: IPOSubscriptionSummary | None) -> IPOAssessmentDimension:
    if subscription is None or not subscription.observations:
        return IPOAssessmentDimension(
            "subscription_demand", "unavailable",
            "Official subscription observations are unavailable.", (), "low"
        )
    latest = [
        item
        for item in subscription.observations
        if item.validation_status == "verified"
    ]
    if not latest:
        return IPOAssessmentDimension(
            "subscription_demand", "unavailable",
            "No verified official subscription observation is available.", (), "low"
        )
    most_recent = max(item.observed_at for item in latest)
    at_latest = [item for item in latest if item.observed_at == most_recent]
    total = [item for item in at_latest if item.category == "total"]
    if not total or total[0].subscription_multiple is None:
        return IPOAssessmentDimension(
            "subscription_demand",
            "unavailable",
            "Latest official update has no total subscription multiple.",
            tuple(item.provenance.source_reference or "" for item in at_latest),
            "low",
        )
    value = total[0].subscription_multiple
    if value > 1:
        rating = "favorable"
        description = "Latest sourced total bids exceed shares offered."
    elif value < 1:
        rating = "unfavorable"
        description = "Latest sourced total bids are below shares offered."
    else:
        rating = "neutral"
        description = "Latest sourced total bids equal shares offered."
    return IPOAssessmentDimension(
        "subscription_demand",
        rating,
        f"{description} Subscription is a demand observation, not a valuation or GMP.",
        tuple(item.provenance.source_reference or "" for item in total),
        "medium",
    )


def _market_environment(
    market_data: HistoricalMarketData | None,
) -> IPOAssessmentDimension:
    if market_data is None or len(market_data.bars) < 2:
        return IPOAssessmentDimension(
            "market_environment",
            "unavailable",
            "Market-environment evidence was not available.",
            (),
            "low",
        )
    first = market_data.bars[0].adjusted_close or market_data.bars[0].close
    last = market_data.bars[-1].adjusted_close or market_data.bars[-1].close
    if first is None or last is None or first <= 0:
        return IPOAssessmentDimension(
            "market_environment",
            "unavailable",
            "Benchmark history lacks comparable positive closing prices.",
            (),
            "low",
        )
    change = Decimal(str((last - first) / first * 100))
    rating = "neutral" if change == 0 else (
        "favorable" if change > 0 else "unfavorable"
    )
    return IPOAssessmentDimension(
        "market_environment",
        rating,
        f"{market_data.instrument.ticker} changed {change:.2f}% from "
        f"{market_data.bars[0].date} to {market_data.bars[-1].date}; "
        "historical movement is context, not a forecast.",
        ("market-environment:nifty50",),
        "low",
    )


def _risks_dimension(
    observations: Sequence[QualitativeObservation],
) -> IPOAssessmentDimension:
    relevant = [
        item for item in observations
        if item.category == "risks" and item.validation_status == "verified"
    ]
    if not relevant:
        return IPOAssessmentDimension(
            "risks_and_uncertainty",
            "unavailable",
            "No verified risk-factor observations were extracted.",
            (),
            "low",
        )
    return _dimension_from_evidence(
        "risks_and_uncertainty",
        relevant,
        f"{len(relevant)} verified risk disclosure(s) were identified; their existence is not itself a risk score.",
        rating="mixed",
    )


def _risk_items(
    observations: Sequence[QualitativeObservation],
    references: Sequence[SynthesisEvidenceReference],
) -> tuple[tuple[IPORisk, ...], tuple[IPORisk, ...]]:
    source_to_reference: dict[str, str] = {}
    for reference in references:
        source_to_reference[reference.source_reference] = reference.reference_id
    risks: list[IPORisk] = []
    opportunities: list[IPORisk] = []
    for item in observations:
        if item.validation_status not in {"verified", "partially_verified"}:
            continue
        if item.category not in {"risks", "opportunities"}:
            continue
        claim_type = (
            "interpretation"
            if item.claim_type == "model_interpretation"
            else "reported"
            if item.claim_type in {"reported_fact", "management_statement"}
            else "uncertain"
        )
        target = risks if item.category == "risks" else opportunities
        target.append(
            IPORisk(
                category=item.subcategory or item.category,
                description=item.claim,
                reported_or_interpreted=claim_type,
                evidence_references=(
                    source_to_reference.get(item.source_id, item.source_id),
                ),
                severity=_RISK_SEVERITY.get(item.materiality, "unknown"),
                validation_status=(
                    "verified" if item.validation_status == "verified" else "partially_verified"
                ),
                uncertainty=(
                    item.warnings[0] if item.warnings else None
                ),
            )
        )
    return tuple(risks), tuple(opportunities)


def _dimension_from_evidence(
    name: str,
    observations: Sequence[QualitativeObservation],
    rationale: str,
    *,
    rating: str | None = None,
) -> IPOAssessmentDimension:
    if not observations:
        return IPOAssessmentDimension(
            name, "unavailable", "No verified source evidence is available.", (), "low"
        )
    selected_rating = rating or (
        "mixed"
        if any(item.sentiment in {"positive", "negative", "mixed"} for item in observations)
        else "neutral"
    )
    refs = tuple(dict.fromkeys(item.source_id for item in observations))
    return IPOAssessmentDimension(
        name,
        selected_rating,  # type: ignore[arg-type]
        rationale,
        refs,
        "medium" if all(item.validation_status == "verified" for item in observations) else "low",
    )


def _classify(dimensions: Sequence[IPOAssessmentDimension]):
    by_name = {item.dimension: item for item in dimensions}
    required = (
        by_name["business_quality"],
        by_name["financial_health"],
        by_name["valuation"],
        by_name["management_governance"],
    )
    if any(item.rating == "unavailable" for item in required):
        return "insufficient_evidence"
    available = [item for item in dimensions if item.rating != "unavailable"]
    if len(available) < 6:
        return "insufficient_evidence"
    critical_unfavorable = any(
        by_name[name].rating == "unfavorable"
        for name in ("business_quality", "financial_health", "management_governance")
    )
    if critical_unfavorable:
        return "unattractive"
    positives = sum(item.rating == "favorable" for item in available)
    negatives = sum(item.rating == "unfavorable" for item in available)
    return "attractive" if positives >= 4 and negatives == 0 else (
        "unattractive" if negatives >= 4 else "mixed"
    )
