"""Deterministic cross-source synthesis for IPO evidence."""
from __future__ import annotations

from typing import Sequence

from models.market import HistoricalMarketData
from models.qualitative import QualitativeAnalysisResult
from models.synthesis import SynthesisResult

from ipo.models import (
    IPOCrossSourceFinding,
    IPOCrossSourceSynthesis,
    IPOFinancialProfile,
    IPOIssue,
    IPOPeerComparison,
    IPOPremiumResult,
    IPOScenarioResult,
    IPOSubscriptionSummary,
)


def synthesize_ipo_evidence(
    issue: IPOIssue | None,
    profile: IPOFinancialProfile,
    qualitative: Sequence[QualitativeAnalysisResult],
    peers: Sequence[IPOPeerComparison],
    scenarios: IPOScenarioResult | None,
    premium: IPOPremiumResult | None,
    subscription: IPOSubscriptionSummary | None,
    market_environment: HistoricalMarketData | None,
    synthesis: SynthesisResult | None = None,
) -> IPOCrossSourceSynthesis:
    """Combine source groups without adding unstated facts or recommendations."""
    findings: list[IPOCrossSourceFinding] = []
    uncovered: list[str] = []
    conflicts = list(profile.warnings)

    if issue is not None:
        issue_refs = tuple(
            item.source_reference or issue.ipo_id for item in issue.provenance
        ) or issue.official_references
        price_band = (
            f"{issue.price_band_lower}–{issue.price_band_upper}"
            if issue.price_band_lower is not None
            and issue.price_band_upper is not None
            else "not fully reported"
        )
        findings.append(
            IPOCrossSourceFinding(
                topic="issue_terms",
                statement=(
                    f"{issue.company.name}: {issue.issue_type} issue, "
                    f"status {issue.status}, price band {price_band} "
                    f"{issue.currency or 'currency unspecified'}."
                ),
                statement_type="reported",
                evidence_references=issue_refs,
                confidence=(
                    "low"
                    if issue.validation_status in {"unverified", "missing", "conflict"}
                    else "medium"
                ),
                uncertainty=(
                    "; ".join(issue.warnings) or None
                ),
            )
        )
    else:
        uncovered.append("IPO issue metadata")

    if profile.kpis:
        for item in profile.kpis:
            findings.append(
                IPOCrossSourceFinding(
                    topic="financials",
                    statement=(
                        f"{item.metric_name} is {item.value} {item.unit} for "
                        f"{item.reporting_period or 'an unspecified period'} "
                        f"({item.scope or 'scope unspecified'})."
                    ),
                    statement_type=(
                        "reported"
                        if item.formula.startswith("Reported;")
                        else "calculated"
                    ),
                    evidence_references=item.source_observation_ids,
                    confidence="medium" if item.status == "valid" else "low",
                    uncertainty=item.explanation if item.status != "valid" else None,
                )
            )
    else:
        uncovered.append("Validated financial KPIs")

    disclosure_count = 0
    for analysis in qualitative:
        for observation in analysis.observations:
            if observation.validation_status not in {"verified", "ambiguous"}:
                continue
            disclosure_count += 1
            findings.append(
                IPOCrossSourceFinding(
                    topic=observation.category,
                    statement=observation.claim,
                    statement_type=(
                        "reported"
                        if observation.claim_type
                        in {"reported_fact", "management_statement"}
                        else "interpretation"
                        if observation.claim_type == "model_interpretation"
                        else "uncertain"
                    ),
                    evidence_references=(observation.source_id,),
                    confidence=(
                        f"{observation.confidence:.0%}"
                        if observation.confidence is not None
                        else "low"
                    ),
                    uncertainty=(
                        observation.evidence_quote
                        if observation.validation_status != "verified"
                        else None
                    ),
                )
            )
    if not disclosure_count:
        uncovered.append("Validated qualitative disclosures")

    compatible = [item for item in peers if item.compatibility == "compatible"]
    if compatible:
        for comparison in compatible:
            peer_refs = tuple(
                item.source_reference or comparison.peer.name
                for item in comparison.peer.provenance
            )
            multiples = ", ".join(
                f"{method}={value}"
                for method, value in comparison.multiples.items()
                if value is not None
            ) or "No comparable multiples"
            findings.append(
                IPOCrossSourceFinding(
                    topic="peer_comparison",
                    statement=f"{comparison.peer.name}: {multiples}.",
                    statement_type="reported",
                    evidence_references=peer_refs,
                    confidence="medium",
                    uncertainty="Peer comparison is not a forecast or investment recommendation.",
                )
            )
    else:
        uncovered.append("Compatible listed peers")

    available_scenarios = (
        tuple(
            item for item in scenarios.scenarios
            if item.fair_value_per_share is not None
        )
        if scenarios
        else ()
    )
    if available_scenarios:
        for item in available_scenarios:
            findings.append(
                IPOCrossSourceFinding(
                    topic=f"valuation_{item.name}",
                    statement=(
                        f"{item.name.title()} modeled fair value per share: "
                        f"{item.fair_value_per_share}; range "
                        f"{item.valuation_range_low}–{item.valuation_range_high}."
                    ),
                    statement_type="calculated",
                    evidence_references=item.evidence_references,
                    confidence=item.confidence,
                    uncertainty="Scenario outputs depend on the displayed methods and assumptions.",
                )
            )
    else:
        uncovered.append("Evidence-backed valuation scenarios")

    if premium and premium.estimates:
        for item in premium.estimates:
            findings.append(
                IPOCrossSourceFinding(
                    topic="estimated_ipo_premium",
                    statement=(
                        f"{item.scenario.title()} estimated premium versus "
                        f"{item.price_basis}: {item.premium_amount} "
                        f"{item.currency} ({item.premium_percentage}%). "
                        "This is not actual grey-market GMP."
                    ),
                    statement_type="calculated",
                    evidence_references=tuple(
                        reference
                        for scenario in available_scenarios
                        if scenario.name == item.scenario
                        for reference in scenario.evidence_references
                    ),
                    confidence="low",
                    uncertainty="Derived from modelled fair value and supplied issue price.",
                )
            )
    else:
        uncovered.append("Estimated IPO premium")

    if subscription and subscription.observations:
        for item in subscription.observations:
            multiple = (
                f"{item.subscription_multiple}x"
                if item.subscription_multiple is not None
                else "not reported"
            )
            findings.append(
                IPOCrossSourceFinding(
                    topic=f"subscription_{item.category}",
                    statement=(
                        f"{item.category.title()} subscription observation: "
                        f"{multiple} at "
                        f"{item.observed_at.isoformat()}."
                    ),
                    statement_type="reported",
                    evidence_references=(
                        item.provenance.source_reference
                        or item.provenance.source_url
                        or f"{item.exchange}:{item.category}",
                    ),
                    confidence=(
                        "medium" if item.validation_status == "verified" else "low"
                    ),
                    uncertainty=(
                        "Subscription figures are time-sensitive."
                        if item.subscription_multiple is not None
                        else "The source record did not include a validated multiple."
                    ),
                )
            )
        conflicts.extend(subscription.conflicts)
    else:
        uncovered.append("Official subscription observations")

    if market_environment and market_environment.bars:
        findings.append(
            IPOCrossSourceFinding(
                topic="market_environment",
                statement=(
                    f"{market_environment.instrument.ticker} benchmark history contains "
                    f"{len(market_environment.bars)} observations from "
                    f"{market_environment.provenance.actual_start_date} to "
                    f"{market_environment.provenance.actual_end_date}."
                ),
                statement_type="reported",
                evidence_references=(market_environment.provenance.ticker,),
                confidence="medium",
                uncertainty="Temporal association does not establish a causal relationship.",
            )
        )
    else:
        uncovered.append("Market environment context")

    if synthesis is not None:
        for finding in synthesis.findings:
            findings.append(
                IPOCrossSourceFinding(
                    topic=finding.category,
                    statement=finding.description,
                    statement_type=(
                        "uncertain"
                        if finding.validation_status != "verified"
                        else "reported"
                        if finding.relationship == "observation"
                        else "interpretation"
                    ),
                    evidence_references=finding.source_references,
                    confidence=finding.confidence,
                    uncertainty=finding.uncertainty or finding.confidence_reason,
                )
            )
            if finding.relationship in {"contradiction", "unresolved"}:
                conflicts.append(
                    f"{finding.title}: {finding.uncertainty or finding.relationship}."
                )
        conflicts.extend(synthesis.errors)

    conflicts = list(dict.fromkeys(conflicts))
    summary = (
        f"Integrated {len(findings)} evidence-backed IPO findings across available "
        f"sources; {len(uncovered)} topic(s) remain unavailable and "
        f"{len(conflicts)} conflict or normalization note(s) remain unresolved. "
        "No investment recommendation is generated."
    )
    return IPOCrossSourceSynthesis(
        findings=tuple(findings),
        unresolved_conflicts=tuple(conflicts),
        uncovered_topics=tuple(uncovered),
        summary=summary,
    )
