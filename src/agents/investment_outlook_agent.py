"""Deterministic scoring and evidence-checked narrative for investment outlooks."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import date
from typing import Mapping, Sequence

from models.investment_outlook import (
    DimensionClassification,
    InvestmentOutlookResult,
    OutlookClassification,
    OutlookCitation,
    OutlookDimension,
    OutlookDimensionScore,
    OutlookEvidenceContribution,
    OutlookNarrative,
    OutlookNarrativeClaim,
    OutlookRiskOpportunity,
    OutlookScoringConfig,
)
from models.llm import generate_structured_response
from models.synthesis import (
    SynthesisEvidenceReference,
    SynthesisFinding,
    SynthesisResult,
)


_DIMENSIONS: tuple[OutlookDimension, ...] = (
    "financial_health",
    "growth",
    "profitability",
    "management",
    "market_performance",
    "external_environment",
)
_FINANCIAL_HEALTH_TERMS = (
    "liquidity", "solvency", "leverage", "debt", "borrowings",
    "current ratio", "quick ratio", "cash ratio", "working capital",
    "capital adequacy", "gnpa", "nnpa", "npl", "non-performing",
    "interest coverage", "debt to equity", "debt to assets",
)
_PROFITABILITY_TERMS = (
    "profit", "loss", "margin", "ebit", "ebitda", "net income",
    "earnings", "return on assets", "return on equity", "roa", "roe",
)
_BAD_WHEN_INCREASING_TERMS = (
    "debt", "leverage", "gnpa", "nnpa", "npl", "non-performing",
    "drawdown", "volatility",
)
_BAD_WHEN_DECREASING_TERMS = (
    "liquidity", "cash", "capital adequacy", "interest coverage",
)
_POSITIVE_SENTIMENT = {"positive"}
_NEGATIVE_SENTIMENT = {"negative"}
_RISK_CATEGORIES = {"risk", "risks"}
_OPPORTUNITY_CATEGORIES = {"opportunity", "opportunities"}
_NUMBER = re.compile(r"(?<![\w.])[+-]?\d[\d,]*(?:\.\d+)?%?")
_UNSUPPORTED_LANGUAGE = re.compile(
    r"\b(?:caused|causes|cause|led to|resulted in|triggered|because of|"
    r"therefore|buy|sell|hold|recommend(?:ation)?|price target|target price|"
    r"outperform|underperform|investment advice)\b",
    re.IGNORECASE,
)
_STOP_WORDS = {
    "about", "after", "also", "and", "are", "as", "at", "be", "been",
    "both", "by", "can", "could", "did", "during", "for", "from", "has",
    "have", "in", "into", "is", "it", "its", "may", "might", "more",
    "not", "of", "on", "or", "over", "reported", "reports", "shows",
    "that", "the", "their", "there", "these", "this", "through", "to",
    "was", "were", "which", "while", "with", "would",
}

OUTLOOK_NARRATIVE_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "summary": {
            "type": "object",
            "properties": {
                "statement": {"type": "string"},
                "citations": {"$ref": "#/$defs/citations"},
            },
            "required": ["statement", "citations"],
        },
        "supporting_arguments": {"$ref": "#/$defs/claims"},
        "opposing_arguments": {"$ref": "#/$defs/claims"},
    },
    "required": ["summary", "supporting_arguments", "opposing_arguments"],
    "$defs": {
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "reference_id": {"type": "string"},
                    "quote": {"type": "string"},
                },
                "required": ["reference_id", "quote"],
            },
        },
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "statement": {"type": "string"},
                    "citations": {"$ref": "#/$defs/citations"},
                },
                "required": ["statement", "citations"],
            },
        },
    },
}


@dataclass(frozen=True)
class _Signal:
    dimension: OutlookDimension
    direction: int
    reference: SynthesisEvidenceReference
    rationale: str
    base_weight: float
    independence_key: str


def assess_investment_outlook(
    synthesis: SynthesisResult,
    config: OutlookScoringConfig | None = None,
) -> InvestmentOutlookResult:
    """Score only grounded directional evidence; optional LLM text cannot change scores."""
    settings = config or OutlookScoringConfig()
    references = {item.reference_id: item for item in synthesis.source_references}
    signals = _collect_signals(synthesis, references, settings)
    conflicts = _dimension_conflicts(synthesis.findings, references)
    dimension_scores = _score_dimensions(
        synthesis.analysis_date, signals, conflicts, settings
    )
    available = [item for item in dimension_scores if item.score is not None]
    effective_weights = _effective_dimension_weights(available, settings)
    overall_score = (
        sum(item.score * effective_weights[item.dimension] for item in available)
        if available
        else None
    )
    coverage = sum(item.coverage for item in dimension_scores) / len(_DIMENSIONS)
    confidence = _weighted_confidence(available, effective_weights)
    classification = _classify_overall(
        overall_score,
        confidence,
        available,
        conflicts,
        settings,
    )
    risks = _risk_opportunity_items(synthesis, references)
    narrative, narrative_status, narrative_warnings = _generate_narrative(
        synthesis, settings
    )
    warnings = list(synthesis.warnings)
    warnings.extend(narrative_warnings)
    if available and len(available) < settings.minimum_dimensions_for_directional_classification:
        warnings.append(
            "Directional classification is withheld because fewer than the configured "
            "minimum number of dimensions have scored evidence."
        )
    if len(available) == 1:
        warnings.append(
            "The sole available dimension receives the full normalized weight; "
            "the classification remains coverage-limited."
        )
    return InvestmentOutlookResult(
        company=synthesis.company,
        analysis_date=synthesis.analysis_date,
        overall_score=round(overall_score, 2) if overall_score is not None else None,
        classification=classification,
        confidence=round(confidence, 3),
        coverage=round(coverage, 3),
        dimensions=tuple(
            _with_effective_weight(item, effective_weights.get(item.dimension, 0.0))
            for item in dimension_scores
        ),
        risks_and_opportunities=risks,
        narrative=narrative,
        narrative_status=narrative_status,
        effective_dimension_weights=effective_weights,
        summary=_deterministic_summary(
            overall_score, classification, confidence, coverage, available
        ),
        methodology=(
            "Each available dimension is centered on 50 and moves toward 0 or 100 "
            "according to weighted, independent evidence signals, with a configurable "
            "neutral prior. Configured dimension weights are renormalized over available "
            "dimensions. Confidence and evidence coverage are reported separately. "
            "The score is an evidence summary, not a probability, return forecast, "
            "valuation, or investment recommendation."
        ),
        warnings=tuple(dict.fromkeys(warnings)),
    )


def _collect_signals(
    synthesis: SynthesisResult,
    references: Mapping[str, SynthesisEvidenceReference],
    config: OutlookScoringConfig,
) -> list[_Signal]:
    result: list[_Signal] = []
    for reference in synthesis.source_references:
        if _validation_weight(reference.validation_status, config) <= 0:
            continue
        result.extend(_reference_signals(reference))

    for finding in synthesis.findings:
        category = finding.category.casefold().strip()
        direction = -1 if category in _RISK_CATEGORIES else 1 if category in _OPPORTUNITY_CATEGORIES else 0
        if direction == 0 or finding.validation_status == "unverified":
            continue
        citations = (*finding.supporting_evidence, *finding.contextual_evidence)
        cited_references = {
            references[item.reference_id].reference_id: references[item.reference_id]
            for item in citations
            if item.reference_id in references
        }
        for reference in cited_references.values():
            for dimension in _dimensions_for_reference(reference):
                result.append(
                    _Signal(
                        dimension=dimension,
                        direction=direction,
                        reference=reference,
                        rationale=f"Synthesis categorized this cited evidence as a {category[:-1] if category.endswith('s') else category}.",
                        base_weight=config.source_reliability.get("finding", 0.65)
                        * _confidence_value(finding.confidence),
                        independence_key=reference.independence_key or reference.reference_id,
                    )
                )
    return result


def _reference_signals(reference: SynthesisEvidenceReference) -> list[_Signal]:
    if reference.engine == "financial":
        return _financial_signals(reference)
    if reference.engine == "qualitative":
        return _qualitative_signals(reference)
    if reference.engine == "market":
        return _market_signals(reference)
    if reference.engine == "news":
        return _news_signals(reference)
    return []


def _financial_signals(reference: SynthesisEvidenceReference) -> list[_Signal]:
    metric = _normalized_metric_name(reference)
    dimension: OutlookDimension | None = None
    direction = 0
    rationale = ""
    calculation_kind = str(reference.raw_metadata.get("calculation_kind", "")).casefold()

    if calculation_kind == "growth" or "growth" in metric:
        dimension = "growth"
        direction = _sign(reference.value)
        rationale = "Reported or calculated growth is scored by its reported direction."
    elif calculation_kind == "period_change":
        if _contains_any(metric, _PROFITABILITY_TERMS):
            dimension = "profitability"
            direction = _sign(reference.value)
            rationale = "A period change in a profitability measure is scored by its direction."
        elif _contains_any(metric, _FINANCIAL_HEALTH_TERMS):
            dimension = "financial_health"
            direction = _sign(reference.value)
            if _contains_any(metric, _BAD_WHEN_INCREASING_TERMS):
                direction *= -1
            elif _contains_any(metric, _BAD_WHEN_DECREASING_TERMS):
                direction = _sign(reference.value)
            rationale = "A period change in a health measure is oriented by its metric label."
    elif _contains_any(metric, _PROFITABILITY_TERMS):
        dimension = "profitability"
        if _contains_any(metric, ("profit", "loss", "net income", "earnings", "ebit", "ebitda")):
            direction = _sign(reference.value)
            rationale = "A reported profit/loss measure is scored by sign, not by an industry threshold."
    elif _contains_any(metric, _FINANCIAL_HEALTH_TERMS):
        dimension = "financial_health"
        if reference.value is not None and _sign(reference.value) < 0:
            direction = -1
            rationale = "A negative reported financial-health measure is a downside signal."

    if dimension is None or direction == 0:
        return []
    return [_signal(reference, dimension, direction, rationale)]


def _qualitative_signals(reference: SynthesisEvidenceReference) -> list[_Signal]:
    if reference.validation_status not in {"verified", "partially_verified"}:
        return []
    sentiment = str(reference.raw_metadata.get("sentiment", "")).casefold()
    category = reference.title.casefold().replace(" ", "_")
    if sentiment not in _POSITIVE_SENTIMENT | _NEGATIVE_SENTIMENT:
        return []
    direction = 1 if sentiment in _POSITIVE_SENTIMENT else -1
    rationale = "Validated qualitative sentiment is retained as a management/business-context signal."
    if category in _RISK_CATEGORIES:
        direction = -1
        rationale = "The source classifies this qualitative observation as a risk."
    elif category in _OPPORTUNITY_CATEGORIES:
        direction = 1
        rationale = "The source classifies this qualitative observation as an opportunity."
    return [_signal(reference, "management", direction, rationale)]


def _market_signals(reference: SynthesisEvidenceReference) -> list[_Signal]:
    metric = _normalized_metric_name(reference)
    numeric_direction = _sign(reference.value)
    if numeric_direction == 0:
        return []
    if "return" in metric:
        direction = numeric_direction
    elif "drawdown" in metric:
        direction = -1
    elif "volatility change" in metric:
        direction = -numeric_direction
    else:
        return []
    return [
        _signal(
            reference,
            "market_performance",
            direction,
            "Observed return/drawdown/volatility-change direction; temporal association is not causation.",
        )
    ]


def _news_signals(reference: SynthesisEvidenceReference) -> list[_Signal]:
    if reference.source_kind != "news_assessment":
        return []
    assessment = reference.raw_metadata.get("assessment")
    if not isinstance(assessment, Mapping):
        return []
    impact = assessment.get("potential_business_impact")
    if not isinstance(impact, str) or not impact.strip():
        return []
    category = (reference.news_category or "").casefold()
    if category not in {"industry", "macroeconomic"}:
        return []
    # News sentiment alone is not treated as an impact signal.
    direction = _impact_direction(impact)
    if not direction:
        return []
    return [
        _signal(
            reference,
            "external_environment",
            direction,
            "Direction is based on explicitly stated potential business impact, not article sentiment.",
        )
    ]


def _impact_direction(value: str) -> int:
    normalized = value.casefold()
    adverse = ("risk", "threat", "cost pressure", "cost increase", "disruption", "uncertain", "constraint")
    favorable = ("opportunity", "benefit", "cost reduction", "improve", "support", "tailwind")
    has_adverse = _contains_any(normalized, adverse)
    has_favorable = _contains_any(normalized, favorable)
    if has_adverse == has_favorable:
        return 0
    return -1 if has_adverse else 1


def _signal(
    reference: SynthesisEvidenceReference,
    dimension: OutlookDimension,
    direction: int,
    rationale: str,
) -> _Signal:
    return _Signal(
        dimension=dimension,
        direction=direction,
        reference=reference,
        rationale=rationale,
        base_weight=1.0,
        independence_key=reference.independence_key or reference.reference_id,
    )


def _score_dimensions(
    analysis_date: date,
    signals: Sequence[_Signal],
    conflicts: Mapping[OutlookDimension, int],
    config: OutlookScoringConfig,
) -> list[OutlookDimensionScore]:
    scores: list[OutlookDimensionScore] = []
    for dimension in _DIMENSIONS:
        candidates = [item for item in signals if item.dimension == dimension]
        grouped = _group_independent_signals(candidates, analysis_date, config)
        conflict_count = conflicts.get(dimension, 0)
        if not grouped:
            scores.append(
                OutlookDimensionScore(
                    dimension=dimension,
                    score=None,
                    classification="unavailable",
                    confidence=0.0,
                    coverage=0.0,
                    effective_weight=0.0,
                    independent_evidence_count=0,
                    unresolved_conflicts=conflict_count,
                    explanation="No validated directional evidence is available for this dimension.",
                )
            )
            continue

        total_weight = sum(weight for _, weight, _, _ in grouped)
        signed_weight = sum(direction * weight for direction, weight, _, _ in grouped)
        raw_score = 50 + 50 * signed_weight / (config.neutral_prior_weight + total_weight)
        score = 50 + (raw_score - 50) / (
            1 + config.contradiction_dampening * conflict_count
        )
        score = max(0.0, min(100.0, score))
        confidence = sum(
            item_confidence * weight
            for _, weight, item_confidence, _ in grouped
        ) / total_weight
        if conflict_count:
            confidence /= 1 + config.contradiction_dampening * conflict_count
        coverage = min(len(grouped) / config.evidence_coverage_target, 1.0)
        scores.append(
            OutlookDimensionScore(
                dimension=dimension,
                score=round(score, 2),
                classification=_classify_dimension(score, conflict_count, config),
                confidence=round(confidence, 3),
                coverage=round(coverage, 3),
                effective_weight=0.0,
                independent_evidence_count=len(grouped),
                unresolved_conflicts=conflict_count,
                contributions=tuple(
                    OutlookEvidenceContribution(
                        reference_id=signal.reference.reference_id,
                        direction="supporting" if direction > 0 else "opposing",
                        rationale=signal.rationale,
                        weight=round(weight, 4),
                        independence_key=signal.independence_key,
                    )
                    for direction, weight, _, signal in grouped
                ),
                explanation=(
                    f"Centered at 50 with a neutral prior of {config.neutral_prior_weight:g}; "
                    f"weighted evidence moved the score to {score:.2f}."
                ),
            )
        )
    return scores


def _group_independent_signals(
    signals: Sequence[_Signal],
    analysis_date: date,
    config: OutlookScoringConfig,
) -> list[tuple[int, float, float, _Signal]]:
    grouped: dict[str, list[tuple[int, float, float, _Signal]]] = {}
    for signal in signals:
        validation = _validation_weight(signal.reference.validation_status, config)
        if validation <= 0:
            continue
        confidence = _confidence_value(signal.reference.confidence)
        if signal.reference.engine == "financial" and signal.reference.confidence is None:
            confidence = 1.0 if signal.reference.validation_status == "verified" else 0.65
        source_weight = config.source_reliability.get(signal.reference.engine, 0.5)
        materiality = config.materiality_weights.get(
            (signal.reference.materiality or "unknown").casefold(), 0.35
        )
        recency = _recency_weight(signal.reference.observation_date, analysis_date, config)
        weight = (
            signal.base_weight
            * validation
            * source_weight
            * confidence
            * materiality
            * recency
        )
        if weight <= 0:
            continue
        grouped.setdefault(signal.independence_key, []).append(
            (signal.direction, weight, confidence * validation, signal)
        )

    result: list[tuple[int, float, float, _Signal]] = []
    for entries in grouped.values():
        total = sum(item[1] for item in entries)
        direction_value = sum(item[0] * item[1] for item in entries) / total
        if math.isclose(direction_value, 0.0, abs_tol=1e-9):
            continue
        direction = 1 if direction_value > 0 else -1
        representative = max(entries, key=lambda item: item[1])[3]
        combined_confidence = sum(item[2] * item[1] for item in entries) / total
        result.append((direction, max(item[1] for item in entries), combined_confidence, representative))
    return result


def _dimension_conflicts(
    findings: Sequence[SynthesisFinding],
    references: Mapping[str, SynthesisEvidenceReference],
) -> dict[OutlookDimension, int]:
    result = {dimension: 0 for dimension in _DIMENSIONS}
    for finding in findings:
        has_both_sides = bool(finding.supporting_evidence and finding.contradicting_evidence)
        is_explicit_conflict = finding.relationship == "contradiction" or (
            finding.relationship == "unresolved" and has_both_sides
        )
        if not is_explicit_conflict:
            continue
        cited_ids = {
            citation.reference_id
            for citation in (
                *finding.supporting_evidence,
                *finding.contradicting_evidence,
            )
        }
        affected_dimensions: set[OutlookDimension] = set()
        for reference_id in cited_ids:
            reference = references.get(reference_id)
            if reference:
                affected_dimensions.update(_dimensions_for_reference(reference))
        for dimension in affected_dimensions:
            result[dimension] += 1
    return result


def _dimensions_for_reference(reference: SynthesisEvidenceReference) -> tuple[OutlookDimension, ...]:
    if reference.engine == "financial":
        metric = _normalized_metric_name(reference)
        kind = str(reference.raw_metadata.get("calculation_kind", "")).casefold()
        if kind == "growth" or "growth" in metric:
            return ("growth",)
        if _contains_any(metric, _PROFITABILITY_TERMS):
            return ("profitability",)
        if _contains_any(metric, _FINANCIAL_HEALTH_TERMS):
            return ("financial_health",)
        return ()
    if reference.engine == "qualitative":
        return ("management",)
    if reference.engine == "market":
        return ("market_performance",)
    if reference.engine == "news" and reference.news_category in {"industry", "macroeconomic"}:
        return ("external_environment",)
    return ()


def _effective_dimension_weights(
    available: Sequence[OutlookDimensionScore],
    config: OutlookScoringConfig,
) -> dict[OutlookDimension, float]:
    total = sum(config.dimension_weights[item.dimension] for item in available)
    if total <= 0:
        return {}
    return {
        item.dimension: config.dimension_weights[item.dimension] / total
        for item in available
    }


def _weighted_confidence(
    available: Sequence[OutlookDimensionScore],
    weights: Mapping[OutlookDimension, float],
) -> float:
    if not available:
        return 0.0
    return sum(
        item.confidence * weights.get(item.dimension, 0.0) for item in available
    )


def _classify_overall(
    score: float | None,
    confidence: float,
    available: Sequence[OutlookDimensionScore],
    conflicts: Mapping[OutlookDimension, int],
    config: OutlookScoringConfig,
) -> OutlookClassification:
    if score is None:
        return "insufficient_evidence"
    available_scores = [item.score for item in available if item.score is not None]
    if (
        any(value >= config.bullish_threshold for value in available_scores)
        and any(value <= config.bearish_threshold for value in available_scores)
    ):
        return "mixed"
    if sum(conflicts.values()) > 0:
        return "mixed"
    if len(available) < config.minimum_dimensions_for_directional_classification:
        return "neutral"
    if confidence < config.minimum_confidence_for_directional_classification:
        return "neutral"
    if score >= config.bullish_threshold:
        return "bullish"
    if score <= config.bearish_threshold:
        return "bearish"
    return "neutral"


def _classify_dimension(
    score: float,
    conflicts: int,
    config: OutlookScoringConfig,
) -> DimensionClassification:
    if conflicts:
        return "mixed"
    if score >= config.bullish_threshold:
        return "favorable"
    if score <= config.bearish_threshold:
        return "unfavorable"
    return "neutral"


def _risk_opportunity_items(
    synthesis: SynthesisResult,
    references: Mapping[str, SynthesisEvidenceReference],
) -> tuple[OutlookRiskOpportunity, ...]:
    items: dict[str, OutlookRiskOpportunity] = {}
    for finding in synthesis.findings:
        category = finding.category.casefold().strip()
        if category not in _RISK_CATEGORIES | _OPPORTUNITY_CATEGORIES:
            continue
        kind = "risk" if category in _RISK_CATEGORIES else "opportunity"
        citations = _finding_citations(finding, references)
        if not citations:
            continue
        items.setdefault(
            finding.finding_id,
            OutlookRiskOpportunity(
                item_id=finding.finding_id,
                kind=kind,
                category=finding.category,
                description=finding.description,
                potential_impact=finding.why_it_matters or None,
                claim_type="synthesis_interpretation",
                is_interpretation=True,
                confidence=_confidence_value_from_label(finding.confidence),
                materiality=finding.materiality,
                validation_status=finding.validation_status,
                uncertainty=finding.uncertainty,
                citations=citations,
            ),
        )

    for reference in synthesis.source_references:
        category = reference.title.casefold().replace(" ", "_")
        if reference.engine == "qualitative" and category in _RISK_CATEGORIES | _OPPORTUNITY_CATEGORIES:
            kind = "risk" if category in _RISK_CATEGORIES else "opportunity"
            items.setdefault(
                reference.reference_id,
                OutlookRiskOpportunity(
                    item_id=reference.reference_id,
                    kind=kind,
                    category=category,
                    description=reference.description,
                    potential_impact=None,
                    claim_type=_optional_text(reference.raw_metadata.get("claim_type")),
                    is_interpretation=reference.raw_metadata.get("claim_type") == "model_interpretation",
                    confidence=reference.confidence,
                    materiality=reference.materiality or "unknown",
                    validation_status=reference.validation_status,
                    uncertainty=None,
                    citations=(OutlookCitation(reference.reference_id, reference.evidence_text),),
                ),
            )
        elif reference.engine == "news" and reference.source_kind == "news_assessment":
            assessment = reference.raw_metadata.get("assessment")
            if not isinstance(assessment, Mapping):
                continue
            impact = assessment.get("potential_business_impact")
            if not isinstance(impact, str) or not impact.strip():
                continue
            direction = _impact_direction(impact)
            if not direction:
                continue
            kind = "risk" if direction < 0 else "opportunity"
            citation_ids = (reference.reference_id, *reference.related_reference_ids)
            citations = tuple(
                OutlookCitation(ref_id, references[ref_id].evidence_text)
                for ref_id in citation_ids
                if ref_id in references and references[ref_id].evidence_text
            )
            if citations:
                items.setdefault(
                    reference.reference_id,
                    OutlookRiskOpportunity(
                        item_id=reference.reference_id,
                        kind=kind,
                        category=reference.news_category or "news",
                        description=impact,
                        potential_impact=impact,
                        claim_type="news_model_interpretation",
                        is_interpretation=True,
                        confidence=reference.confidence,
                        materiality=reference.materiality or "unknown",
                        validation_status=reference.validation_status,
                        uncertainty=_optional_text(assessment.get("uncertainty")),
                        citations=citations,
                    ),
                )
    return tuple(items.values())


def _finding_citations(
    finding: SynthesisFinding,
    references: Mapping[str, SynthesisEvidenceReference],
) -> tuple[OutlookCitation, ...]:
    citations: list[OutlookCitation] = []
    for citation in (
        *finding.supporting_evidence,
        *finding.contradicting_evidence,
        *finding.contextual_evidence,
    ):
        reference = references.get(citation.reference_id)
        if reference and citation.quote:
            citations.append(OutlookCitation(citation.reference_id, citation.quote))
    return tuple(dict.fromkeys(citations))


def _generate_narrative(
    synthesis: SynthesisResult,
    config: OutlookScoringConfig,
) -> tuple[OutlookNarrative | None, str, tuple[str, ...]]:
    if not config.generate_narrative:
        return None, "not_requested", ()
    references = [
        item for item in synthesis.source_references
        if item.validation_status in {"verified", "partially_verified"}
        and (item.evidence_text or item.description)
    ][: config.max_narrative_references]
    if not references:
        return None, "unavailable", ("Narrative was not generated because no validated evidence excerpts were available.",)
    context = [
        {
            "reference_id": item.reference_id,
            "engine": item.engine,
            "title": item.title[:160],
            "description": item.description[:config.max_narrative_excerpt_chars],
            "evidence": (item.evidence_text or item.description)[:config.max_narrative_excerpt_chars],
            "period": item.period,
            "value": item.value_text,
        }
        for item in references
    ]
    prompt = (
        "Write a concise evidence-grounded outlook narrative from these source records. "
        "Do not create or alter scores, classifications, forecasts, causal claims, "
        "or investment recommendations. The numeric assessment is computed separately. "
        "Return a summary and supporting/opposing arguments. Every statement must cite "
        "one or more exact quotes from supplied records. Do not add numeric facts absent "
        "from those records. If evidence is limited, state uncertainty. "
        "Evidence records:\n"
        + json.dumps(context, ensure_ascii=True)
    )
    try:
        raw = generate_structured_response(prompt, OUTLOOK_NARRATIVE_SCHEMA)
    except Exception as exc:
        return None, "unavailable", (
            f"Local narrative generation failed; deterministic scores are retained ({type(exc).__name__}: {exc}).",
        )
    try:
        payload = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return None, "rejected", ("Local narrative response was not valid JSON.",)
    if not isinstance(payload, Mapping):
        return None, "rejected", ("Local narrative response was not a JSON object.",)
    reference_map = {item.reference_id: item for item in references}
    warnings: list[str] = []
    summary = _parse_narrative_claim(payload.get("summary"), reference_map)
    if summary is None:
        warnings.append("Narrative summary was rejected because its evidence was missing or unsupported.")
    supporting = _parse_narrative_claims(payload.get("supporting_arguments"), reference_map)
    opposing = _parse_narrative_claims(payload.get("opposing_arguments"), reference_map)
    if len(supporting) != len(payload.get("supporting_arguments", ()) if isinstance(payload.get("supporting_arguments"), list) else ()):
        warnings.append("One or more unsupported supporting arguments were rejected.")
    if len(opposing) != len(payload.get("opposing_arguments", ()) if isinstance(payload.get("opposing_arguments"), list) else ()):
        warnings.append("One or more unsupported opposing arguments were rejected.")
    if summary is None and not supporting and not opposing:
        return None, "rejected", tuple(warnings or ["Narrative contained no verifiable claims."])
    return OutlookNarrative(summary, supporting, opposing), "generated", tuple(warnings)


def _parse_narrative_claims(
    value: object,
    references: Mapping[str, SynthesisEvidenceReference],
) -> tuple[OutlookNarrativeClaim, ...]:
    if not isinstance(value, list):
        return ()
    claims = (_parse_narrative_claim(item, references) for item in value)
    return tuple(item for item in claims if item is not None)


def _parse_narrative_claim(
    value: object,
    references: Mapping[str, SynthesisEvidenceReference],
) -> OutlookNarrativeClaim | None:
    if not isinstance(value, Mapping):
        return None
    statement = value.get("statement")
    raw_citations = value.get("citations")
    if not isinstance(statement, str) or not statement.strip() or not isinstance(raw_citations, list):
        return None
    if _UNSUPPORTED_LANGUAGE.search(statement):
        return None
    citations: list[OutlookCitation] = []
    evidence_corpus: list[str] = []
    for raw in raw_citations:
        if not isinstance(raw, Mapping):
            return None
        reference_id, quote = raw.get("reference_id"), raw.get("quote")
        reference = references.get(reference_id) if isinstance(reference_id, str) else None
        if reference is None or not isinstance(quote, str) or not quote.strip():
            return None
        source_parts = tuple(
            part for part in (
                reference.evidence_text,
                reference.description,
                reference.title,
                reference.value_text or "",
                reference.period or "",
            ) if part
        )
        if not any(quote in part for part in source_parts):
            return None
        citations.append(OutlookCitation(reference_id, quote))
        evidence_corpus.append(" ".join(source_parts))
    if not citations or not _has_lexical_support(statement, " ".join(evidence_corpus)):
        return None
    if _numeric_tokens(statement) - _numeric_tokens(" ".join(evidence_corpus)):
        return None
    return OutlookNarrativeClaim(statement.strip(), tuple(citations))


def _has_lexical_support(statement: str, evidence: str) -> bool:
    statement_terms = _content_terms(statement)
    evidence_terms = _content_terms(evidence)
    return not statement_terms or bool(statement_terms & evidence_terms)


def _content_terms(value: str) -> set[str]:
    return {
        token for token in re.findall(r"[a-zA-Z]{4,}", value.casefold())
        if token not in _STOP_WORDS
    }


def _numeric_tokens(value: str) -> set[str]:
    return {match.replace(",", "").rstrip("%") for match in _NUMBER.findall(value)}


def _normalized_metric_name(reference: SynthesisEvidenceReference) -> str:
    return " ".join(
        (reference.metric_key or reference.title or "").casefold().replace("_", " ").split()
    )


def _contains_any(value: str, terms: Sequence[str]) -> bool:
    return any(term in value for term in terms)


def _sign(value: object) -> int:
    try:
        numeric = float(value)  # Decimal and primitive numeric values are supported.
    except (TypeError, ValueError, OverflowError):
        return 0
    if not math.isfinite(numeric):
        return 0
    return 1 if numeric > 0 else -1 if numeric < 0 else 0


def _validation_weight(
    status: str,
    config: OutlookScoringConfig,
) -> float:
    return config.validation_weights.get(status, 0.0)


def _confidence_value(value: object) -> float:
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return max(0.0, min(1.0, float(value)))
    return 0.65


def _confidence_value_from_label(value: str) -> float:
    return {"high": 0.85, "medium": 0.65, "low": 0.4, "unknown": 0.3}.get(value, 0.3)


def _recency_weight(
    observation_date: date | None,
    analysis_date: date,
    config: OutlookScoringConfig,
) -> float:
    if observation_date is None:
        return 1.0
    age = max(0, (analysis_date - observation_date).days)
    for index, boundary in enumerate(config.recency_buckets_days):
        if age <= boundary:
            return config.recency_weights[index]
    return config.recency_weights[-1]


def _optional_text(value: object) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _with_effective_weight(
    item: OutlookDimensionScore,
    weight: float,
) -> OutlookDimensionScore:
    from dataclasses import replace

    return replace(item, effective_weight=round(weight, 4))


def _deterministic_summary(
    score: float | None,
    classification: str,
    confidence: float,
    coverage: float,
    available: Sequence[OutlookDimensionScore],
) -> str:
    if score is None:
        return "No validated directional evidence was available to calculate an outlook score."
    return (
        f"Evidence score {score:.2f}/100 is classified as {classification}; "
        f"{len(available)} of {len(_DIMENSIONS)} dimensions have directional evidence "
        f"(coverage {coverage:.0%}, confidence {confidence:.0%}). "
        "This is not a return forecast or investment recommendation."
    )


def investment_outlook(
    synthesis: SynthesisResult,
    config: OutlookScoringConfig | None = None,
) -> InvestmentOutlookResult:
    """Compatibility-friendly public alias for :func:`assess_investment_outlook`."""
    return assess_investment_outlook(synthesis, config)
