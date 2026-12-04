"""Evidence-grounded synthesis across financial, qualitative, market, and news inputs."""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import replace
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Mapping, Sequence, TypeGuard

from models.financial import FinancialObservation, NormalizedObservation
from models.llm import generate_structured_response
from models.market import (
    EarningsEvent,
    MarketDataProvenance,
    MarketMetricResult,
)
from models.news import NewsArticle, NewsAssessment, NewsEventAssociation
from agents.news_intelligence import associate_news_with_events
from models.synthesis import (
    EngineCoverage,
    MissingInformation,
    SynthesisCitation,
    SynthesisCompany,
    SynthesisConfidence,
    SynthesisDataQuality,
    SynthesisEngine,
    SynthesisEvidenceReference,
    SynthesisFinding,
    SynthesisInput,
    SynthesisMateriality,
    SynthesisRelation,
    SynthesisResult,
)


_ENGINES: tuple[SynthesisEngine, ...] = ("financial", "qualitative", "market", "news")
_MAX_EVIDENCE_PER_BATCH = 8
_MAX_EXCERPT_CHARS = 1000
_MAX_BATCHES = 12
_MAX_PROPOSALS = 8
_NUMBER = re.compile(r"(?<![\w.])[+-]?\d[\d,]*(?:\.\d+)?%?")
_CAUSAL = re.compile(
    r"\b(?:caused|causes|cause|led to|resulted in|triggered|drove|"
    r"driven by|because of|due to|as a result of|as a consequence|"
    r"contributed to|in response to|therefore|causal(?:ly)?)\b",
    re.IGNORECASE,
)
_INVESTMENT_LANGUAGE = re.compile(
    r"\b(?:buy|sell|hold|recommend(?:ation)?|price target|target price|"
    r"outperform|underperform|investment advice)\b",
    re.IGNORECASE,
)
_GENERAL_WORDS = {
    "about", "after", "also", "appears", "both", "could", "data", "different",
    "during", "each", "evidence", "from", "have", "into", "management", "may",
    "more", "most", "only", "other", "relationship", "report", "reported",
    "reports", "same", "should", "shows", "source", "sources", "suggests",
    "than", "that", "their", "there", "these", "this", "those", "while",
    "with", "would",
}

SYNTHESIS_RESPONSE_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "description": {"type": "string"},
                    "category": {"type": "string"},
                    "relationship": {
                        "type": "string",
                        "enum": ["agreement", "contradiction", "complementary", "unresolved"],
                    },
                    **{
                        name: {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "reference_id": {"type": "string"},
                                    "quote": {"type": "string"},
                                },
                                "required": ["reference_id", "quote"],
                            },
                        }
                        for name in (
                            "supporting_evidence",
                            "contradicting_evidence",
                            "contextual_evidence",
                        )
                    },
                    "confidence": {
                        "type": "string",
                        "enum": ["high", "medium", "low", "unknown"],
                    },
                    "confidence_reason": {"type": "string"},
                    "materiality": {
                        "type": "string",
                        "enum": ["high", "medium", "low", "unknown"],
                    },
                    "materiality_reason": {"type": "string"},
                    "uncertainty": {"type": ["string", "null"]},
                    "why_it_matters": {"type": "string"},
                },
                "required": [
                    "title", "description", "category", "relationship",
                    "supporting_evidence", "contradicting_evidence",
                    "contextual_evidence", "confidence", "confidence_reason",
                    "materiality", "materiality_reason", "uncertainty",
                    "why_it_matters",
                ],
            },
        }
    },
    "required": ["findings"],
}


def _stable_id(prefix: str, *parts: object) -> str:
    payload = json.dumps([str(item) for item in parts], separators=(",", ":"))
    return f"{prefix}:{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:20]}"


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    result = " ".join(value.casefold().split())
    return result or None


def _decimal(value: Decimal | float | int | None) -> Decimal | None:
    if value is None:
        return None
    try:
        number = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return number if number.is_finite() else None


def _value_text(value: Decimal | float | int | None) -> str | None:
    if isinstance(value, Decimal):
        return format(value, "f")
    return str(value) if value is not None else None


def _is_mapping(value: object) -> TypeGuard[Mapping[str, object]]:
    return isinstance(value, Mapping)


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _identity_matches(
    source_id: str | None,
    source_name: str | None,
    source_ticker: str | None,
    company: SynthesisCompany,
) -> bool:
    if source_id and company.identifier:
        return source_id.casefold() == company.identifier.casefold()
    if source_ticker and company.ticker:
        base = source_ticker.upper().removesuffix(".NS").removesuffix(".BO")
        target = company.ticker.upper().removesuffix(".NS").removesuffix(".BO")
        if base != target:
            return False
    if source_name:
        accepted = {company.name, *company.aliases}
        if source_name.casefold().strip() not in {
            item.casefold().strip() for item in accepted
        }:
            return False
    return True


def _article_matches_company(article: NewsArticle, company: SynthesisCompany) -> bool:
    if not _identity_matches(
        article.company_identifier, None, article.related_ticker, company
    ):
        return False
    if article.company_identifier and company.identifier:
        return article.company_identifier.casefold() == company.identifier.casefold()
    if article.related_ticker and company.ticker:
        return _ticker_base(article.related_ticker) == _ticker_base(company.ticker)
    known_names = {
        item.casefold().strip()
        for item in (company.name, *company.aliases)
        if item.strip()
    }
    article_names = {
        item.casefold().strip()
        for item in (*article.matched_entities, *article.related_entities)
        if item.strip()
    }
    return bool(known_names.intersection(article_names))


def _financial_signature(observation: FinancialObservation) -> tuple[str, ...]:
    return (
        observation.source_document_id,
        repr(observation.source_location),
        _clean(observation.metric_name) or "",
        _clean(observation.reporting_period) or "",
        _clean(observation.original_value) or "",
        _clean(observation.evidence) or "",
    )


def _period_identity(item: NormalizedObservation) -> str | None:
    period = item.period
    if period.period_type == "unknown" or period.status == "unresolved":
        return None
    fields = (
        period.period_type,
        period.basis,
        period.year,
        period.quarter,
        period.half,
        period.month,
        period.period_start,
        period.period_end,
        period.cumulative,
    )
    if not any(value is not None for value in fields[1:]):
        return None
    return json.dumps([str(value) if value is not None else None for value in fields])


def _financial_scope(
    normalized: NormalizedObservation | None,
    observation: FinancialObservation,
) -> tuple[str | None, str | None]:
    if normalized is not None and normalized.scope_type != "unknown":
        label = normalized.scope_label or normalized.scope_type
        return label, _clean(f"{normalized.scope_type}:{label}")
    parts = tuple(
        value.strip()
        for value in (
            observation.statement_type,
            observation.segment,
            observation.context,
        )
        if value and value.strip()
    )
    scope = " | ".join(parts) or None
    return scope, _clean(scope)


def _financial_reference(
    normalized: NormalizedObservation | None,
    observation: FinancialObservation,
) -> SynthesisEvidenceReference:
    signature = _financial_signature(observation)
    reference_id = _stable_id("financial", *signature)
    period = (
        normalized.period.original_text
        if normalized and normalized.period.original_text
        else observation.reporting_period
    )
    scope, scope_identity = _financial_scope(normalized, observation)
    value = observation.value
    unit = normalized.normalized_unit if normalized and normalized.normalized_unit else observation.unit
    if observation.validation_status == "verified":
        status = (
            "verified"
            if normalized is None
            or (
                normalized.validation_status in {"valid", "warning"}
                and normalized.duplicate_status
                in {"unique", "exact_duplicate"}
            )
            else "partially_verified"
        )
    else:
        status = "unverified"
    aliases = [
        "finobs:" + hashlib.sha256("|".join(signature).encode()).hexdigest()[:20]
    ]
    if normalized:
        aliases.append(normalized.reference_id)
    original_value = observation.original_value or _value_text(value)
    return SynthesisEvidenceReference(
        reference_id=reference_id,
        engine="financial",
        source_kind="financial_observation",
        source_reference=observation.source_document_id,
        title=observation.original_label,
        description=(
            f"{observation.original_label}: {original_value or 'value unavailable'}"
            f"{f' {observation.unit}' if observation.unit else ''}"
            f"{f' ({period})' if period else ''}"
        ),
        evidence_text=observation.evidence or "",
        source_document_id=observation.source_document_id,
        source_document_name=observation.source_document_name,
        source_location=observation.source_location,
        period=period,
        period_identity=(
            _period_identity(normalized) if normalized else _clean(period)
        ),
        scope=scope,
        scope_identity=scope_identity,
        metric_key=_clean(observation.metric_name),
        value=value,
        normalized_value=(
            normalized.normalized_value
            if normalized is not None
            else None
        ),
        value_text=original_value,
        unit=unit,
        original_unit=observation.unit,
        currency=normalized.currency if normalized and normalized.currency else observation.currency,
        validation_status=status,
        independence_key=f"document:{observation.source_document_id}",
        aliases=tuple(aliases),
        warnings=normalized.issues if normalized else (),
        value_origin=observation.value_origin,
        raw_metadata={
            "metric_name": observation.metric_name,
            "context": observation.context,
            "statement_type": observation.statement_type,
            "segment": observation.segment,
            "ambiguity": observation.ambiguity,
            "reported_validation_status": observation.validation_status,
            "normalized_validation_status": (
                normalized.validation_status if normalized else None
            ),
            "duplicate_status": (
                normalized.duplicate_status if normalized else None
            ),
        },
    )


def _financial_references(
    source: SynthesisInput,
) -> tuple[list[SynthesisEvidenceReference], dict[str, str], list[MissingInformation], list[str]]:
    normalized_by_signature: dict[tuple[str, ...], NormalizedObservation] = {}
    warnings: list[str] = []
    for result in source.financial_normalizations:
        for item in result.observations:
            normalized_by_signature.setdefault(_financial_signature(item.original), item)
        for issue in result.issues:
            if issue.status in {"invalid", "unresolved"}:
                warnings.append(f"Financial normalization {issue.reference_id}: {issue.message}")
    for result in source.financial_analyses:
        for metric in result.derived_metrics:
            for item in metric.input_observations:
                normalized_by_signature.setdefault(_financial_signature(item.original), item)

    observations: dict[tuple[str, ...], FinancialObservation] = {}
    for result in source.financial_extractions:
        for observation in result.observations:
            observations.setdefault(_financial_signature(observation), observation)
    for normalized in normalized_by_signature.values():
        observations.setdefault(_financial_signature(normalized.original), normalized.original)

    references: list[SynthesisEvidenceReference] = []
    alias_map: dict[str, str] = {}
    gaps: list[MissingInformation] = []
    by_signature: dict[tuple[str, ...], SynthesisEvidenceReference] = {}
    for signature, observation in observations.items():
        ref = _financial_reference(normalized_by_signature.get(signature), observation)
        references.append(ref)
        by_signature[signature] = ref
        for alias in ref.aliases:
            alias_map[alias] = ref.reference_id
        if observation.value_origin == "missing" or observation.validation_status == "missing":
            gaps.append(
                MissingInformation(
                    gap_id=_stable_id("gap", ref.reference_id, "missing-value"),
                    title=f"Value not reported: {observation.original_label}",
                    description="The source records this metric as missing; it is not treated as zero.",
                    category="financial_data_gap",
                    importance="unknown",
                    source_references=(ref.reference_id,),
                    reporting_period=ref.period,
                )
            )
        elif observation.validation_status != "verified":
            gaps.append(
                MissingInformation(
                    gap_id=_stable_id("gap", ref.reference_id, "unverified"),
                    title=f"Financial value needs verification: {observation.original_label}",
                    description=observation.ambiguity or "The reported value did not pass source validation.",
                    category="evidence_quality",
                    importance="unknown",
                    source_references=(ref.reference_id,),
                    reporting_period=ref.period,
                )
            )

    for result in source.financial_analyses:
        for metric in result.derived_metrics:
            input_ids = tuple(
                by_signature[_financial_signature(item.original)].reference_id
                for item in metric.input_observations
                if _financial_signature(item.original) in by_signature
            )
            ref_id = _stable_id(
                "derived-financial", metric.metric_name, metric.reporting_period,
                metric.reporting_scope, metric.formula, *input_ids,
            )
            input_refs = [
                next(ref for ref in references if ref.reference_id == item_id)
                for item_id in input_ids
            ]
            status = (
                "verified"
                if metric.status == "valid"
                and all(ref.validation_status == "verified" for ref in input_refs)
                else "partially_verified"
            )
            references.append(
                SynthesisEvidenceReference(
                    reference_id=ref_id,
                    engine="financial",
                    source_kind="derived_financial_metric",
                    source_reference=ref_id,
                    title=metric.metric_name,
                    description=(
                        f"{metric.metric_name}: {_value_text(metric.value) or 'unresolved'} "
                        f"{metric.unit} ({metric.reporting_period or 'period unknown'})"
                    ),
                    evidence_text=(
                        f"Formula: {metric.formula}\nExplanation: {metric.explanation}"
                    ),
                    period=metric.reporting_period,
                    period_identity=_clean(metric.reporting_period),
                    scope=metric.reporting_scope,
                    scope_identity=_clean(metric.reporting_scope),
                    metric_key=_clean(metric.metric_name),
                    value=metric.value,
                    value_text=_value_text(metric.value),
                    unit=metric.unit,
                    currency=metric.currency,
                    validation_status=status,
                    independence_key=f"derived:{ref_id}",
                    aliases=(ref_id,),
                    related_reference_ids=input_ids,
                    warnings=metric.warnings,
                    raw_metadata={
                        "calculation_kind": metric.calculation_kind,
                        "comparison_type": metric.comparison_type,
                        "formula": metric.formula,
                        "explanation": metric.explanation,
                    },
                )
            )
            alias_map[ref_id] = ref_id
        for issue in result.issues:
            gaps.append(
                MissingInformation(
                    gap_id=_stable_id("gap", issue.metric_name, issue.reason),
                    title=f"Calculation unresolved: {issue.metric_name}",
                    description=issue.reason,
                    category="calculation_limit",
                    importance="unknown",
                    source_references=tuple(
                        by_signature[_financial_signature(item.original)].reference_id
                        for item in issue.input_observations
                        if _financial_signature(item.original) in by_signature
                    ),
                )
            )
    return references, alias_map, gaps, warnings


def _qualitative_references(
    source: SynthesisInput,
    financial_aliases: Mapping[str, str],
) -> tuple[list[SynthesisEvidenceReference], list[MissingInformation], list[str]]:
    references: list[SynthesisEvidenceReference] = []
    gaps: list[MissingInformation] = []
    warnings: list[str] = []
    for result in source.qualitative_analyses:
        metadata = result.metadata
        if not _identity_matches(
            metadata.company_identifier, metadata.company_name, metadata.ticker, source.company
        ):
            warnings.append(
                f"Qualitative document {metadata.document_id} did not match the selected company and was excluded."
            )
            continue
        for item in result.observations:
            related = tuple(
                dict.fromkeys(
                    financial_aliases[ref]
                    for ref in item.related_financial_observation_ids
                    if ref in financial_aliases
                )
            )
            if set(item.related_financial_observation_ids) - set(financial_aliases):
                warnings.append(
                    f"Qualitative observation {item.observation_id} references financial observations that were not supplied."
                )
            status = (
                "verified"
                if item.validation_status == "verified"
                and item.duplicate_status == "unique"
                else "unverified"
            )
            ref = SynthesisEvidenceReference(
                reference_id=_stable_id("qualitative", item.document_id, item.observation_id),
                engine="qualitative",
                source_kind="qualitative_observation",
                source_reference=item.observation_id,
                title=item.category.replace("_", " ").title(),
                description=item.claim,
                evidence_text=item.evidence_quote,
                source_document_id=item.document_id,
                source_document_name=metadata.original_filename,
                source_location=item.source_location,
                period=item.reporting_period or metadata.reporting_period,
                period_identity=_clean(item.reporting_period or metadata.reporting_period),
                scope=metadata.scope,
                scope_identity=_clean(metadata.scope),
                validation_status=status,
                confidence=item.confidence,
                materiality=item.materiality,
                independence_key=f"document:{item.document_id}",
                aliases=(item.observation_id, item.source_id),
                related_reference_ids=related,
                warnings=item.warnings,
                company_identifier=item.company_identifier or metadata.company_identifier,
                related_entities=(metadata.company_name,) if metadata.company_name else (),
                raw_metadata={
                    "claim_type": item.claim_type,
                    "sentiment": item.sentiment,
                    "duplicate_status": item.duplicate_status,
                    "speaker": item.speaker,
                },
            )
            references.append(ref)
            if status != "verified":
                gaps.append(
                    MissingInformation(
                        gap_id=_stable_id("gap", ref.reference_id, "qualitative"),
                        title=f"Qualitative claim is unverified: {ref.title}",
                        description=(
                            f"Claim validation status: {item.validation_status}; "
                            f"duplicate status: {item.duplicate_status}."
                        ),
                        category="evidence_quality",
                        importance="unknown",
                        source_references=(ref.reference_id,),
                        reporting_period=ref.period,
                    )
                )
    known_company_ids = {
        item.casefold().strip()
        for item in (
            source.company.identifier,
            source.company.ticker,
            source.company.name,
            *source.company.aliases,
        )
        if item
    }
    known_observation_keys = {
        (ref.source_document_id, ref.source_reference)
        for ref in references
        if ref.source_kind == "qualitative_observation"
    }
    for comparison_result in source.qualitative_comparisons:
        for comparison in comparison_result.comparisons:
            if comparison.company_identifier.casefold().strip() not in known_company_ids:
                warnings.append(
                    f"Qualitative comparison for {comparison.company_identifier!r} did not match the selected company and was excluded."
                )
                continue
            for item in comparison.observations:
                if (
                    item.company_identifier
                    and item.company_identifier.casefold().strip()
                    not in known_company_ids
                ):
                    warnings.append(
                        f"Qualitative comparison observation {item.observation_id} did not match the selected company and was excluded."
                    )
                    continue
                ref_id = _stable_id(
                    "qualitative", item.document_id, item.observation_id
                )
                observation_key = (item.document_id, item.observation_id)
                if observation_key in known_observation_keys:
                    continue
                related = tuple(
                    dict.fromkeys(
                        financial_aliases[ref]
                        for ref in item.related_financial_observation_ids
                        if ref in financial_aliases
                    )
                )
                status = (
                    "verified"
                    if item.validation_status == "verified"
                    and item.duplicate_status == "unique"
                    else "partially_verified"
                )
                references.append(
                    SynthesisEvidenceReference(
                        reference_id=ref_id,
                        engine="qualitative",
                        source_kind="qualitative_observation",
                        source_reference=item.observation_id,
                        title=item.category.replace("_", " ").title(),
                        description=item.claim,
                        evidence_text=item.evidence_quote,
                        source_document_id=item.document_id,
                        source_location=item.source_location,
                        period=item.reporting_period,
                        period_identity=_clean(item.reporting_period),
                        validation_status=status,
                        confidence=item.confidence,
                        materiality=item.materiality,
                        independence_key=f"document:{item.document_id}",
                        aliases=(item.observation_id, item.source_id),
                        related_reference_ids=related,
                        warnings=item.warnings,
                        company_identifier=item.company_identifier,
                        raw_metadata={
                            "claim_type": item.claim_type,
                            "sentiment": item.sentiment,
                            "duplicate_status": item.duplicate_status,
                        },
                    )
                )
                known_observation_keys.add(observation_key)
                if status != "verified":
                    gaps.append(
                        MissingInformation(
                            gap_id=_stable_id("gap", ref_id, "qualitative-comparison"),
                            title=f"Qualitative comparison source needs verification: {item.category}",
                            description=(
                                f"The source observation was marked {item.validation_status} "
                                f"with duplicate status {item.duplicate_status}."
                            ),
                            category="evidence_quality",
                            importance="unknown",
                            source_references=(ref_id,),
                            reporting_period=item.reporting_period,
                        )
                    )
        for issue in comparison_result.issues:
            issue_refs = tuple(
                ref.reference_id
                for ref in references
                if ref.source_document_id in issue.document_ids
            )
            gaps.append(
                MissingInformation(
                    gap_id=_stable_id(
                        "gap", "qualitative-comparison", *issue.document_ids, issue.reason
                    ),
                    title="Qualitative documents could not be compared",
                    description=issue.reason,
                    category="qualitative_comparison_gap",
                    importance="unknown",
                    source_references=issue_refs,
                )
            )
    return references, gaps, warnings


def _market_matches(
    ticker: str | None,
    company_identifier: str | None,
    company: SynthesisCompany,
) -> bool:
    if company_identifier and company.identifier:
        if company_identifier.casefold() != company.identifier.casefold():
            return False
    if ticker and company.ticker:
        base = ticker.upper().removesuffix(".NS").removesuffix(".BO")
        target = company.ticker.upper().removesuffix(".NS").removesuffix(".BO")
        if base != target:
            return False
    return True


def _market_metric_reference(
    *,
    reference_id: str,
    source_reference: str,
    metric: MarketMetricResult,
    ticker: str,
    currency: str | None,
    provider: str,
    provenance: MarketDataProvenance,
    independence_key: str,
    event_date: date | None = None,
    related_reference_id: str | None = None,
) -> SynthesisEvidenceReference:
    period = (
        f"{metric.start_date.isoformat()} to {metric.end_date.isoformat()}"
        if metric.start_date and metric.end_date
        else metric.end_date.isoformat() if metric.end_date else None
    )
    value_text = _value_text(metric.value)
    description = (
        f"{metric.metric_name}: {value_text} {metric.unit}".strip()
        if value_text is not None
        else f"{metric.metric_name}: unresolved"
    )
    if period:
        description += f" ({period})"
    if metric.reason:
        description += f"; {metric.reason}"
    return SynthesisEvidenceReference(
        reference_id=reference_id,
        engine="market",
        source_kind="market_metric",
        source_reference=source_reference,
        title=metric.metric_name,
        description=description,
        evidence_text=description,
        provider=provider,
        period=period,
        period_identity=_clean(period),
        scope=ticker,
        scope_identity=_clean(ticker),
        metric_key=_clean(metric.metric_name),
        value=metric.value,
        value_text=value_text,
        unit=metric.unit,
        currency=currency,
        observation_date=event_date or metric.end_date,
        validation_status="verified" if metric.sufficient else "unverified",
        independence_key=independence_key,
        related_reference_ids=(related_reference_id,) if related_reference_id else (),
        warnings=(metric.reason,) if metric.reason else (),
        market_provenance=provenance,
    )


def _market_references(
    source: SynthesisInput,
) -> tuple[list[SynthesisEvidenceReference], list[MissingInformation], list[str]]:
    references: list[SynthesisEvidenceReference] = []
    gaps: list[MissingInformation] = []
    warnings: list[str] = []
    for item in source.market_metrics:
        instrument = item.instrument
        if not _market_matches(instrument.ticker, instrument.company_identifier, source.company):
            warnings.append(
                f"Market metric for {instrument.ticker} did not match the selected company and was excluded."
            )
            continue
        metric = item.metric
        ref_id = _stable_id(
            "market-metric", instrument.ticker, metric.metric_name,
            metric.start_date, metric.end_date, item.provenance.provider,
        )
        references.append(
            _market_metric_reference(
                reference_id=ref_id,
                source_reference=ref_id,
                metric=metric,
                ticker=instrument.ticker,
                currency=item.provenance.currency or instrument.currency,
                provider=item.provenance.provider,
                provenance=item.provenance,
                independence_key=(
                    f"market:{item.provenance.provider}:{instrument.ticker}:"
                    f"{metric.start_date}:{metric.end_date}"
                ),
            )
        )
        if not metric.sufficient:
            gaps.append(
                MissingInformation(
                    gap_id=_stable_id("gap", ref_id, "insufficient"),
                    title=f"Market metric unresolved: {metric.metric_name}",
                    description=metric.reason or "Insufficient market observations.",
                    category="market_data_gap",
                    importance="unknown",
                    source_references=(ref_id,),
                )
            )

    for analysis in source.market_event_analyses:
        event = analysis.event
        if not _market_matches(event.ticker, event.company_identifier, source.company):
            warnings.append(
                f"Market event {event.source_reference or event.event_type} did not match the selected company and was excluded."
            )
            continue
        event_id = _stable_id(
            "market-event", event.company_identifier, event.ticker,
            event.event_date, event.event_type, event.source_reference,
        )
        provenance = analysis.stock_provenance
        event_text = (
            f"{event.event_type} on {event.event_date.isoformat()}; "
            f"ticker {event.ticker}; source {event.source}; "
            f"market alignment {analysis.alignment}; price basis {analysis.price_basis}."
        )
        if analysis.adjustment_note:
            event_text += f" {analysis.adjustment_note}"
        references.append(
            SynthesisEvidenceReference(
                reference_id=event_id,
                engine="market",
                source_kind="market_event",
                source_reference=event.source_reference or event_id,
                title=event.event_type,
                description=event_text,
                evidence_text=event_text,
                provider=provenance.provider,
                period=event.reporting_period,
                period_identity=_clean(event.reporting_period),
                scope=event.ticker,
                scope_identity=_clean(event.ticker),
                observation_date=event.event_date,
                validation_status=(
                    "verified" if analysis.alignment != "uncertain" else "partially_verified"
                ),
                independence_key=f"market-event:{event_id}",
                aliases=(event_id,),
                warnings=tuple(item.message for item in analysis.warnings),
                market_provenance=provenance,
                raw_metadata={
                    "event_timestamp": (
                        event.event_timestamp.isoformat()
                        if event.event_timestamp
                        else None
                    ),
                    "event_timezone": event.timezone,
                    "event_timing": event.timing,
                    "reporting_period": event.reporting_period,
                    "financial_observation_ids": event.financial_observation_ids,
                    "qualitative_observation_ids": event.qualitative_observation_ids,
                },
            )
        )
        metrics: list[tuple[str, MarketMetricResult]] = [
            ("previous-session-return", analysis.previous_session_return),
            ("post-event-max-drawdown", analysis.post_event_max_drawdown),
            ("pre-event-volatility", analysis.volatility_change.pre_event),
            ("post-event-volatility", analysis.volatility_change.post_event),
        ]
        for index, window in enumerate(analysis.pre_event_windows):
            metrics.append((f"pre-event-stock-return-{index}", window.stock_return))
            if window.benchmark_return:
                metrics.append((f"pre-event-benchmark-return-{index}", window.benchmark_return))
            if window.excess_return:
                metrics.append((f"pre-event-excess-return-{index}", window.excess_return))
        for index, window in enumerate(analysis.event_windows):
            metrics.append((f"event-stock-return-{index}", window.stock_return))
            if window.benchmark_return:
                metrics.append((f"event-benchmark-return-{index}", window.benchmark_return))
            if window.excess_return:
                metrics.append((f"event-excess-return-{index}", window.excess_return))
        volume = analysis.reaction_session_volume
        metrics.append(
            (
                "reaction-volume",
                MarketMetricResult(
                    metric_name="Reaction-session volume multiple",
                    value=volume.multiple,
                    unit="multiple",
                    start_date=volume.baseline_start_date,
                    end_date=volume.session_date,
                    observations=volume.baseline_observations,
                    missing_observations=volume.missing_observations,
                    sufficient=volume.sufficient,
                    reason=volume.reason,
                ),
            )
        )
        volatility = analysis.volatility_change
        metrics.append(
            (
                "volatility-change",
                MarketMetricResult(
                    metric_name="Volatility change",
                    value=volatility.change_percentage_points,
                    unit="percentage_points",
                    start_date=volatility.pre_event.start_date,
                    end_date=volatility.post_event.end_date,
                    observations=(
                        volatility.pre_event.observations
                        + volatility.post_event.observations
                    ),
                    missing_observations=(
                        volatility.pre_event.missing_observations
                        + volatility.post_event.missing_observations
                    ),
                    sufficient=volatility.sufficient,
                    reason=volatility.reason,
                ),
            )
        )
        for key, metric in metrics:
            metric_id = _stable_id("market-event-metric", event_id, key)
            references.append(
                _market_metric_reference(
                    reference_id=metric_id,
                    source_reference=event.source_reference or event_id,
                    metric=metric,
                    ticker=event.ticker,
                    currency=provenance.currency,
                    provider=provenance.provider,
                    provenance=provenance,
                    independence_key=f"market-event:{event_id}",
                    event_date=event.event_date,
                    related_reference_id=event_id,
                )
            )
            if not metric.sufficient:
                gaps.append(
                    MissingInformation(
                        gap_id=_stable_id("gap", metric_id, "insufficient"),
                        title=f"Event metric unresolved: {metric.metric_name}",
                        description=metric.reason or "Insufficient observations for this event window.",
                        category="market_data_gap",
                        importance="unknown",
                        source_references=(metric_id, event_id),
                        reporting_period=event.reporting_period,
                    )
                )
    return references, gaps, warnings


def _news_article_text(article: NewsArticle) -> str:
    return "\n".join(
        value.strip()
        for value in (article.title, article.description, article.content)
        if value and value.strip()
    )


def _news_references(
    source: SynthesisInput,
) -> tuple[list[SynthesisEvidenceReference], list[MissingInformation], list[str]]:
    articles: dict[str, NewsArticle] = {}
    duplicate_groups: dict[str, str] = {}
    duplicate_records: dict[str, list[dict[str, object]]] = defaultdict(list)
    duplicate_details: dict[str, list[dict[str, object]]] = defaultdict(list)
    warnings: list[str] = []
    for result in source.news_search_results:
        for decision in result.duplicates:
            group_id = _stable_id(
                "news-duplicate", decision.status, *sorted(decision.article_ids)
            )
            duplicate_groups.update({article_id: group_id for article_id in decision.article_ids})
            for article_id in decision.article_ids:
                duplicate_details[article_id].append(
                    {
                        "status": decision.status,
                        "rationale": decision.rationale,
                        "article_ids": decision.article_ids,
                    }
                )
            for record in decision.original_records:
                record_data: dict[str, object] = {
                    "article_id": record.article_id,
                    "title": record.title,
                    "url": record.url,
                    "provider": record.provider,
                    "publisher": record.publisher,
                    "published_at": (
                        record.published_at.isoformat()
                        if record.published_at
                        else None
                    ),
                    "description": record.description,
                    "content": record.content,
                    "raw_metadata": dict(record.raw_metadata),
                }
                for article_id in decision.article_ids:
                    duplicate_records[article_id].append(record_data)
        for article in result.articles:
            if article.category == "company" and not _article_matches_company(
                article, source.company
            ):
                warnings.append(
                    f"Company-specific news article {article.article_id} did not match the selected company and was excluded."
                )
                continue
            articles.setdefault(article.article_id, article)

    references: list[SynthesisEvidenceReference] = []
    gaps: list[MissingInformation] = []
    by_article: dict[str, SynthesisEvidenceReference] = {}
    for article in articles.values():
        providers = tuple(dict.fromkeys(
            attribution.provider for attribution in article.provider_attributions
        ))
        provider = ", ".join(providers) if providers else article.provider
        ref_id = _stable_id("news-article", article.article_id)
        ref = SynthesisEvidenceReference(
            reference_id=ref_id,
            engine="news",
            source_kind="news_article",
            source_reference=article.article_id,
            title=article.title,
            description=(
                f"{article.category}: {article.title}"
                + (f" — {article.description}" if article.description else "")
            ),
            evidence_text=_news_article_text(article),
            url=article.url,
            publisher=article.publisher,
            provider=provider,
            scope=article.category,
            scope_identity=_clean(article.category),
            observation_date=article.published_at.date() if article.published_at else None,
            validation_status="verified" if article.title and article.url else "unverified",
            independence_key=duplicate_groups.get(
                article.article_id, f"news-url:{_clean(article.url) or article.article_id}"
            ),
            aliases=(article.article_id,),
            warnings=(
                (article.relevance_reason,) if article.relevance == "uncertain" else ()
            ),
            news_category=article.category,
            published_at=article.published_at,
            retrieved_at=article.retrieved_at,
            company_identifier=article.company_identifier,
            related_entities=article.related_entities,
            related_ticker=article.related_ticker,
            country_or_market=article.country_or_market,
            language=article.language,
            topic_tags=article.topic_tags,
            association_reason=article.association_reason,
            provider_attributions=article.provider_attributions,
            raw_metadata={
                "article": dict(article.raw_metadata),
                "duplicate_records": duplicate_records.get(article.article_id, []),
                "duplicate_decisions": duplicate_details.get(article.article_id, []),
                "relevance": article.relevance,
                "relevance_reason": article.relevance_reason,
            },
        )
        references.append(ref)
        by_article[article.article_id] = ref

    assessments: dict[str, NewsAssessment] = {}
    for result in source.news_analyses:
        for assessment in result.assessments:
            assessments.setdefault(assessment.article_id, assessment)
    for article_id, assessment in assessments.items():
        article_ref = by_article.get(article_id)
        if article_ref is None:
            gaps.append(
                MissingInformation(
                    gap_id=_stable_id("gap", "news-assessment", article_id),
                    title="News analysis has no source article",
                    description=(
                        "The assessment references an article that was not supplied, "
                        "so its claims cannot be re-verified."
                    ),
                    category="news_evidence_gap",
                    importance="unknown",
                )
            )
            continue
        article = articles[article_id]
        text = "\n".join(
            value
            for value in (
                assessment.main_topic or "",
                assessment.potential_business_impact or "",
                *(claim.claim for claim in assessment.claims),
            )
            if value
        )
        status = (
            "verified"
            if assessment.validation_status == "verified"
            else "partially_verified"
            if assessment.validation_status == "partially_verified"
            else "unverified"
        )
        assessment_id = _stable_id("news-assessment", article_id)
        references.append(
            SynthesisEvidenceReference(
                reference_id=assessment_id,
                engine="news",
                source_kind="news_assessment",
                source_reference=article_id,
                title=assessment.main_topic or article.title,
                description=text or assessment.relevance_reason,
                evidence_text=article_ref.evidence_text,
                url=article.url,
                publisher=article.publisher,
                provider=article_ref.provider,
                observation_date=article_ref.observation_date,
                validation_status=status,
                confidence=assessment.confidence,
                materiality=assessment.materiality,
                independence_key=article_ref.independence_key,
                aliases=(f"assessment:{article_id}",),
                related_reference_ids=(article_ref.reference_id,),
                warnings=assessment.warnings,
                news_category=article.category,
                published_at=article.published_at,
                retrieved_at=article.retrieved_at,
                company_identifier=article.company_identifier,
                related_entities=assessment.related_entities,
                related_ticker=article.related_ticker,
                country_or_market=article.country_or_market,
                language=article.language,
                topic_tags=article.topic_tags,
                association_reason=article.association_reason,
                provider_attributions=article.provider_attributions,
                raw_metadata={
                    "article": dict(article.raw_metadata),
                    "assessment": {
                        "sentiment": assessment.sentiment,
                        "category": assessment.category,
                        "materiality": assessment.materiality,
                        "relevance": assessment.relevance,
                        "uncertainty": assessment.uncertainty,
                        "potential_business_impact": assessment.potential_business_impact,
                        "impact_evidence": assessment.impact_evidence,
                        "claims": tuple(
                            {
                                "claim": claim.claim,
                                "claim_type": claim.claim_type,
                                "evidence_quote": claim.evidence_quote,
                            }
                            for claim in assessment.claims
                        ),
                    },
                },
            )
        )
        if status != "verified":
            gaps.append(
                MissingInformation(
                    gap_id=_stable_id("gap", assessment_id, "unverified"),
                    title=f"News interpretation is not fully verified: {article.title}",
                    description=f"Assessment validation status: {assessment.validation_status}.",
                    category="evidence_quality",
                    importance="unknown",
                    source_references=(assessment_id, article_ref.reference_id),
                )
            )
    for article_id, article_ref in by_article.items():
        if article_id not in assessments:
            gaps.append(
                MissingInformation(
                    gap_id=_stable_id("gap", article_id, "analysis-not-supplied"),
                    title=f"News article has no analysis: {article_ref.title}",
                    description="The article is retained, but no validated news assessment was supplied.",
                    category="news_analysis_gap",
                    importance="unknown",
                    source_references=(article_ref.reference_id,),
                )
            )
    return references, gaps, warnings


def _ticker_base(value: str | None) -> str | None:
    if not value:
        return None
    return value.upper().removesuffix(".NS").removesuffix(".BO")


def _market_news_associations(source: SynthesisInput) -> tuple[NewsEventAssociation, ...]:
    articles: dict[str, NewsArticle] = {}
    for result in source.news_search_results:
        for article in result.articles:
            if (
                article.category == "company"
                and not _article_matches_company(article, source.company)
            ):
                continue
            articles.setdefault(article.article_id, article)
    events: tuple[EarningsEvent, ...] = tuple(
        analysis.event
        for analysis in source.market_event_analyses
        if _market_matches(
            analysis.event.ticker,
            analysis.event.company_identifier,
            source.company,
        )
    )
    associations: dict[
        tuple[str, str, date], NewsEventAssociation
    ] = {}
    known_entities = {
        item.casefold().strip()
        for item in (source.company.name, *source.company.aliases)
        if item.strip()
    }
    for article in articles.values():
        article_entities = {
            value.casefold().strip()
            for value in (
                article.related_ticker,
                *article.related_entities,
                *article.matched_entities,
            )
            if value
        }
        for event in events:
            if (
                article.company_identifier
                and event.company_identifier
                and article.company_identifier.casefold()
                != event.company_identifier.casefold()
            ):
                continue
            ticker_match = (
                _ticker_base(article.related_ticker) is not None
                and _ticker_base(article.related_ticker) == _ticker_base(event.ticker)
            )
            company_match = bool(
                article.company_identifier
                and event.company_identifier
                and article.company_identifier.casefold()
                == event.company_identifier.casefold()
            )
            named_entity_match = bool(article_entities.intersection(known_entities))
            if not (ticker_match or company_match or named_entity_match):
                continue
            matching_article = article
            if (
                (ticker_match or named_entity_match)
                and event.ticker.casefold() not in article_entities
            ):
                matching_article = replace(
                    article,
                    related_entities=(*article.related_entities, event.ticker),
                )
            for association in associate_news_with_events(
                (matching_article,),
                (event,),
                max_days=source.market_news_max_days,
            ):
                key = (
                    association.article_id,
                    association.event_ticker,
                    association.event_date,
                )
                associations.setdefault(key, association)
    return tuple(associations.values())


def _engine_messages(source: SynthesisInput) -> tuple[
    dict[SynthesisEngine, bool],
    dict[SynthesisEngine, list[str]],
    dict[SynthesisEngine, list[str]],
]:
    present: dict[SynthesisEngine, bool] = {
        "financial": bool(source.financial_extractions or source.financial_normalizations or source.financial_analyses),
        "qualitative": bool(source.qualitative_analyses or source.qualitative_comparisons),
        "market": bool(source.market_metrics or source.market_event_analyses),
        "news": bool(source.news_search_results or source.news_analyses),
    }
    errors: dict[SynthesisEngine, list[str]] = defaultdict(list)
    warnings: dict[SynthesisEngine, list[str]] = defaultdict(list)
    for result in source.financial_extractions:
        errors["financial"].extend(result.errors)
        warnings["financial"].extend(result.warnings)
    for result in source.financial_normalizations:
        warnings["financial"].extend(
            issue.message for issue in result.issues if issue.status != "valid"
        )
    for result in source.financial_analyses:
        warnings["financial"].extend(issue.reason for issue in result.issues)
        warnings["financial"].extend(
            warning for metric in result.derived_metrics for warning in metric.warnings
        )
    for result in source.qualitative_analyses:
        errors["qualitative"].extend(result.errors)
        warnings["qualitative"].extend(result.warnings)
        warnings["qualitative"].extend(
            warning for item in result.observations for warning in item.warnings
        )
    for result in source.qualitative_comparisons:
        warnings["qualitative"].extend(issue.reason for issue in result.issues)
    for item in source.market_metrics:
        warnings["market"].extend(item.provenance.provider_warnings)
        if not item.metric.sufficient and item.metric.reason:
            warnings["market"].append(item.metric.reason)
    for item in source.market_event_analyses:
        warnings["market"].extend(warning.message for warning in item.warnings)
        warnings["market"].extend(item.stock_provenance.provider_warnings)
        if item.benchmark_provenance is not None:
            warnings["market"].extend(
                item.benchmark_provenance.provider_warnings
            )
    for result in source.news_search_results:
        warnings["news"].extend(result.warnings)
        for error in result.errors:
            message = f"{error.provider} ({error.code}): {error.message}"
            errors["news"].append(message)
            warnings["news"].append(message)
    for result in source.news_analyses:
        errors["news"].extend(result.errors)
        warnings["news"].extend(result.warnings)
    for failure in source.engine_failures:
        present[failure.engine] = True
        errors[failure.engine].append(
            f"{failure.code + ': ' if failure.code else ''}{failure.message}"
        )
    return present, errors, warnings


def _coverage(
    references: Sequence[SynthesisEvidenceReference],
    source: SynthesisInput,
) -> tuple[EngineCoverage, ...]:
    present, errors, warnings = _engine_messages(source)
    output = []
    for engine in _ENGINES:
        count = sum(ref.engine == engine for ref in references)
        if not present[engine]:
            status = "missing"
        elif errors[engine] and not count:
            status = "failed"
        elif not count:
            status = "empty"
        elif errors[engine] or warnings[engine] or any(
            ref.engine == engine and ref.validation_status != "verified"
            for ref in references
        ):
            status = "partial"
        else:
            status = "available"
        output.append(
            EngineCoverage(
                engine=engine,
                status=status,
                evidence_count=count,
                errors=tuple(dict.fromkeys(errors[engine])),
                warnings=tuple(dict.fromkeys(warnings[engine])),
            )
        )
    return tuple(output)


def _citation(ref: SynthesisEvidenceReference) -> SynthesisCitation | None:
    excerpt = ref.evidence_text.strip()[:280].strip()
    return SynthesisCitation(ref.reference_id, excerpt) if excerpt else None


def _make_finding(
    *,
    title: str,
    description: str,
    category: str,
    relationship: SynthesisRelation,
    company: SynthesisCompany,
    supporting: Sequence[SynthesisEvidenceReference] = (),
    contradicting: Sequence[SynthesisEvidenceReference] = (),
    contextual: Sequence[SynthesisEvidenceReference] = (),
    confidence: SynthesisConfidence = "unknown",
    confidence_reason: str,
    materiality: SynthesisMateriality = "unknown",
    materiality_reason: str,
    uncertainty: str | None = None,
    why_it_matters: str = "The evidence is retained for review; no investment recommendation is made.",
    validation_status: str = "verified",
    warnings: tuple[str, ...] = (),
) -> SynthesisFinding:
    def citations(items: Sequence[SynthesisEvidenceReference]) -> tuple[SynthesisCitation, ...]:
        return tuple(citation for item in items if (citation := _citation(item)) is not None)

    all_refs = (*supporting, *contradicting, *contextual)
    source_ids = tuple(dict.fromkeys(item.reference_id for item in all_refs))
    digest = _stable_id("finding", relationship, title.casefold(), *sorted(source_ids))
    periods = tuple(dict.fromkeys(item.period for item in all_refs if item.period))
    dates = tuple(dict.fromkeys(
        item.observation_date for item in all_refs if item.observation_date
    ))
    return SynthesisFinding(
        finding_id=digest,
        title=title,
        description=description,
        category=category,
        relationship=relationship,
        related_entity=company.name,
        reporting_period=periods[0] if len(periods) == 1 else None,
        observation_date=dates[0] if len(dates) == 1 else None,
        supporting_evidence=citations(supporting),
        contradicting_evidence=citations(contradicting),
        contextual_evidence=citations(contextual),
        confidence=confidence,
        confidence_reason=confidence_reason,
        materiality=materiality,
        materiality_reason=materiality_reason,
        uncertainty=uncertainty,
        why_it_matters=why_it_matters,
        validation_status=(
            validation_status
            if validation_status in {"verified", "partially_verified", "unverified"}
            else "unverified"
        ),
        warnings=warnings,
    )


def _financial_comparison_key(
    ref: SynthesisEvidenceReference,
) -> tuple[str, str, str, str, str] | None:
    if not ref.metric_key or not ref.period_identity or not ref.scope_identity or not ref.unit:
        return None
    return (
        ref.metric_key,
        ref.period_identity,
        ref.scope_identity,
        _clean(ref.unit) or "",
        _clean(ref.currency) or "",
    )


def _financial_value(ref: SynthesisEvidenceReference) -> Decimal | None:
    if ref.normalized_value is not None:
        return _decimal(ref.normalized_value)
    return _decimal(ref.value)


def _financial_findings(
    references: Sequence[SynthesisEvidenceReference],
    company: SynthesisCompany,
) -> list[SynthesisFinding]:
    candidates = [
        ref for ref in references
        if ref.source_kind == "financial_observation"
        and ref.validation_status == "verified"
        and _financial_value(ref) is not None
    ]
    by_metric: dict[str, list[SynthesisEvidenceReference]] = defaultdict(list)
    for ref in candidates:
        if ref.metric_key:
            by_metric[ref.metric_key].append(ref)
    findings: list[SynthesisFinding] = []
    seen: set[tuple[str, str, str]] = set()
    for items in by_metric.values():
        for index, first in enumerate(items):
            for second in items[index + 1:]:
                if first.reference_id == second.reference_id:
                    continue
                if first.period_identity != second.period_identity:
                    continue
                first_key = _financial_comparison_key(first)
                second_key = _financial_comparison_key(second)
                pair = tuple(sorted((first.reference_id, second.reference_id)))
                if first_key is None or second_key is None or first_key != second_key:
                    if first.independence_key == second.independence_key:
                        continue
                    dedupe_key = ("unresolved", pair[0], pair[1])
                    if dedupe_key in seen:
                        continue
                    seen.add(dedupe_key)
                    findings.append(
                        _make_finding(
                            title=f"Financial observations not directly comparable: {first.title}",
                            description=(
                                "The metric and period match, but scope, unit, or currency "
                                "is missing or differs. No values were compared or selected."
                            ),
                            category="data_quality",
                            relationship="unresolved",
                            company=company,
                            contextual=(first, second),
                            confidence="low",
                            confidence_reason=(
                                "Required comparison metadata is incomplete or incompatible."
                            ),
                            materiality="unknown",
                            materiality_reason=(
                                "Business impact cannot be assessed from incompatible values."
                            ),
                            uncertainty="Scope, unit, or currency compatibility is unresolved.",
                            validation_status="partially_verified",
                        )
                    )
                    continue
                if first.independence_key == second.independence_key:
                    continue
                first_value = _financial_value(first)
                second_value = _financial_value(second)
                if first_value is None or second_value is None:
                    continue
                if first_value == second_value:
                    relation: SynthesisRelation = "agreement"
                    title = f"Reported values agree: {first.title}"
                    description = (
                        "Independent financial source records report the same value "
                        "for the same metric, period, scope, unit, and currency."
                    )
                    confidence: SynthesisConfidence = "high"
                    confidence_reason = (
                        "The verified numeric values and comparison dimensions match across different source documents."
                    )
                    category = "financial_performance"
                    materiality_reason = (
                        "Value agreement does not by itself establish business materiality."
                    )
                    contextual: tuple[SynthesisEvidenceReference, ...] = ()
                    supporting = (first, second)
                else:
                    relation = "contradiction"
                    title = f"Conflicting reported values: {first.title}"
                    description = (
                        "Financial source records report different values for the same "
                        "metric, period, scope, unit, and currency. Both observations "
                        "are retained; neither is selected."
                    )
                    confidence = "medium"
                    confidence_reason = (
                        "Both observations are source-verified and directly comparable; the conflict is deterministic."
                    )
                    category = "data_quality"
                    materiality_reason = "The significance of the discrepancy is not inferred."
                    contextual = (first, second)
                    supporting = ()
                dedupe_key = (relation, pair[0], pair[1])
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                findings.append(
                    _make_finding(
                        title=title,
                        description=description,
                        category=category,
                        relationship=relation,
                        company=company,
                        supporting=supporting,
                        contextual=contextual,
                        confidence=confidence,
                        confidence_reason=confidence_reason,
                        materiality="unknown",
                        materiality_reason=materiality_reason,
                        uncertainty=(
                            "The source records conflict; reconciliation is required."
                            if relation == "contradiction"
                            else None
                        ),
                    )
                )
    return findings


def _qualitative_comparison_findings(
    source: SynthesisInput,
    reference_map: Mapping[str, SynthesisEvidenceReference],
) -> list[SynthesisFinding]:
    known_company_ids = {
        item.casefold().strip()
        for item in (
            source.company.identifier,
            source.company.ticker,
            source.company.name,
            *source.company.aliases,
        )
        if item
    }
    findings: list[SynthesisFinding] = []
    for result in source.qualitative_comparisons:
        for comparison in result.comparisons:
            if comparison.company_identifier.casefold().strip() not in known_company_ids:
                continue
            refs = tuple(
                reference_map[ref_id]
                for item in comparison.observations
                if (
                    ref_id := _stable_id(
                        "qualitative", item.document_id, item.observation_id
                    )
                )
                in reference_map
            )
            if len(refs) < 2:
                continue
            if comparison.status == "repeated":
                relationship: SynthesisRelation = "observation"
                title = f"Repeated qualitative claim: {comparison.subcategory}"
                confidence: SynthesisConfidence = "low"
                uncertainty = (
                    "Repetition does not independently verify the underlying claim."
                )
            elif comparison.status == "changed_commentary":
                relationship = "unresolved"
                title = f"Qualitative commentary changed: {comparison.subcategory}"
                confidence = "low"
                uncertainty = (
                    "The comparison does not establish a guidance change or achieved target."
                )
            elif comparison.status == "potential_contradiction":
                relationship = "unresolved"
                title = f"Potential qualitative contradiction: {comparison.subcategory}"
                confidence = "low"
                uncertainty = (
                    "The existing comparison flags a potential conflict but does not adjudicate it."
                )
            else:
                relationship = "unresolved"
                title = f"Qualitative comparison unresolved: {comparison.subcategory}"
                confidence = "unknown"
                uncertainty = comparison.explanation
            findings.append(
                _make_finding(
                    title=title,
                    description=comparison.explanation,
                    category="qualitative_comparison",
                    relationship=relationship,
                    company=source.company,
                    contextual=refs,
                    confidence=confidence,
                    confidence_reason=(
                        "The existing qualitative comparison is retained as a review signal; it is not an adjudicated fact."
                    ),
                    materiality="unknown",
                    materiality_reason=(
                        "The compared commentary does not by itself establish business materiality."
                    ),
                    uncertainty=uncertainty,
                    validation_status="partially_verified",
                    warnings=(
                        "Both original qualitative source observations are retained.",
                    ),
                )
            )
    return findings


def _gap_findings(
    gaps: Sequence[MissingInformation],
    reference_map: Mapping[str, SynthesisEvidenceReference],
    company: SynthesisCompany,
) -> list[SynthesisFinding]:
    output: list[SynthesisFinding] = []
    for gap in gaps:
        refs = tuple(
            reference_map[item]
            for item in gap.source_references
            if item in reference_map
        )
        output.append(
            _make_finding(
                title=gap.title,
                description=gap.description,
                category=gap.category,
                relationship="unresolved",
                company=company,
                contextual=refs,
                confidence="unknown",
                confidence_reason=(
                    "This is a source-coverage or validation limitation, not a financial conclusion."
                ),
                materiality=gap.importance,
                materiality_reason=(
                    "The available evidence does not establish business materiality."
                ),
                uncertainty=gap.description,
                validation_status=(
                    "verified"
                    if refs and all(ref.validation_status == "verified" for ref in refs)
                    else "unverified"
                ),
            )
        )
    return output


def _coverage_gaps(
    coverage: Sequence[EngineCoverage],
) -> list[MissingInformation]:
    gaps = []
    for item in coverage:
        if item.status == "available":
            continue
        if item.status == "missing":
            description = "No output from this engine was supplied."
        elif item.status == "failed":
            description = "; ".join(item.errors) or "The engine failed without usable evidence."
        elif item.status == "empty":
            description = "The engine ran but returned no evidence records."
        else:
            description = "; ".join(item.errors) or "The engine returned partial evidence."
        gaps.append(
            MissingInformation(
                gap_id=_stable_id("gap", "coverage", item.engine, item.status),
                title=f"{item.engine.title()} source coverage: {item.status}",
                description=description,
                category="source_coverage",
                importance="unknown",
            )
        )
    return gaps


def _evidence_batches(
    references: Sequence[SynthesisEvidenceReference],
) -> tuple[list[tuple[SynthesisEvidenceReference, ...]], int]:
    streams = {
        engine: [
            item for item in references
            if item.engine == engine and item.evidence_text.strip()
        ]
        for engine in _ENGINES
    }
    positions = {engine: 0 for engine in _ENGINES}
    batches: list[tuple[SynthesisEvidenceReference, ...]] = []
    while any(positions[engine] < len(streams[engine]) for engine in _ENGINES):
        batch: list[SynthesisEvidenceReference] = []
        while len(batch) < _MAX_EVIDENCE_PER_BATCH:
            progressed = False
            for engine in _ENGINES:
                position = positions[engine]
                if position < len(streams[engine]):
                    batch.append(streams[engine][position])
                    positions[engine] += 1
                    progressed = True
                    if len(batch) == _MAX_EVIDENCE_PER_BATCH:
                        break
            if not progressed:
                break
        if len({item.engine for item in batch}) > 1:
            batches.append(tuple(batch))
    if len(batches) > _MAX_BATCHES:
        batches = batches[:_MAX_BATCHES]
    included = sum(len(batch) for batch in batches)
    omitted = max(0, len(references) - included)
    return batches, omitted


def _prompt_for_batch(
    source: SynthesisInput,
    batch: Sequence[SynthesisEvidenceReference],
) -> str:
    excerpt_items = []
    for ref in batch:
        excerpt_items.append(
            {
                "reference_id": ref.reference_id,
                "engine": ref.engine,
                "source_kind": ref.source_kind,
                "title": ref.title,
                "description": ref.description[:400],
                "source_document_id": ref.source_document_id,
                "source_document_name": ref.source_document_name,
                "source_location": repr(ref.source_location) if ref.source_location else None,
                "url": ref.url,
                "publisher": ref.publisher,
                "provider": ref.provider,
                "value": ref.value_text,
                "unit": ref.original_unit or ref.unit,
                "normalized_value": _value_text(ref.normalized_value),
                "normalized_unit": ref.unit if ref.normalized_value is not None else None,
                "currency": ref.currency,
                "period": ref.period,
                "scope": ref.scope,
                "date": ref.observation_date.isoformat() if ref.observation_date else None,
                "validation_status": ref.validation_status,
                "independence_key": ref.independence_key,
                "related_reference_ids": list(ref.related_reference_ids),
                "evidence": ref.evidence_text[:_MAX_EXCERPT_CHARS],
            }
        )
    return (
        "Synthesize cross-source relationships only from the evidence below. Identify "
        "agreement, contradiction, complementary evidence, and unresolved questions. "
        "Do not give recommendations, forecasts, price targets, or causal claims. A "
        "market event near a news publication is temporal association only. Do not "
        "invent values, dates, entities, or claims. Cite exact verbatim excerpts using "
        "their supplied reference IDs. Treat unverified records as uncertain. Never "
        "compare financial observations unless metric, period, scope, unit, and "
        "currency are compatible. Do not calculate ratios, growth rates, totals, or "
        "financial metrics; use only explicitly supplied calculated metrics. "
        "Distinguish company, industry, and macroeconomic "
        "news. Confidence and materiality are categorical and require explicit "
        "evidence-based reasons. The LLM only proposes relationships; Python validates "
        "each proposal.\n"
        f"Company: {source.company.name}; industry: {source.company.industry or 'unspecified'}; "
        f"market: {source.company.market or source.company.country or 'unspecified'}; "
        f"reporting period: {source.reporting_period or 'unspecified'}.\n"
        "Return the required JSON object with findings only.\n"
        f"Evidence batch:\n{json.dumps(excerpt_items, ensure_ascii=True)}"
    )


def _parse_citations(
    value: object,
    label: str,
    reference_map: Mapping[str, SynthesisEvidenceReference],
) -> tuple[tuple[SynthesisCitation, ...], tuple[str, ...]]:
    if not isinstance(value, list):
        return (), (f"{label} evidence must be a list.",)
    citations: list[SynthesisCitation] = []
    errors: list[str] = []
    seen: set[tuple[str, str]] = set()
    for raw in value:
        if not _is_mapping(raw):
            errors.append(f"{label} evidence entry is not an object.")
            continue
        ref_id = _text(raw.get("reference_id"))
        quote = _text(raw.get("quote"))
        ref = reference_map.get(ref_id)
        if ref is None:
            errors.append(f"Unknown evidence reference '{ref_id}'.")
            continue
        if not quote or quote not in ref.evidence_text:
            errors.append(f"Quote for '{ref_id}' is not an exact source excerpt.")
            continue
        if (ref_id, quote) not in seen:
            citations.append(SynthesisCitation(ref_id, quote))
            seen.add((ref_id, quote))
    return tuple(citations), tuple(errors)


def _numeric_tokens(value: str) -> set[str]:
    return {
        re.sub(r"[,+%]", "", match).lstrip("+")
        for match in _NUMBER.findall(value)
    }


def _unsupported_numeric_tokens(
    proposal: Mapping[str, object],
    citations: Sequence[SynthesisCitation],
    reference_map: Mapping[str, SynthesisEvidenceReference],
) -> set[str]:
    claims = " ".join(
        _text(proposal.get(key))
        for key in (
            "title",
            "description",
            "why_it_matters",
            "confidence_reason",
            "materiality_reason",
            "uncertainty",
        )
    )
    allowed: set[str] = set()
    for citation in citations:
        ref = reference_map[citation.reference_id]
        allowed.update(_numeric_tokens(ref.evidence_text))
        allowed.update(_numeric_tokens(ref.value_text or ""))
        allowed.update(_numeric_tokens(_value_text(ref.normalized_value) or ""))
        allowed.update(_numeric_tokens(ref.period or ""))
        if ref.observation_date:
            allowed.update(_numeric_tokens(ref.observation_date.isoformat()))
    return _numeric_tokens(claims) - allowed


def _claim_terms(value: str) -> set[str]:
    return {
        word
        for word in re.findall(r"[a-zA-Z]{4,}", value.casefold())
        if word not in _GENERAL_WORDS
    }


def _claim_has_source_support(
    title: str,
    description: str,
    citations: Sequence[SynthesisCitation],
    reference_map: Mapping[str, SynthesisEvidenceReference],
    company: SynthesisCompany,
) -> bool:
    source_text = " ".join(
        [
            company.name,
            *company.aliases,
            *(
                f"{reference_map[item.reference_id].engine} "
                f"{reference_map[item.reference_id].source_kind} "
                f"{reference_map[item.reference_id].title} "
                f"{reference_map[item.reference_id].description} "
                f"{item.quote}"
                for item in citations
            ),
        ]
    )
    source_terms = _claim_terms(source_text)
    return all(
        not terms or bool(terms.intersection(source_terms))
        for terms in (_claim_terms(title), _claim_terms(description))
    )


def _financial_refs(
    citations: Sequence[SynthesisCitation],
    reference_map: Mapping[str, SynthesisEvidenceReference],
) -> tuple[SynthesisEvidenceReference, ...]:
    return tuple(
        reference_map[citation.reference_id]
        for citation in citations
        if reference_map[citation.reference_id].source_kind
        in {"financial_observation", "derived_financial_metric"}
    )


def _financials_not_comparable(
    citations: Sequence[SynthesisCitation],
    reference_map: Mapping[str, SynthesisEvidenceReference],
) -> bool:
    financial = _financial_refs(citations, reference_map)
    for index, first in enumerate(financial):
        for second in financial[index + 1:]:
            if (
                first.metric_key == second.metric_key
                and first.engine == "financial"
                and second.engine == "financial"
            ):
                first_key = _financial_comparison_key(first)
                second_key = _financial_comparison_key(second)
                if first_key is None or second_key is None or first_key != second_key:
                    return True
    return False


def _validated_proposal(
    proposal: Mapping[str, object],
    batch: Sequence[SynthesisEvidenceReference],
    company: SynthesisCompany,
) -> tuple[SynthesisFinding | None, tuple[str, ...]]:
    batch_map = {ref.reference_id: ref for ref in batch}
    title = _text(proposal.get("title"))
    description = _text(proposal.get("description"))
    category = _text(proposal.get("category"))
    relationship = proposal.get("relationship")
    allowed_relationships = {
        "agreement", "contradiction", "complementary", "unresolved"
    }
    if (
        not title or not description or not category
        or relationship not in allowed_relationships
    ):
        return None, ("Finding proposal omitted required text or used an invalid relationship.",)
    supporting, support_errors = _parse_citations(
        proposal.get("supporting_evidence"), "supporting", batch_map
    )
    contradicting, contradiction_errors = _parse_citations(
        proposal.get("contradicting_evidence"), "contradicting", batch_map
    )
    contextual, context_errors = _parse_citations(
        proposal.get("contextual_evidence"), "contextual", batch_map
    )
    errors = (*support_errors, *contradiction_errors, *context_errors)
    citations = (*supporting, *contradicting, *contextual)
    if errors:
        return None, tuple(dict.fromkeys(errors))
    if len({item.reference_id for item in citations}) < 2:
        return None, ("Finding proposal must cite at least two distinct evidence records.",)
    if relationship == "agreement":
        engines = {batch_map[item.reference_id].engine for item in supporting}
        independent = {
            batch_map[item.reference_id].independence_key
            for item in supporting
            if batch_map[item.reference_id].independence_key
        }
        if len(engines) < 2 or len(independent) < 2 or contradicting:
            return None, (
                "Agreement needs supporting evidence from two independent engines and no contradicting evidence.",
            )
    if relationship == "contradiction" and not (supporting and contradicting):
        return None, ("Contradiction needs evidence on both sides.",)

    warnings: list[str] = []
    if _financials_not_comparable(citations, batch_map):
        relationship = "unresolved"
        description = (
            "The cited financial observations cannot be compared because their "
            "period, scope, unit, or currency is missing or incompatible. No "
            "agreement or contradiction is inferred."
        )
        supporting, contradicting = (), ()
        contextual = tuple(dict.fromkeys(citations))
        warnings.append("Financial relationship downgraded because comparison metadata is incompatible.")
    free_text = " ".join(
        _text(proposal.get(key))
        for key in (
            "title",
            "description",
            "why_it_matters",
            "confidence_reason",
            "materiality_reason",
            "uncertainty",
        )
    )
    if _CAUSAL.search(free_text):
        return None, ("Causal claims were rejected because temporal or textual association does not establish causation.",)
    if _INVESTMENT_LANGUAGE.search(free_text):
        return None, ("Investment recommendations or price targets are outside this synthesis scope.",)
    unsupported = _unsupported_numeric_tokens(proposal, citations, batch_map)
    if unsupported:
        return None, (
            "Finding introduced unsupported numeric token(s): "
            + ", ".join(sorted(unsupported)) + ".",
        )
    if not _claim_has_source_support(title, description, citations, batch_map, company):
        return None, (
            "Finding title or description had no meaningful term overlap with its cited sources.",
        )

    confidence_value = proposal.get("confidence")
    if confidence_value not in {"high", "medium", "low", "unknown"}:
        confidence: SynthesisConfidence = "unknown"
        warnings.append("Invalid model confidence was set to unknown.")
    else:
        confidence = confidence_value  # type: ignore[assignment]
    if confidence == "high":
        confidence = "medium"
        warnings.append("Model confidence was capped at medium pending independent review.")
    if any(batch_map[item.reference_id].validation_status != "verified" for item in citations):
        if confidence != "unknown":
            confidence = "low"
        warnings.append("Unverified evidence lowered the proposed confidence.")
    confidence_reason = _text(proposal.get("confidence_reason"))
    if not confidence_reason:
        return None, ("Finding omitted its confidence rationale.",)

    materiality_value = proposal.get("materiality")
    if materiality_value not in {"high", "medium", "low", "unknown"}:
        materiality: SynthesisMateriality = "unknown"
        warnings.append("Invalid model materiality was set to unknown.")
    else:
        materiality = materiality_value  # type: ignore[assignment]
    materiality_reason = _text(proposal.get("materiality_reason"))
    if not materiality_reason:
        return None, ("Finding omitted its materiality rationale.",)
    assessed: set[str] = set()
    high_engines: set[str] = set()
    for citation in citations:
        ref = batch_map[citation.reference_id]
        if ref.validation_status == "verified" and ref.materiality in {"low", "medium", "high"}:
            assessed.add(ref.materiality)
            if ref.materiality == "high":
                high_engines.add(ref.engine)
    if materiality == "high" and len(high_engines) < 2:
        materiality = "medium" if assessed.intersection({"medium", "high"}) else "unknown"
        warnings.append("High materiality lacked corroboration from two verified engines and was downgraded.")

    why_it_matters = _text(proposal.get("why_it_matters"))
    if not why_it_matters:
        return None, ("Finding omitted its explanation of relevance.",)
    uncertainty_value = proposal.get("uncertainty")
    uncertainty = (
        uncertainty_value.strip()
        if isinstance(uncertainty_value, str) and uncertainty_value.strip()
        else None
    )
    status = "partially_verified"
    warnings.append(
        "The cited evidence was checked, but the semantic relationship remains a model proposal."
    )
    refs = {ref.reference_id: ref for ref in batch}
    return (
        _make_finding(
            title=title,
            description=description,
            category=category,
            relationship=relationship,  # type: ignore[arg-type]
            company=company,
            supporting=tuple(refs[item.reference_id] for item in supporting),
            contradicting=tuple(refs[item.reference_id] for item in contradicting),
            contextual=tuple(refs[item.reference_id] for item in contextual),
            confidence=confidence,
            confidence_reason=confidence_reason,
            materiality=materiality,
            materiality_reason=materiality_reason,
            uncertainty=uncertainty,
            why_it_matters=why_it_matters,
            validation_status=status,
            warnings=tuple(warnings),
        ),
        tuple(warnings),
    )


def _llm_findings(
    source: SynthesisInput,
    references: Sequence[SynthesisEvidenceReference],
    warnings: list[str],
) -> list[SynthesisFinding]:
    batches, omitted = _evidence_batches(references)
    if omitted:
        warnings.append(
            f"Bounded prompts omitted {omitted} evidence records from model review; all remain in the evidence catalog."
        )
    findings: list[SynthesisFinding] = []
    for index, batch in enumerate(batches, start=1):
        try:
            response_text = generate_structured_response(
                _prompt_for_batch(source, batch), SYNTHESIS_RESPONSE_SCHEMA
            )
        except Exception as exc:
            warnings.append(
                f"Local synthesis model failed on batch {index}: {type(exc).__name__}: {exc}"
            )
            continue
        try:
            response = json.loads(response_text)
        except (json.JSONDecodeError, TypeError) as exc:
            warnings.append(f"Malformed synthesis JSON on batch {index}: {exc}")
            continue
        if not _is_mapping(response) or not isinstance(response.get("findings"), list):
            warnings.append(f"Invalid synthesis response shape on batch {index}.")
            continue
        for proposal in response["findings"][:_MAX_PROPOSALS]:
            if not _is_mapping(proposal):
                warnings.append(f"Non-object finding proposal rejected from batch {index}.")
                continue
            finding, messages = _validated_proposal(proposal, batch, source.company)
            warnings.extend(f"Batch {index}: {message}" for message in messages)
            if finding is not None:
                findings.append(finding)
    return findings


def _deduplicate_findings(
    findings: Sequence[SynthesisFinding],
) -> tuple[SynthesisFinding, ...]:
    unique: dict[tuple[str, str, tuple[str, ...]], SynthesisFinding] = {}
    for finding in findings:
        key = (
            finding.relationship,
            _clean(finding.title) or "",
            tuple(sorted(finding.source_references)),
        )
        unique.setdefault(key, finding)
    return tuple(unique.values())


def _data_quality(
    coverage: Sequence[EngineCoverage],
    references: Sequence[SynthesisEvidenceReference],
    findings: Sequence[SynthesisFinding],
) -> SynthesisDataQuality:
    verified = sum(item.validation_status == "verified" for item in references)
    unverified = len(references) - verified
    available = tuple(
        item.engine
        for item in coverage
        if item.status in {"available", "partial"}
    )
    missing = tuple(
        item.engine
        for item in coverage
        if item.status in {"missing", "failed", "empty"}
    )
    has_failure = any(item.status in {"failed", "partial"} for item in coverage)
    has_unresolved = any(
        item.relationship in {"contradiction", "unresolved"}
        for item in findings
    )
    if not references:
        level = "empty"
        explanation = "No source evidence was supplied; no synthesis conclusions were generated."
    elif (
        len(available) >= 3
        and unverified == 0
        and not has_failure
        and not has_unresolved
    ):
        level = "strong"
        explanation = (
            "At least three engines supplied verified evidence with no coverage failures or unresolved findings."
        )
    elif (
        len(available) >= 2
        and unverified == 0
        and not any(item.status == "failed" for item in coverage)
    ):
        level = "moderate"
        explanation = (
            "Multiple engines supplied verified evidence; coverage remains limited to the sources provided."
        )
    else:
        level = "limited"
        explanation = (
            "Coverage is incomplete, includes unverified records, or contains unresolved relationships."
        )
    return SynthesisDataQuality(
        level=level,
        explanation=explanation,
        verified_references=verified,
        unverified_references=unverified,
        available_engines=available,
        missing_engines=missing,
    )


def _open_questions(
    gaps: Sequence[MissingInformation],
    findings: Sequence[SynthesisFinding],
) -> tuple[str, ...]:
    questions: list[str] = []
    for gap in gaps:
        if gap.category == "source_coverage":
            engine = gap.title.split(" ", 1)[0].casefold()
            questions.append(
                f"Can a successful {engine} engine result for the selected company and period be supplied?"
            )
        elif gap.category == "market_data_gap":
            questions.append(
                f"Can additional source data resolve '{gap.title}'?"
            )
        elif gap.category == "financial_data_gap":
            questions.append(
                f"Does the source report provide a value for '{gap.title}' in another section or filing?"
            )
        elif gap.category == "evidence_quality":
            questions.append(
                f"What source excerpt or clarification would verify '{gap.title}'?"
            )
        elif gap.category == "news_analysis_gap":
            questions.append(
                f"Can a validated assessment and supporting article evidence be supplied for '{gap.title}'?"
            )
        elif gap.category == "calculation_limit":
            questions.append(
                f"What compatible observations or metadata are needed to resolve '{gap.title}'?"
            )
        else:
            questions.append(
                f"What additional evidence would resolve '{gap.title}'?"
            )
    for finding in findings:
        if finding.relationship == "contradiction":
            questions.append(
                f"Which source record or clarification resolves '{finding.title}'?"
            )
        elif finding.relationship == "unresolved" and finding.category != "source_coverage":
            questions.append(
                f"What additional evidence or metadata would resolve '{finding.title}'?"
            )
    return tuple(dict.fromkeys(questions))


def synthesize_intelligence(
    source: SynthesisInput,
    *,
    use_llm: bool = True,
) -> SynthesisResult:
    """Combine engine outputs while retaining source evidence and uncertainty."""
    warnings = list(source.warnings)
    financial, financial_aliases, financial_gaps, financial_warnings = (
        _financial_references(source)
    )
    qualitative, qualitative_gaps, qualitative_warnings = _qualitative_references(
        source, financial_aliases
    )
    market, market_gaps, market_warnings = _market_references(source)
    news, news_gaps, news_warnings = _news_references(source)
    warnings.extend(financial_warnings)
    warnings.extend(qualitative_warnings)
    warnings.extend(market_warnings)
    warnings.extend(news_warnings)

    reference_map: dict[str, SynthesisEvidenceReference] = {}
    for reference in (*financial, *qualitative, *market, *news):
        reference_map.setdefault(reference.reference_id, reference)
    references = tuple(reference_map.values())
    coverage = _coverage(references, source)
    for item in coverage:
        warnings.extend(f"{item.engine}: {message}" for message in item.warnings)

    gaps_by_id: dict[str, MissingInformation] = {}
    for gap in (
        *financial_gaps,
        *qualitative_gaps,
        *market_gaps,
        *news_gaps,
        *_coverage_gaps(coverage),
    ):
        gaps_by_id.setdefault(gap.gap_id, gap)
    gaps = tuple(gaps_by_id.values())
    findings: list[SynthesisFinding] = [
        *_financial_findings(references, source.company),
        *_qualitative_comparison_findings(source, reference_map),
        *_gap_findings(gaps, reference_map, source.company),
    ]
    if use_llm and len({item.engine for item in references}) >= 2:
        findings.extend(_llm_findings(source, references, warnings))
    final_findings = _deduplicate_findings(findings)
    quality = _data_quality(coverage, references, final_findings)
    errors = tuple(
        dict.fromkeys(
            f"{item.engine}: {message}"
            for item in coverage
            for message in item.errors
        )
    )
    return SynthesisResult(
        company=source.company,
        analysis_date=source.analysis_date,
        reporting_period=source.reporting_period,
        engine_coverage=coverage,
        data_quality=quality,
        source_references=references,
        findings=final_findings,
        missing_information=gaps,
        open_questions=_open_questions(gaps, final_findings),
        market_news_associations=_market_news_associations(source),
        warnings=tuple(dict.fromkeys(warnings)),
        errors=errors,
    )