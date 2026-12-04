"""Bounded local-LLM news interpretation with exact-quote grounding."""
from __future__ import annotations

import json
import math
from typing import Sequence, TypeGuard

from agents.news_provider import article_source_text, matching_terms
from models.llm import generate_structured_response
from models.news import (
    NewsArticle,
    NewsAnalysisResult,
    NewsAssessment,
    NewsClaimType,
    NewsEvidenceClaim,
    NewsMateriality,
    NewsRelevance,
    NewsSentiment,
    NewsTimeSensitivity,
)


_MAX_ARTICLE_CHARS = 2_500
_DEFAULT_MAX_ARTICLES = 20
_VALID_SENTIMENTS = {"positive", "negative", "neutral", "mixed", "unclear"}
_VALID_MATERIALITY = {"low", "medium", "high", "unknown"}
_VALID_RELEVANCE = {"high", "medium", "low", "uncertain"}
_VALID_TIME_SENSITIVITY = {"immediate", "near_term", "long_term", "unknown"}
_VALID_CLAIM_TYPES = {
    "reported_fact",
    "management_statement",
    "allegation",
    "forecast",
    "uncertain",
}
_ANALYSIS_FIELDS = frozenset(
    {
        "main_topic",
        "main_topic_evidence_quote",
        "category",
        "related_entities",
        "claims",
        "potential_business_impact",
        "impact_evidence_quote",
        "sentiment",
        "materiality",
        "relevance",
        "relevance_reason",
        "time_sensitivity",
        "confidence",
        "uncertainty",
    }
)

NEWS_ANALYSIS_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "main_topic": {"type": ["string", "null"]},
        "main_topic_evidence_quote": {"type": ["string", "null"]},
        "category": {
            "type": "string",
            "enum": ["company", "industry", "macroeconomic"],
        },
        "related_entities": {"type": "array", "items": {"type": "string"}},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "evidence_quote": {"type": "string"},
                    "claim_type": {
                        "type": "string",
                        "enum": [
                            "reported_fact",
                            "management_statement",
                            "allegation",
                            "forecast",
                            "uncertain",
                        ],
                    },
                },
                "required": ["claim", "evidence_quote", "claim_type"],
                "additionalProperties": False,
            },
        },
        "potential_business_impact": {"type": ["string", "null"]},
        "impact_evidence_quote": {"type": ["string", "null"]},
        "sentiment": {
            "type": "string",
            "enum": ["positive", "negative", "neutral", "mixed", "unclear"],
        },
        "materiality": {
            "type": "string",
            "enum": ["low", "medium", "high", "unknown"],
        },
        "relevance": {
            "type": "string",
            "enum": ["high", "medium", "low", "uncertain"],
        },
        "relevance_reason": {"type": ["string", "null"]},
        "time_sensitivity": {
            "type": "string",
            "enum": ["immediate", "near_term", "long_term", "unknown"],
        },
        "confidence": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
        "uncertainty": {"type": ["string", "null"]},
    },
    "required": [
        "main_topic",
        "main_topic_evidence_quote",
        "category",
        "related_entities",
        "claims",
        "potential_business_impact",
        "impact_evidence_quote",
        "sentiment",
        "materiality",
        "relevance",
        "relevance_reason",
        "time_sensitivity",
        "confidence",
        "uncertainty",
    ],
    "additionalProperties": False,
}


def analyze_news_articles(
    articles: Sequence[NewsArticle],
    *,
    max_articles: int = _DEFAULT_MAX_ARTICLES,
) -> NewsAnalysisResult:
    """Analyze each article in a bounded prompt, never a full news collection."""
    if max_articles < 1:
        raise ValueError("max_articles must be positive.")
    selected = tuple(articles[:max_articles])
    assessments: list[NewsAssessment] = []
    warnings: list[str] = []
    for article in selected:
        source_text = article_source_text(article)
        if not source_text.strip():
            warning = "Article has no text evidence available for local analysis."
            assessments.append(_unverified_assessment(article, warning))
            continue
        prompt = _build_prompt(article, source_text[:_MAX_ARTICLE_CHARS])
        response_text = generate_structured_response(prompt, NEWS_ANALYSIS_SCHEMA)
        try:
            response = json.loads(response_text)
        except (json.JSONDecodeError, TypeError):
            warning = "Local model returned malformed news-analysis JSON."
            assessments.append(_unverified_assessment(article, warning))
            warnings.append(f"{article.article_id}: {warning}")
            continue
        assessment = _validate_assessment(response, article, source_text)
        assessments.append(assessment)
        warnings.extend(
            f"{article.article_id}: {warning}" for warning in assessment.warnings
        )

    if len(articles) > max_articles:
        warnings.append(
            f"News analysis was capped at {max_articles} of {len(articles)} articles."
        )
    return NewsAnalysisResult(
        assessments=tuple(assessments),
        warnings=tuple(dict.fromkeys(warnings)),
    )


def _build_prompt(article: NewsArticle, source_text: str) -> str:
    return (
        "Analyze this one news article for a company-agnostic financial "
        "intelligence system. Return only the required JSON object. Do not "
        "invent facts or entities. Extract article claims with a claim type, "
        "and keep them separate from your potential-impact interpretation. "
        "Allegations, forecasts, and management statements must remain "
        "attributed or qualified, never presented as established facts. "
        "Do not infer causation. Sentiment is not financial impact; assess "
        "materiality independently. Use exact verbatim evidence quotes from "
        "the supplied article for the main topic, every reported fact, and any "
        "potential business impact. If evidence is insufficient, use null, "
        "'unclear', 'unknown', or an uncertainty statement rather than guessing. "
        "The article's assigned category is authoritative; do not promote a "
        "macroeconomic event to company-specific without direct article evidence.\n\n"
        f"Assigned category: {article.category}\n"
        f"Selected-company relevance rule: {article.relevance} "
        f"({article.relevance_reason})\n"
        f"Article title: {article.title}\n"
        f"Publisher: {article.publisher or 'not supplied'}\n"
        f"Publication time: {article.published_at.isoformat() if article.published_at else 'not supplied'}\n"
        f"Article text:\n{source_text}"
    )


def _validate_assessment(
    response: object,
    article: NewsArticle,
    source_text: str,
) -> NewsAssessment:
    warnings: list[str] = []
    if not isinstance(response, dict) or set(response) != _ANALYSIS_FIELDS:
        return _unverified_assessment(
            article,
            "Local model response did not match the news-analysis schema.",
        )

    supporting: list[str] = []
    claims: list[NewsEvidenceClaim] = []
    grounding_failed = False

    main_topic = _optional_text(response.get("main_topic"))
    topic_quote = _valid_quote(response.get("main_topic_evidence_quote"), source_text)
    if main_topic and topic_quote:
        supporting.append(topic_quote)
    elif main_topic or response.get("main_topic_evidence_quote"):
        main_topic = None
        grounding_failed = True
        warnings.append("Main topic was not supported by an exact article quote.")

    raw_claims = response.get("claims")
    if not isinstance(raw_claims, list):
        raw_claims = []
        grounding_failed = True
        warnings.append("Article claims were not returned as an array.")
    if len(raw_claims) > 5:
        raw_claims = raw_claims[:5]
        warnings.append("Excess article claims were omitted from the assessment.")
    for raw_claim in raw_claims:
        if not isinstance(raw_claim, dict):
            grounding_failed = True
            warnings.append("A malformed article claim was omitted.")
            continue
        claim = _optional_text(raw_claim.get("claim"))
        quote = _valid_quote(raw_claim.get("evidence_quote"), source_text)
        claim_type = raw_claim.get("claim_type")
        if not claim or not quote or not _is_claim_type(claim_type):
            grounding_failed = True
            warnings.append(
                "A reported claim lacked exact evidence or a valid attribution type."
            )
            continue
        claims.append(
            NewsEvidenceClaim(
                claim=claim,
                evidence_quote=quote,
                claim_type=claim_type,
            )
        )
        supporting.append(quote)

    potential_impact = _optional_text(response.get("potential_business_impact"))
    impact_quote = _valid_quote(response.get("impact_evidence_quote"), source_text)
    impact_evidence: tuple[str, ...] = ()
    if potential_impact and impact_quote:
        impact_evidence = (impact_quote,)
        supporting.append(impact_quote)
    elif potential_impact or response.get("impact_evidence_quote"):
        potential_impact = None
        grounding_failed = True
        warnings.append(
            "Potential business impact was omitted because its evidence was not verbatim."
        )

    category = article.category
    if response.get("category") != article.category:
        warnings.append(
            "Model category conflicted with the evidence-backed search classification."
        )

    entities: list[str] = []
    raw_entities = response.get("related_entities")
    if not isinstance(raw_entities, list):
        raw_entities = []
        warnings.append("Related entities were not returned as an array.")
    allowed_entities = {
        value.casefold()
        for value in (*article.related_entities, *article.matched_entities)
    }
    for entity in raw_entities[:10]:
        if not isinstance(entity, str) or not entity.strip():
            continue
        candidate = entity.strip()
        if (
            candidate.casefold() in allowed_entities
            or matching_terms(source_text, (candidate,))
        ):
            entities.append(candidate)
        else:
            warnings.append(f"Unsupported related entity '{candidate}' was omitted.")

    sentiment_value = response.get("sentiment")
    if not _is_sentiment(sentiment_value):
        sentiment = "unclear"
        warnings.append("Invalid sentiment was recorded as unclear.")
    else:
        sentiment = sentiment_value
    materiality_value = response.get("materiality")
    if not _is_materiality(materiality_value):
        materiality = "unknown"
        warnings.append("Invalid materiality was recorded as unknown.")
    else:
        materiality = materiality_value
    relevance_value = response.get("relevance")
    if not _is_relevance(relevance_value):
        model_relevance = None
        warnings.append("Invalid model relevance was discarded.")
    else:
        model_relevance = relevance_value
    if model_relevance is not None and model_relevance != article.relevance:
        warnings.append(
            "Model relevance conflicted with deterministic entity-based relevance."
        )
    time_sensitivity_value = response.get("time_sensitivity")
    if not _is_time_sensitivity(time_sensitivity_value):
        time_sensitivity = "unknown"
        warnings.append("Invalid time sensitivity was recorded as unknown.")
    else:
        time_sensitivity = time_sensitivity_value

    confidence_value = response.get("confidence")
    if (
        isinstance(confidence_value, bool)
        or not isinstance(confidence_value, (int, float))
        or not math.isfinite(confidence_value)
        or not 0 <= confidence_value <= 1
    ):
        confidence = None
        if confidence_value is not None:
            warnings.append("Invalid model confidence was discarded.")
    else:
        confidence = float(confidence_value) if confidence_value is not None else None

    uncertainty = _optional_text(response.get("uncertainty"))
    if grounding_failed:
        validation_status = "partially_verified" if supporting else "unverified"
    else:
        validation_status = "verified" if supporting else "unverified"
    if not supporting and not uncertainty:
        uncertainty = "The article did not provide verifiable supporting excerpts."

    return NewsAssessment(
        article_id=article.article_id,
        main_topic=main_topic,
        category=category,
        related_entities=tuple(dict.fromkeys(entities)),
        claims=tuple(claims),
        potential_business_impact=potential_impact,
        impact_evidence=impact_evidence,
        sentiment=sentiment,
        materiality=materiality,
        relevance=article.relevance,
        relevance_reason=article.relevance_reason,
        model_relevance=model_relevance,
        time_sensitivity=time_sensitivity,
        supporting_evidence=tuple(dict.fromkeys(supporting)),
        confidence=confidence,
        uncertainty=uncertainty,
        validation_status=validation_status,
        warnings=tuple(dict.fromkeys(warnings)),
    )


def _valid_quote(value: object, source_text: str) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    quote = value.strip()
    return quote if quote in source_text else None


def _optional_text(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def _is_sentiment(value: object) -> TypeGuard[NewsSentiment]:
    return isinstance(value, str) and value in _VALID_SENTIMENTS


def _is_materiality(value: object) -> TypeGuard[NewsMateriality]:
    return isinstance(value, str) and value in _VALID_MATERIALITY


def _is_relevance(value: object) -> TypeGuard[NewsRelevance]:
    return isinstance(value, str) and value in _VALID_RELEVANCE


def _is_time_sensitivity(value: object) -> TypeGuard[NewsTimeSensitivity]:
    return isinstance(value, str) and value in _VALID_TIME_SENSITIVITY


def _is_claim_type(value: object) -> TypeGuard[NewsClaimType]:
    return isinstance(value, str) and value in _VALID_CLAIM_TYPES


def _unverified_assessment(
    article: NewsArticle,
    warning: str,
) -> NewsAssessment:
    return NewsAssessment(
        article_id=article.article_id,
        main_topic=None,
        category=article.category,
        related_entities=(),
        claims=(),
        potential_business_impact=None,
        impact_evidence=(),
        sentiment="unclear",
        materiality="unknown",
        relevance=article.relevance,
        relevance_reason=article.relevance_reason,
        model_relevance=None,
        time_sensitivity="unknown",
        supporting_evidence=(),
        confidence=None,
        uncertainty=warning,
        validation_status="unverified",
        warnings=(warning,),
    )
