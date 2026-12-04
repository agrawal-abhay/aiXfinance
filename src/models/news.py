"""Typed, provider-independent models for news collection and analysis."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Literal, Mapping


NewsCategory = Literal["company", "industry", "macroeconomic"]
NewsSentiment = Literal["positive", "negative", "neutral", "mixed", "unclear"]
NewsMateriality = Literal["low", "medium", "high", "unknown"]
NewsRelevance = Literal["high", "medium", "low", "uncertain"]
NewsTimeSensitivity = Literal["immediate", "near_term", "long_term", "unknown"]
NewsClaimType = Literal[
    "reported_fact",
    "management_statement",
    "allegation",
    "forecast",
    "uncertain",
]
NewsValidationStatus = Literal[
    "verified",
    "partially_verified",
    "unverified",
    "rejected",
]
DuplicateStatus = Literal["exact_duplicate", "probable_duplicate"]
NewsErrorCode = Literal[
    "missing_api_key",
    "authentication",
    "rate_limit",
    "timeout",
    "provider_unavailable",
    "malformed_response",
    "invalid_request",
    "unsupported_market",
]


@dataclass(frozen=True)
class NewsCompanyContext:
    """Caller-supplied identity and business context for a company search."""

    company_name: str
    aliases: tuple[str, ...] = ()
    ticker: str | None = None
    exchange: str | None = None
    country: str | None = None
    country_code: str | None = None
    market: str | None = None
    industry: str | None = None
    competitors: tuple[str, ...] = ()
    suppliers: tuple[str, ...] = ()
    customers: tuple[str, ...] = ()
    topics: tuple[str, ...] = ()
    company_identifier: str | None = None
    finnhub_symbol: str | None = None

    def __post_init__(self) -> None:
        if not self.company_name.strip():
            raise ValueError("company_name must not be empty.")
        if self.country_code and (
            len(self.country_code) != 2 or not self.country_code.isalpha()
        ):
            raise ValueError("country_code must be a two-letter code.")
        if self.country_code:
            object.__setattr__(self, "country_code", self.country_code.upper())


@dataclass(frozen=True)
class NewsSearchQuery:
    """One category-specific search request shared by all provider adapters."""

    category: NewsCategory
    terms: tuple[str, ...]
    context: NewsCompanyContext
    published_from: datetime | None = None
    published_to: datetime | None = None
    limit: int = 10
    language: str | None = "en"

    def __post_init__(self) -> None:
        if not self.terms or not any(term.strip() for term in self.terms):
            raise ValueError("A news search query must contain at least one term.")
        if not 1 <= self.limit <= 100:
            raise ValueError("limit must be between 1 and 100.")
        if self.language is not None and (
            len(self.language) != 2 or not self.language.isalpha()
        ):
            raise ValueError("language must be a two-letter code or None.")
        for value in (self.published_from, self.published_to):
            if value is not None and (
                value.tzinfo is None or value.utcoffset() is None
            ):
                raise ValueError("News search dates must be timezone-aware.")
        if (
            self.published_from is not None
            and self.published_to is not None
            and self.published_from > self.published_to
        ):
            raise ValueError("published_from must not be after published_to.")


@dataclass(frozen=True)
class NewsProviderAttribution:
    """Original provider record details retained through exact deduplication."""

    provider: str
    original_url: str
    retrieved_at: datetime
    query_category: NewsCategory
    raw_metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.retrieved_at.tzinfo is None or self.retrieved_at.utcoffset() is None:
            raise ValueError("Provider retrieval timestamps must be timezone-aware.")


@dataclass(frozen=True)
class NewsArticle:
    """A normalized article with source evidence and retrieval provenance."""

    article_id: str
    title: str
    url: str
    provider: str
    retrieved_at: datetime
    category: NewsCategory
    published_at: datetime | None = None
    description: str | None = None
    content: str | None = None
    publisher: str | None = None
    author: str | None = None
    language: str | None = None
    related_entities: tuple[str, ...] = ()
    related_ticker: str | None = None
    country_or_market: str | None = None
    topic_tags: tuple[str, ...] = ()
    matched_entities: tuple[str, ...] = ()
    association_reason: str | None = None
    company_identifier: str | None = None
    relevance: NewsRelevance = "uncertain"
    relevance_reason: str = "No direct company or industry match was established."
    category_candidates: tuple[NewsCategory, ...] = ()
    raw_metadata: Mapping[str, object] = field(default_factory=dict)
    provider_attributions: tuple[NewsProviderAttribution, ...] = ()

    def __post_init__(self) -> None:
        if not self.article_id.strip() or not self.title.strip():
            raise ValueError("article_id and title must not be empty.")
        if self.retrieved_at.tzinfo is None or self.retrieved_at.utcoffset() is None:
            raise ValueError("retrieved_at must be timezone-aware.")
        if self.published_at is not None and (
            self.published_at.tzinfo is None
            or self.published_at.utcoffset() is None
        ):
            raise ValueError("published_at must be timezone-aware.")


@dataclass(frozen=True)
class NewsProviderFailure:
    """A provider-specific failure retained without exposing request secrets."""

    provider: str
    code: NewsErrorCode
    message: str
    category: NewsCategory


@dataclass(frozen=True)
class ProviderSearchResult:
    """Articles and non-fatal normalization warnings from one provider call."""

    provider: str
    articles: tuple[NewsArticle, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class DuplicateDecision:
    """A duplicate assessment that retains the original article records."""

    status: DuplicateStatus
    article_ids: tuple[str, ...]
    rationale: str
    original_records: tuple[NewsArticle, ...]


@dataclass(frozen=True)
class NewsSearchResult:
    """Combined search output, including provider errors and duplicate evidence."""

    articles: tuple[NewsArticle, ...] = ()
    duplicates: tuple[DuplicateDecision, ...] = ()
    errors: tuple[NewsProviderFailure, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class NewsEvidenceClaim:
    """A claim explicitly reported by an article and its verbatim support."""

    claim: str
    evidence_quote: str
    claim_type: NewsClaimType


@dataclass(frozen=True)
class NewsAssessment:
    """Evidence-backed model interpretation kept separate from article facts."""

    article_id: str
    main_topic: str | None
    category: NewsCategory
    related_entities: tuple[str, ...]
    claims: tuple[NewsEvidenceClaim, ...]
    potential_business_impact: str | None
    impact_evidence: tuple[str, ...]
    sentiment: NewsSentiment
    materiality: NewsMateriality
    relevance: NewsRelevance
    relevance_reason: str
    model_relevance: NewsRelevance | None
    time_sensitivity: NewsTimeSensitivity
    supporting_evidence: tuple[str, ...]
    confidence: float | None
    uncertainty: str | None
    validation_status: NewsValidationStatus
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class NewsAnalysisResult:
    """Analyses plus explicit per-article warnings and request-level errors."""

    assessments: tuple[NewsAssessment, ...] = ()
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class NewsEventAssociation:
    """Temporal/entity association only; it does not assert causation."""

    article_id: str
    event_ticker: str
    event_date: date
    publication_date: datetime | None
    day_offset: int | None
    match_basis: tuple[str, ...]
    causal_relationship_established: Literal[False] = False
