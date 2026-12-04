"""Company-agnostic query construction, relevance, deduplication, and event links."""
from __future__ import annotations

import re
from dataclasses import replace
from datetime import datetime
from difflib import SequenceMatcher
from typing import Sequence
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from agents.news_provider import (
    NewsProvider,
    NewsProviderError,
    article_source_text,
    matching_terms,
    normalize_match_text,
)
from models.market import EarningsEvent
from models.news import (
    DuplicateDecision,
    NewsArticle,
    NewsCategory,
    NewsCompanyContext,
    NewsEventAssociation,
    NewsProviderFailure,
    NewsSearchQuery,
    NewsSearchResult,
)


_MACROECONOMIC_TERMS = (
    "interest rates",
    "inflation",
    "monetary policy",
    "government policy",
    "regulation",
    "taxation",
    "geopolitical",
    "economic conditions",
    "economic growth",
    "currency exchange",
    "trade policy",
)
_CATEGORY_PRIORITY: dict[NewsCategory, int] = {
    "company": 0,
    "industry": 1,
    "macroeconomic": 2,
}


def build_news_queries(
    context: NewsCompanyContext,
    *,
    categories: Sequence[NewsCategory] = ("company", "industry", "macroeconomic"),
    published_from: datetime | None = None,
    published_to: datetime | None = None,
    limit: int = 10,
    language: str | None = "en",
) -> tuple[NewsSearchQuery, ...]:
    """Create distinct company, industry, and macroeconomic provider queries."""
    shared = {
        "context": context,
        "published_from": published_from,
        "published_to": published_to,
        "limit": limit,
        "language": language,
    }
    queries: list[NewsSearchQuery] = []
    if "company" in categories:
        company_terms = _unique_terms(
            (context.company_name, *context.aliases, context.ticker or "")
        )
        queries.append(
            NewsSearchQuery(category="company", terms=company_terms, **shared)
        )

    industry_terms = _unique_terms(
        (
            context.industry or "",
            *context.competitors,
            *context.suppliers,
            *context.customers,
            *context.topics,
        )
    )
    if "industry" in categories and industry_terms:
        queries.append(
            NewsSearchQuery(category="industry", terms=industry_terms, **shared)
        )
    if "macroeconomic" in categories:
        queries.append(
            NewsSearchQuery(
                category="macroeconomic",
                terms=_MACROECONOMIC_TERMS,
                **shared,
            )
        )
    return tuple(queries)


def _unique_terms(terms: Sequence[str]) -> tuple[str, ...]:
    unique: list[str] = []
    seen: set[str] = set()
    for term in terms:
        cleaned = " ".join(term.split())
        key = normalize_match_text(cleaned)
        if cleaned and key and key not in seen:
            unique.append(cleaned)
            seen.add(key)
    return tuple(unique)


def collect_news(
    providers: Sequence[NewsProvider],
    context: NewsCompanyContext,
    *,
    categories: Sequence[NewsCategory] = ("company", "industry", "macroeconomic"),
    published_from: datetime | None = None,
    published_to: datetime | None = None,
    limit: int = 10,
    language: str | None = "en",
) -> NewsSearchResult:
    """Query providers independently, retaining successes if another fails."""
    queries = build_news_queries(
        context,
        categories=categories,
        published_from=published_from,
        published_to=published_to,
        limit=limit,
        language=language,
    )
    articles: list[NewsArticle] = []
    errors: list[NewsProviderFailure] = []
    warnings: list[str] = []
    for provider in providers:
        for query in queries:
            try:
                result = provider.search(query)
            except NewsProviderError as exc:
                errors.append(
                    NewsProviderFailure(
                        provider=exc.provider,
                        code=exc.code,
                        message=exc.message,
                        category=query.category,
                    )
                )
                continue
            warnings.extend(
                f"{result.provider}: {warning}" for warning in result.warnings
            )
            for article in result.articles:
                prepared = _prepare_article(article, query, context)
                if prepared is not None:
                    articles.append(prepared)

    deduplicated = deduplicate_news_articles(articles)
    return NewsSearchResult(
        articles=deduplicated[0],
        duplicates=deduplicated[1],
        errors=tuple(errors),
        warnings=tuple(dict.fromkeys(warnings)),
    )


def _prepare_article(
    article: NewsArticle,
    query: NewsSearchQuery,
    context: NewsCompanyContext,
) -> NewsArticle | None:
    source_text = article_source_text(article)
    company_matches, company_reason = _company_matches(source_text, context)
    if (
        article.provider == "finnhub"
        and query.category == "company"
        and article.association_reason == "Finnhub company-news ticker query"
    ):
        company_matches = _unique_terms(
            (*company_matches, context.ticker or context.finnhub_symbol or "")
        )
        company_reason = "Finnhub company-news ticker query"

    if query.category == "company" and not company_matches:
        return None

    industry_terms = _unique_terms(
        (
            context.industry or "",
            *context.competitors,
            *context.suppliers,
            *context.customers,
            *context.topics,
        )
    )
    industry_matches = matching_terms(source_text, industry_terms)
    macro_matches = matching_terms(source_text, query.terms) if (
        query.category == "macroeconomic"
    ) else ()

    if company_matches:
        category: NewsCategory = "company"
        matched_entities = company_matches
        reason = company_reason or "Company name, alias, or ticker matched article text."
        relevance = "high"
        relevance_reason = "The selected company is directly identified in the article."
    elif query.category == "industry" and industry_matches:
        category = "industry"
        matched_entities = industry_matches
        reason = "An industry, competitor, supplier, customer, or topic matched article text."
        relevance = "medium"
        relevance_reason = "The article directly matches the supplied industry context."
    elif query.category == "macroeconomic" and macro_matches:
        category = "macroeconomic"
        matched_entities = ()
        reason = "A macroeconomic topic matched article text."
        relevance = "uncertain"
        relevance_reason = (
            "The article concerns a broad market event; company-specific impact "
            "has not been established."
        )
    else:
        return None

    selected_ticker = context.finnhub_symbol or context.ticker
    category_candidates = tuple(
        dict.fromkeys((*article.category_candidates, category))
    )
    related_entities = _unique_terms(
        (*article.related_entities, *matched_entities)
    )
    return replace(
        article,
        category=category,
        category_candidates=category_candidates,
        topic_tags=_unique_terms((*article.topic_tags, *industry_matches, *macro_matches)),
        matched_entities=matched_entities,
        related_entities=related_entities,
        related_ticker=(
            article.related_ticker
            or (selected_ticker if category == "company" else None)
        ),
        association_reason=reason,
        company_identifier=(
            context.company_identifier if category == "company" else None
        ),
        relevance=relevance,
        relevance_reason=relevance_reason,
    )


def _company_matches(
    source_text: str,
    context: NewsCompanyContext,
) -> tuple[tuple[str, ...], str | None]:
    name_terms = _unique_terms((context.company_name, *context.aliases))
    name_matches = matching_terms(source_text, name_terms)
    if name_matches:
        return name_matches, "Company name or alias matched article text."
    ticker = context.ticker or context.finnhub_symbol
    if ticker:
        ticker_match = re.search(
            rf"(?<![A-Za-z0-9]){re.escape(ticker)}(?![A-Za-z0-9])",
            source_text,
        )
        if ticker_match:
            return (ticker,), "Company ticker matched article text."
    return (), None


def deduplicate_news_articles(
    articles: Sequence[NewsArticle],
) -> tuple[tuple[NewsArticle, ...], tuple[DuplicateDecision, ...]]:
    """Merge exact URL duplicates and retain probable matches without discarding."""
    exact_groups: dict[str, list[NewsArticle]] = {}
    for article in articles:
        exact_groups.setdefault(_canonical_url(article.url), []).append(article)

    unique_articles: list[NewsArticle] = []
    decisions: list[DuplicateDecision] = []
    for records in exact_groups.values():
        representative = records[0]
        if len(records) > 1:
            representative = _merge_exact_records(records)
            decisions.append(
                DuplicateDecision(
                    status="exact_duplicate",
                    article_ids=tuple(item.article_id for item in records),
                    rationale="Canonicalized article URLs match exactly.",
                    original_records=tuple(records),
                )
            )
        unique_articles.append(representative)

    for first_index, first in enumerate(unique_articles):
        for second in unique_articles[first_index + 1 :]:
            if _probable_duplicate(first, second):
                decisions.append(
                    DuplicateDecision(
                        status="probable_duplicate",
                        article_ids=(first.article_id, second.article_id),
                        rationale=(
                            "Publisher, near-identical title, and publication time "
                            "match; records were retained separately for review."
                        ),
                        original_records=(first, second),
                    )
                )
    return tuple(unique_articles), tuple(decisions)


def _canonical_url(url: str) -> str:
    parsed = urlsplit(url.strip())
    hostname = (parsed.hostname or "").casefold()
    if hostname.startswith("www."):
        hostname = hostname[4:]
    port = parsed.port
    netloc = hostname
    if port and not (
        (parsed.scheme.casefold() == "http" and port == 80)
        or (parsed.scheme.casefold() == "https" and port == 443)
    ):
        netloc = f"{hostname}:{port}"
    query = [
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if not key.casefold().startswith("utm_")
        and key.casefold() not in {"fbclid", "gclid"}
    ]
    path = parsed.path.rstrip("/") or "/"
    return urlunsplit(
        ("https", netloc, path, urlencode(sorted(query)), "")
    )


def _merge_exact_records(records: Sequence[NewsArticle]) -> NewsArticle:
    primary = min(records, key=lambda item: _CATEGORY_PRIORITY[item.category])
    attributions = tuple(
        {
            (
                attribution.provider,
                _canonical_url(attribution.original_url),
                attribution.query_category,
            ): attribution
            for record in records
            for attribution in record.provider_attributions
        }.values()
    )
    related_entities = _unique_terms(
        tuple(entity for record in records for entity in record.related_entities)
    )
    matched_entities = _unique_terms(
        tuple(entity for record in records for entity in record.matched_entities)
    )
    categories = tuple(
        sorted(
            {
                category
                for record in records
                for category in (*record.category_candidates, record.category)
            },
            key=lambda category: _CATEGORY_PRIORITY[category],
        )
    )
    return replace(
        primary,
        provider_attributions=attributions,
        related_entities=related_entities,
        matched_entities=matched_entities,
        category_candidates=categories,
    )


def _probable_duplicate(first: NewsArticle, second: NewsArticle) -> bool:
    if _canonical_url(first.url) == _canonical_url(second.url):
        return False
    if not first.publisher or not second.publisher:
        return False
    if normalize_match_text(first.publisher) != normalize_match_text(second.publisher):
        return False
    if first.published_at is None or second.published_at is None:
        return False
    if abs((first.published_at - second.published_at).total_seconds()) > 24 * 60 * 60:
        return False
    first_title = normalize_match_text(first.title)
    second_title = normalize_match_text(second.title)
    if min(len(first_title), len(second_title)) < 20:
        return False
    return SequenceMatcher(None, first_title, second_title).ratio() >= 0.96


def associate_news_with_events(
    articles: Sequence[NewsArticle],
    events: Sequence[EarningsEvent],
    *,
    max_days: int = 5,
) -> tuple[NewsEventAssociation, ...]:
    """Link directly related articles to nearby events without implying causality."""
    if max_days < 0:
        raise ValueError("max_days must not be negative.")
    associations: list[NewsEventAssociation] = []
    for article in articles:
        if article.published_at is None:
            continue
        for event in events:
            basis: list[str] = []
            if (
                article.company_identifier
                and event.company_identifier
                and article.company_identifier.casefold()
                == event.company_identifier.casefold()
            ):
                basis.append("company_identifier")
            article_tickers = {
                value.casefold()
                for value in (article.related_ticker, *article.related_entities)
                if value
            }
            if event.ticker.casefold() in article_tickers:
                basis.append("ticker")
            if not basis:
                continue
            publication_date = article.published_at.date()
            day_offset = (publication_date - event.event_date).days
            if abs(day_offset) > max_days:
                continue
            event_terms = tuple(
                word for word in re.findall(r"[A-Za-z0-9]+", event.event_type)
                if len(word) > 3
            )
            if matching_terms(article_source_text(article), event_terms):
                basis.append("topic")
            associations.append(
                NewsEventAssociation(
                    article_id=article.article_id,
                    event_ticker=event.ticker,
                    event_date=event.event_date,
                    publication_date=article.published_at,
                    day_offset=day_offset,
                    match_basis=tuple(dict.fromkeys((*basis, "temporal_proximity"))),
                )
            )
    return tuple(associations)
