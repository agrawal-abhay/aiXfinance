"""Finnhub news adapter using its company-news and market-news endpoints."""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable
from urllib.parse import urlencode

from models.news import (
    NewsArticle,
    NewsProviderAttribution,
    NewsSearchQuery,
    ProviderSearchResult,
)
from agents.news_provider import (
    NewsHTTPClient,
    NewsProviderError,
    Transport,
    article_matches_query,
    is_http_url,
    parse_unix_datetime,
    provider_error_response,
    utc_now,
    validate_api_key,
)


@dataclass(frozen=True)
class FinnhubConfig:
    """Finnhub API configuration; credentials are read from the environment."""

    api_key_env: str = "FINNHUB_API_KEY"
    timeout_seconds: float = 10.0
    max_articles: int = 20
    default_lookback_days: int = 7
    base_url: str = "https://finnhub.io/api/v1"

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        if self.max_articles < 1:
            raise ValueError("max_articles must be positive.")
        if self.default_lookback_days < 1:
            raise ValueError("default_lookback_days must be positive.")
        if not self.api_key_env.strip():
            raise ValueError("api_key_env must not be empty.")


class FinnhubProvider:
    """Normalize Finnhub news and isolate its provider-specific market limits."""

    provider_name = "finnhub"

    def __init__(
        self,
        config: FinnhubConfig | None = None,
        *,
        api_key: str | None = None,
        transport: Transport | None = None,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self.config = config or FinnhubConfig()
        self._api_key = api_key
        self._client = NewsHTTPClient(transport)
        self._clock = clock

    def search(self, query: NewsSearchQuery) -> ProviderSearchResult:
        api_key = validate_api_key(
            self.provider_name,
            self._api_key
            if self._api_key is not None
            else os.environ.get(self.config.api_key_env),
        )
        if query.category == "company":
            url = self._company_news_url(query)
        else:
            url = self._market_news_url()
        payload = self._client.get_json(
            self.provider_name,
            url,
            {
                "Accept": "application/json",
                "X-Finnhub-Token": api_key,
            },
            self.config.timeout_seconds,
        )
        provider_error_response(self.provider_name, payload)
        if not isinstance(payload, list):
            raise NewsProviderError(
                self.provider_name,
                "malformed_response",
                "Finnhub response was not an article array.",
            )

        retrieved_at = self._clock()
        if retrieved_at.tzinfo is None or retrieved_at.utcoffset() is None:
            raise ValueError("The retrieval clock must return an aware datetime.")
        articles: list[NewsArticle] = []
        warnings: list[str] = []
        for index, item in enumerate(payload):
            article = self._normalize_article(item, query, retrieved_at, warnings, index)
            if article is None:
                continue
            if query.category != "company":
                if not article_matches_query(article, query):
                    continue
                if not self._in_requested_range(article.published_at, query):
                    continue
            articles.append(article)
            if len(articles) >= min(query.limit, self.config.max_articles):
                break
        return ProviderSearchResult(
            provider=self.provider_name,
            articles=tuple(articles),
            warnings=tuple(warnings),
        )

    def _company_news_url(self, query: NewsSearchQuery) -> str:
        context = query.context
        if context.country_code not in {"US", "CA"}:
            raise NewsProviderError(
                self.provider_name,
                "unsupported_market",
                "Finnhub company-news is documented for North American companies only.",
            )
        symbol = context.finnhub_symbol or context.ticker
        if not symbol or not symbol.strip():
            raise NewsProviderError(
                self.provider_name,
                "invalid_request",
                "Finnhub company-news requires a company ticker.",
            )
        end = query.published_to or self._clock()
        if end.tzinfo is None or end.utcoffset() is None:
            raise ValueError("The retrieval clock must return an aware datetime.")
        start = query.published_from or (
            end - timedelta(days=self.config.default_lookback_days)
        )
        parameters = {
            "symbol": symbol.strip(),
            "from": start.date().isoformat(),
            "to": end.date().isoformat(),
        }
        return f"{self.config.base_url}/company-news?{urlencode(parameters)}"

    def _market_news_url(self) -> str:
        return f"{self.config.base_url}/news?{urlencode({'category': 'general'})}"

    def _normalize_article(
        self,
        item: object,
        query: NewsSearchQuery,
        retrieved_at: datetime,
        warnings: list[str],
        index: int,
    ) -> NewsArticle | None:
        if not isinstance(item, dict):
            warnings.append(
                f"Finnhub article {index} was not an object and was skipped."
            )
            return None
        title = item.get("headline")
        url = item.get("url")
        if not isinstance(title, str) or not title.strip() or not is_http_url(url):
            warnings.append(
                f"Finnhub article {index} lacked a valid headline or HTTP(S) URL and was skipped."
            )
            return None

        published_at = parse_unix_datetime(item.get("datetime"))
        if item.get("datetime") is not None and published_at is None:
            warnings.append(
                f"Finnhub article {index} had an invalid publication timestamp."
            )
        summary = item.get("summary")
        summary = summary if isinstance(summary, str) else None
        publisher = item.get("source")
        publisher = publisher if isinstance(publisher, str) else None
        related_raw = item.get("related")
        related_entities = tuple(
            item.strip()
            for item in related_raw.split(",")
            if item.strip()
        ) if isinstance(related_raw, str) else ()
        selected_ticker = query.context.finnhub_symbol or query.context.ticker
        related_ticker = None
        if selected_ticker and any(
            entity.casefold() == selected_ticker.casefold()
            for entity in related_entities
        ):
            related_ticker = selected_ticker
        elif len(related_entities) == 1:
            related_ticker = related_entities[0]

        article_id = hashlib.sha256(
            f"{self.provider_name}\0{url.strip()}".encode("utf-8")
        ).hexdigest()[:20]
        raw_metadata = dict(item)
        attribution = NewsProviderAttribution(
            provider=self.provider_name,
            original_url=url.strip(),
            retrieved_at=retrieved_at,
            query_category=query.category,
            raw_metadata=raw_metadata,
        )
        return NewsArticle(
            article_id=article_id,
            title=title.strip(),
            url=url.strip(),
            provider=self.provider_name,
            retrieved_at=retrieved_at,
            published_at=published_at,
            description=summary,
            publisher=publisher,
            related_entities=related_entities,
            related_ticker=related_ticker,
            category=query.category,
            category_candidates=(query.category,),
            association_reason=(
                "Finnhub company-news ticker query"
                if query.category == "company"
                else None
            ),
            raw_metadata=raw_metadata,
            provider_attributions=(attribution,),
        )

    @staticmethod
    def _in_requested_range(
        published_at: datetime | None,
        query: NewsSearchQuery,
    ) -> bool:
        if published_at is None:
            return False
        if (
            query.published_from is not None
            and published_at < query.published_from.astimezone(timezone.utc)
        ):
            return False
        if (
            query.published_to is not None
            and published_at > query.published_to.astimezone(timezone.utc)
        ):
            return False
        return True
