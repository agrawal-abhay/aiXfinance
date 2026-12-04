"""GNews search adapter using the documented v4 Search endpoint."""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from datetime import datetime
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
    is_http_url,
    parse_iso_datetime,
    provider_error_response,
    utc_now,
    validate_api_key,
)


@dataclass(frozen=True)
class GNewsConfig:
    """GNews API configuration without storing credentials in source code."""

    api_key_env: str = "GNEWS_API_KEY"
    timeout_seconds: float = 10.0
    max_articles: int = 10
    base_url: str = "https://gnews.io/api/v4/search"

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        if not 1 <= self.max_articles <= 100:
            raise ValueError("max_articles must be between 1 and 100.")
        if not self.api_key_env.strip():
            raise ValueError("api_key_env must not be empty.")


class GNewsProvider:
    """Normalize GNews articles behind the common news-provider interface."""

    provider_name = "gnews"

    def __init__(
        self,
        config: GNewsConfig | None = None,
        *,
        api_key: str | None = None,
        transport: Transport | None = None,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self.config = config or GNewsConfig()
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
        parameters = self._parameters(query)
        parameters["apikey"] = api_key
        url = f"{self.config.base_url}?{urlencode(parameters)}"
        payload = self._client.get_json(
            self.provider_name,
            url,
            {"Accept": "application/json"},
            self.config.timeout_seconds,
        )
        provider_error_response(self.provider_name, payload)
        if not isinstance(payload, dict) or not isinstance(
            payload.get("articles"), list
        ):
            raise NewsProviderError(
                self.provider_name,
                "malformed_response",
                "GNews response did not contain an articles array.",
            )

        retrieved_at = self._clock()
        if retrieved_at.tzinfo is None or retrieved_at.utcoffset() is None:
            raise ValueError("The retrieval clock must return an aware datetime.")
        articles: list[NewsArticle] = []
        warnings: list[str] = []
        for index, item in enumerate(payload["articles"][: self.config.max_articles]):
            article = self._normalize_article(item, query, retrieved_at, warnings, index)
            if article is not None:
                articles.append(article)
        return ProviderSearchResult(
            provider=self.provider_name,
            articles=tuple(articles),
            warnings=tuple(warnings),
        )

    def _parameters(self, query: NewsSearchQuery) -> dict[str, str | int]:
        terms: list[str] = []
        query_text = ""
        for term in query.terms:
            clean_term = " ".join(term.replace('"', "").split())
            if not clean_term:
                continue
            candidate_terms = terms + [f'"{clean_term}"']
            candidate_query = " OR ".join(candidate_terms)
            if len(candidate_query) > 200:
                break
            terms.append(f'"{clean_term}"')
            query_text = candidate_query
        if not query_text:
            raise NewsProviderError(
                self.provider_name,
                "invalid_request",
                "GNews query terms could not be represented within its 200-character limit.",
            )
        parameters: dict[str, str | int] = {
            "q": query_text,
            "max": min(query.limit, self.config.max_articles),
            "nullable": "description,content,image",
            "in": "title,description,content",
            "sortby": "publishedAt",
        }
        if query.language:
            parameters["lang"] = query.language
        if query.context.country_code:
            parameters["country"] = query.context.country_code.lower()
        if query.published_from is not None:
            parameters["from"] = self._format_datetime(query.published_from)
        if query.published_to is not None:
            parameters["to"] = self._format_datetime(query.published_to)
        return parameters

    @staticmethod
    def _format_datetime(value: datetime) -> str:
        return value.isoformat().replace("+00:00", "Z")

    def _normalize_article(
        self,
        item: object,
        query: NewsSearchQuery,
        retrieved_at: datetime,
        warnings: list[str],
        index: int,
    ) -> NewsArticle | None:
        if not isinstance(item, dict):
            warnings.append(f"GNews article {index} was not an object and was skipped.")
            return None
        title = item.get("title")
        url = item.get("url")
        if not isinstance(title, str) or not title.strip() or not is_http_url(url):
            warnings.append(
                f"GNews article {index} lacked a valid title or HTTP(S) URL and was skipped."
            )
            return None

        published_at = parse_iso_datetime(item.get("publishedAt"))
        if item.get("publishedAt") is not None and published_at is None:
            warnings.append(
                f"GNews article {index} had an invalid or timezone-naive publication time."
            )
        source = item.get("source")
        source = source if isinstance(source, dict) else {}
        publisher = source.get("name")
        publisher = publisher if isinstance(publisher, str) else None
        author = item.get("author")
        author = author if isinstance(author, str) else None
        description = item.get("description")
        description = description if isinstance(description, str) else None
        content = item.get("content")
        content = content if isinstance(content, str) else None
        source_country = source.get("country")
        source_country = source_country if isinstance(source_country, str) else None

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
            description=description,
            content=content,
            publisher=publisher,
            author=author,
            language=query.language,
            country_or_market=source_country,
            category=query.category,
            category_candidates=(query.category,),
            raw_metadata=raw_metadata,
            provider_attributions=(attribution,),
        )
