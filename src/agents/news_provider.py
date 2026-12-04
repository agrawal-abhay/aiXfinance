"""Shared news-provider contracts, HTTP handling, and text matching helpers."""
from __future__ import annotations

import json
import re
import socket
import unicodedata
from datetime import datetime, timezone
from typing import Callable, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from urllib.parse import urlsplit

from models.news import (
    NewsArticle,
    NewsErrorCode,
    NewsSearchQuery,
    ProviderSearchResult,
)


_MAX_RESPONSE_BYTES = 2_000_000


class NewsProviderError(Exception):
    """A safe, structured error from a news provider or its request validation."""

    def __init__(
        self,
        provider: str,
        code: NewsErrorCode,
        message: str,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.code = code
        self.message = message


class NewsProvider(Protocol):
    """Common search contract implemented by every provider adapter."""

    provider_name: str

    def search(self, query: NewsSearchQuery) -> ProviderSearchResult:
        """Return normalized provider results for one category-specific query."""


Transport = Callable[[Request, float], bytes]


def _urlopen_transport(request: Request, timeout: float) -> bytes:
    with urlopen(request, timeout=timeout) as response:
        return response.read(_MAX_RESPONSE_BYTES + 1)


class NewsHTTPClient:
    """Small standard-library HTTP client with bounded responses and safe errors."""

    def __init__(self, transport: Transport | None = None) -> None:
        self._transport = transport or _urlopen_transport

    def get_json(
        self,
        provider: str,
        url: str,
        headers: dict[str, str],
        timeout: float,
    ) -> object:
        request = Request(url, headers=headers, method="GET")
        try:
            response_body = self._transport(request, timeout)
        except HTTPError as exc:
            if exc.code in (401, 403):
                code: NewsErrorCode = "authentication"
                message = f"{provider} rejected the API credentials."
            elif exc.code == 429:
                code = "rate_limit"
                message = f"{provider} rate limit was reached."
            elif exc.code == 400:
                code = "invalid_request"
                message = f"{provider} rejected the search request."
            else:
                code = "provider_unavailable"
                message = f"{provider} returned HTTP {exc.code}."
            exc.close()
            raise NewsProviderError(provider, code, message) from None
        except (TimeoutError, socket.timeout) as exc:
            raise NewsProviderError(
                provider,
                "timeout",
                f"{provider} request timed out.",
            ) from None
        except URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                code = "timeout"
                message = f"{provider} request timed out."
            else:
                code = "provider_unavailable"
                message = f"{provider} could not be reached."
            raise NewsProviderError(provider, code, message) from None
        except OSError as exc:
            raise NewsProviderError(
                provider,
                "provider_unavailable",
                f"{provider} could not be reached.",
            ) from None

        if len(response_body) > _MAX_RESPONSE_BYTES:
            raise NewsProviderError(
                provider,
                "malformed_response",
                f"{provider} response exceeded the supported size limit.",
            )
        try:
            return json.loads(response_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise NewsProviderError(
                provider,
                "malformed_response",
                f"{provider} returned invalid JSON.",
            ) from exc


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp for retrieval provenance."""
    return datetime.now(timezone.utc)


def parse_iso_datetime(value: object) -> datetime | None:
    """Parse an ISO timestamp only when its timezone is explicit."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed


def parse_unix_datetime(value: object) -> datetime | None:
    """Parse provider Unix seconds as an aware UTC timestamp."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return datetime.fromtimestamp(value, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None


def is_http_url(value: object) -> bool:
    """Accept only absolute HTTP(S) article URLs."""
    if not isinstance(value, str):
        return False
    try:
        parsed = urlsplit(value.strip())
        parsed.port
    except ValueError:
        return False
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def normalize_match_text(value: str) -> str:
    """Normalize text for conservative whole-phrase matching."""
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"[\W_]+", " ", normalized, flags=re.UNICODE).strip()


def matching_terms(text: str, terms: tuple[str, ...]) -> tuple[str, ...]:
    """Return terms that occur as whole normalized phrases in source text."""
    normalized_text = f" {normalize_match_text(text)} "
    matches: list[str] = []
    for term in terms:
        normalized_term = normalize_match_text(term)
        if normalized_term and f" {normalized_term} " in normalized_text:
            matches.append(term)
    return tuple(dict.fromkeys(matches))


def article_source_text(article: NewsArticle) -> str:
    """Build the bounded text surfaces supplied by a provider."""
    return "\n".join(
        value
        for value in (article.title, article.description, article.content)
        if value
    )


def article_matches_query(article: NewsArticle, query: NewsSearchQuery) -> bool:
    """Match provider general-feed items to query terms without fuzzy guesses."""
    return bool(matching_terms(article_source_text(article), query.terms))


def provider_error_response(
    provider: str,
    payload: object,
) -> None:
    """Convert provider-specific HTTP-200 error objects into explicit failures."""
    if isinstance(payload, dict) and payload.get("error"):
        raise NewsProviderError(
            provider,
            "authentication",
            f"{provider} returned an API error.",
        )


def validate_api_key(provider: str, api_key: str | None) -> str:
    """Return a configured key or fail without exposing its value."""
    if api_key is None or not api_key.strip():
        raise NewsProviderError(
            provider,
            "missing_api_key",
            f"{provider} API key is not configured.",
        )
    return api_key.strip()
