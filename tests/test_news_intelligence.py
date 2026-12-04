from __future__ import annotations

import json
from dataclasses import replace
from datetime import date, datetime, timezone
from io import BytesIO
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlparse

import pytest

from agents.finnhub_provider import FinnhubProvider
from agents.gnews_provider import GNewsProvider
from agents.news_analysis import analyze_news_articles
from agents.news_intelligence import (
    associate_news_with_events,
    build_news_queries,
    collect_news,
    deduplicate_news_articles,
)
from agents.news_provider import NewsProviderError
from models.market import EarningsEvent
from models.news import (
    NewsArticle,
    NewsCategory,
    NewsCompanyContext,
    NewsProviderAttribution,
    NewsSearchQuery,
    ProviderSearchResult,
)


FIXED_NOW = datetime(2025, 2, 1, 12, 0, tzinfo=timezone.utc)


def _company_query(
    context: NewsCompanyContext | None = None,
) -> NewsSearchQuery:
    selected_context = context or NewsCompanyContext(
        company_name="Acme Bank",
        ticker="ACME",
        country="India",
        country_code="IN",
        market="India",
        industry="banking",
        competitors=("Rival Bank",),
    )
    return build_news_queries(selected_context)[0]


def test_news_query_categories_can_be_selected_without_changing_defaults():
    context = NewsCompanyContext(
        company_name="Northstar",
        industry="technology",
        ticker="NSTR",
    )

    default_queries = build_news_queries(context)
    selected_queries = build_news_queries(
        context,
        categories=("company", "macroeconomic"),
    )

    assert [query.category for query in default_queries] == [
        "company",
        "industry",
        "macroeconomic",
    ]
    assert [query.category for query in selected_queries] == [
        "company",
        "macroeconomic",
    ]


def _article(
    article_id: str,
    title: str,
    url: str,
    *,
    provider: str = "gnews",
    category: NewsCategory = "company",
    published_at: datetime | None = FIXED_NOW,
    publisher: str = "Example News",
    description: str | None = None,
    company_identifier: str | None = "acme-id",
    related_ticker: str | None = "ACME",
    matched_entities: tuple[str, ...] = ("Acme Bank",),
) -> NewsArticle:
    attribution = NewsProviderAttribution(
        provider=provider,
        original_url=url,
        retrieved_at=FIXED_NOW,
        query_category=category,
        raw_metadata={"sample": True},
    )
    return NewsArticle(
        article_id=article_id,
        title=title,
        url=url,
        provider=provider,
        retrieved_at=FIXED_NOW,
        category=category,
        published_at=published_at,
        description=description,
        publisher=publisher,
        company_identifier=company_identifier,
        related_ticker=related_ticker,
        matched_entities=matched_entities,
        relevance="high",
        relevance_reason="Company is named in the article.",
        category_candidates=(category,),
        provider_attributions=(attribution,),
    )


class _StaticProvider:
    def __init__(
        self,
        provider_name: str,
        articles: dict[str, tuple[NewsArticle, ...]],
        failures: dict[str, NewsProviderError] | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.articles = articles
        self.failures = failures or {}
        self.calls: list[str] = []

    def search(self, query: NewsSearchQuery) -> ProviderSearchResult:
        self.calls.append(query.category)
        if query.category in self.failures:
            raise self.failures[query.category]
        records = tuple(
            replace(
                item,
                provider=self.provider_name,
                category=query.category,
                category_candidates=(query.category,),
                provider_attributions=tuple(
                    replace(
                        attribution,
                        provider=self.provider_name,
                        query_category=query.category,
                    )
                    for attribution in item.provider_attributions
                ),
            )
            for item in self.articles.get(query.category, ())
        )
        return ProviderSearchResult(self.provider_name, records)


def _transport(payload: object, requests: list | None = None):
    def send(request, timeout):
        if requests is not None:
            requests.append((request, timeout))
        return json.dumps(payload).encode("utf-8")

    return send


def test_gnews_normalizes_fields_and_timezone_aware_timestamps():
    requests = []
    query = replace(
        _company_query(),
        published_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        published_to=datetime(2025, 2, 1, tzinfo=timezone.utc),
    )
    provider = GNewsProvider(
        api_key="unit-test-key",
        transport=_transport(
            {
                "articles": [
                    {
                        "title": "Acme Bank expands lending",
                        "description": "Lending grew during the quarter.",
                        "content": "The bank reported expanded credit.",
                        "url": "https://news.example/acme",
                        "publishedAt": "2025-01-31T08:30:00Z",
                        "source": {
                            "name": "Example News",
                            "url": "https://news.example",
                            "country": "IN",
                        },
                    }
                ]
            },
            requests,
        ),
        clock=lambda: FIXED_NOW,
    )

    result = provider.search(query)

    article = result.articles[0]
    query = parse_qs(urlparse(requests[0][0].full_url).query)
    assert article.title == "Acme Bank expands lending"
    assert article.publisher == "Example News"
    assert article.country_or_market == "IN"
    assert article.published_at == datetime(
        2025, 1, 31, 8, 30, tzinfo=timezone.utc
    )
    assert article.retrieved_at == FIXED_NOW
    assert article.provider_attributions[0].provider == "gnews"
    assert query["apikey"] == ["unit-test-key"]
    assert query["max"] == ["10"]
    assert query["country"] == ["in"]
    assert query["lang"] == ["en"]
    assert query["from"] == ["2025-01-01T00:00:00Z"]
    assert query["to"] == ["2025-02-01T00:00:00Z"]


def test_gnews_preserves_missing_optional_fields_and_warns_on_bad_items():
    provider = GNewsProvider(
        api_key="test",
        transport=_transport(
            {
                "articles": [
                    {"title": "Acme Bank news", "url": "https://news.example/1"},
                    {"title": "Broken article", "url": "javascript:alert(1)"},
                    "not-an-object",
                ]
            }
        ),
        clock=lambda: FIXED_NOW,
    )

    result = provider.search(_company_query())

    assert len(result.articles) == 1
    assert result.articles[0].description is None
    assert result.articles[0].published_at is None
    assert result.articles[0].author is None
    assert len(result.warnings) == 2


def test_missing_provider_keys_are_reported_without_network_calls(monkeypatch):
    monkeypatch.delenv("GNEWS_API_KEY", raising=False)
    monkeypatch.delenv("FINNHUB_API_KEY", raising=False)

    for provider, query in (
        (GNewsProvider(transport=_transport({})), _company_query()),
        (
            FinnhubProvider(transport=_transport([])),
            _company_query(
                NewsCompanyContext(
                    company_name="Northstar",
                    ticker="NSTR",
                    country_code="US",
                )
            ),
        ),
    ):
        with pytest.raises(NewsProviderError) as error:
            provider.search(query)
        assert error.value.code == "missing_api_key"


def test_gnews_authentication_and_rate_limit_errors_are_structured():
    for status, expected_code in ((401, "authentication"), (429, "rate_limit")):
        def fail(request, timeout, http_status=status):
            assert timeout > 0
            raise HTTPError(
                request.full_url,
                http_status,
                "provider error",
                hdrs=None,
                fp=BytesIO(b""),
            )

        provider = GNewsProvider(api_key="secret", transport=fail)
        with pytest.raises(NewsProviderError) as error:
            provider.search(_company_query())
        assert error.value.code == expected_code
        assert "secret" not in str(error.value)


def test_gnews_malformed_payload_is_explicit():
    provider = GNewsProvider(api_key="test", transport=_transport({"items": []}))
    with pytest.raises(NewsProviderError) as error:
        provider.search(_company_query())
    assert error.value.code == "malformed_response"


def test_provider_timeout_is_reported_without_hiding_the_failure():
    def timeout(request, timeout_seconds):
        assert "/search?" in request.full_url
        assert timeout_seconds > 0
        raise TimeoutError("network timeout")

    with pytest.raises(NewsProviderError) as error:
        GNewsProvider(api_key="test", transport=timeout).search(_company_query())
    assert error.value.code == "timeout"


def test_finnhub_normalizes_company_news_and_uses_header_auth():
    requests = []
    context = NewsCompanyContext(
        company_name="Northstar",
        ticker="NSTR",
        country="United States",
        country_code="US",
    )
    provider = FinnhubProvider(
        api_key="finnhub-test-key",
        transport=_transport(
            [
                {
                    "headline": "Northstar expands manufacturing capacity",
                    "summary": "The company announced a new facility.",
                    "url": "https://news.example/northstar",
                    "source": "Example Wire",
                    "datetime": 1738339200,
                    "related": "NSTR,OTHER",
                    "category": "company news",
                }
            ],
            requests,
        ),
        clock=lambda: FIXED_NOW,
    )

    result = provider.search(_company_query(context))

    request, timeout = requests[0]
    assert result.articles[0].publisher == "Example Wire"
    assert result.articles[0].description == "The company announced a new facility."
    assert result.articles[0].published_at.tzinfo == timezone.utc
    assert result.articles[0].related_entities == ("NSTR", "OTHER")
    assert request.get_header("X-finnhub-token") == "finnhub-test-key"
    assert "token=" not in request.full_url
    assert "/company-news" in request.full_url
    assert parse_qs(urlparse(request.full_url).query)["symbol"] == ["NSTR"]
    assert timeout == 10.0


def test_finnhub_company_news_reports_unsupported_indian_market():
    provider = FinnhubProvider(api_key="test", transport=_transport([]))
    with pytest.raises(NewsProviderError) as error:
        provider.search(_company_query())
    assert error.value.code == "unsupported_market"
    assert "North American" in error.value.message


def test_finnhub_general_news_is_filtered_by_terms_and_date_range():
    context = NewsCompanyContext(
        company_name="Northstar",
        ticker="NSTR",
        country_code="US",
        industry="technology",
    )
    macro_query = replace(
        build_news_queries(context)[-1],
        published_from=datetime(2025, 1, 30, tzinfo=timezone.utc),
        published_to=datetime(2025, 2, 2, tzinfo=timezone.utc),
    )
    provider = FinnhubProvider(
        api_key="test",
        transport=_transport(
            [
                {
                    "headline": "Central bank signals interest rates change",
                    "summary": "The interest rates decision is expected next week.",
                    "url": "https://news.example/rates",
                    "datetime": 1738339200,
                    "source": "Example Wire",
                },
                {
                    "headline": "A software company expands its offices",
                    "url": "https://news.example/software",
                    "datetime": 1738339200,
                },
                {
                    "headline": "Interest rates change",
                    "url": "https://news.example/old-rates",
                    "datetime": 1609459200,
                },
            ]
        ),
        clock=lambda: FIXED_NOW,
    )

    result = provider.search(macro_query)

    assert len(result.articles) == 1
    assert "interest rates" in result.articles[0].title
    assert result.articles[0].language is None
    assert result.articles[0].country_or_market is None


def test_finnhub_http_rate_limit_and_malformed_response():
    context = NewsCompanyContext(
        company_name="Northstar",
        ticker="NSTR",
        country_code="US",
    )
    query = _company_query(context)

    def rate_limited(request, timeout):
        assert timeout > 0
        raise HTTPError(
            request.full_url,
            429,
            "rate limit",
            hdrs=None,
            fp=BytesIO(b""),
        )

    with pytest.raises(NewsProviderError) as error:
        FinnhubProvider(api_key="test", transport=rate_limited).search(query)
    assert error.value.code == "rate_limit"

    with pytest.raises(NewsProviderError) as error:
        FinnhubProvider(api_key="test", transport=_transport({"unexpected": []})).search(
            query
        )
    assert error.value.code == "malformed_response"


def test_finnhub_authentication_failure_is_structured():
    context = NewsCompanyContext(
        company_name="Northstar",
        ticker="NSTR",
        country_code="US",
    )

    def unauthorized(request, timeout):
        assert timeout > 0
        raise HTTPError(
            request.full_url,
            401,
            "unauthorized",
            hdrs=None,
            fp=BytesIO(b""),
        )

    with pytest.raises(NewsProviderError) as error:
        FinnhubProvider(api_key="test", transport=unauthorized).search(
            _company_query(context)
        )
    assert error.value.code == "authentication"


def test_empty_provider_results_are_not_replaced_with_fabricated_articles():
    provider = _StaticProvider("gnews", {})

    result = collect_news((provider,), NewsCompanyContext(company_name="Northstar"))

    assert result.articles == ()
    assert result.duplicates == ()
    assert result.errors == ()


def test_collection_keeps_successes_when_one_provider_fails():
    context = NewsCompanyContext(
        company_name="Acme Bank",
        ticker="ACME",
        industry="banking",
        competitors=("Rival Bank",),
    )
    failing = _StaticProvider(
        "gnews",
        {},
        {"company": NewsProviderError("gnews", "timeout", "timed out")},
    )
    successful = _StaticProvider(
        "finnhub",
        {
            "company": (
                _article(
                    "a1",
                    "Acme Bank reports growth",
                    "https://news.example/a1",
                    provider="finnhub",
                ),
            )
        },
    )

    result = collect_news((failing, successful), context)

    assert len(result.articles) == 1
    assert len(result.errors) == 1
    assert result.errors[0].provider == "gnews"
    assert result.errors[0].code == "timeout"
    assert failing.calls == ["company", "industry", "macroeconomic"]
    assert len(successful.calls) == 3


def test_company_industry_and_macro_categories_remain_distinct():
    context = NewsCompanyContext(
        company_name="Acme Bank",
        ticker="ACME",
        country_code="IN",
        industry="banking",
        competitors=("Rival Bank",),
    )
    provider = _StaticProvider(
        "gnews",
        {
            "company": (
                _article(
                    "company",
                    "Acme Bank expands its lending portfolio",
                    "https://news.example/company",
                ),
            ),
            "industry": (
                _article(
                    "industry",
                    "Rival Bank faces new banking-sector rules",
                    "https://news.example/industry",
                    company_identifier=None,
                    related_ticker=None,
                    matched_entities=(),
                ),
            ),
            "macroeconomic": (
                _article(
                    "macro",
                    "Central bank raises interest rates",
                    "https://news.example/macro",
                    company_identifier=None,
                    related_ticker=None,
                    matched_entities=(),
                ),
            ),
        },
    )

    result = collect_news((provider,), context)

    assert {article.category for article in result.articles} == {
        "company",
        "industry",
        "macroeconomic",
    }
    macro = next(article for article in result.articles if article.article_id == "macro")
    assert macro.company_identifier is None
    assert macro.relevance == "uncertain"
    assert macro.association_reason == "A macroeconomic topic matched article text."


def test_company_name_matching_rejects_similar_company_false_positive():
    context = NewsCompanyContext(
        company_name="Acme Bank",
        ticker="ACME",
        industry="banking",
    )
    provider = _StaticProvider(
        "gnews",
        {
            "company": (
                _article(
                    "false-positive",
                    "AcmeCo Banking announces a new branch",
                    "https://news.example/false",
                    company_identifier=None,
                    related_ticker=None,
                    matched_entities=(),
                ),
            )
        },
    )

    result = collect_news((provider,), context)

    assert result.articles == ()


@pytest.mark.parametrize(
    ("name", "ticker", "industry", "headline"),
    [
        ("Northstar Bank", "NSB", "banking", "Northstar Bank expands deposits"),
        ("Vector Systems", "VECT", "software", "Vector Systems wins cloud contract"),
        ("Orion Motors", "ORI", "automotive manufacturing", "Orion Motors increases vehicle output"),
        ("FreshHome Foods", "FHF", "FMCG", "FreshHome Foods expands distribution"),
        ("Helix Pharma", "HLP", "pharmaceuticals", "Helix Pharma advances a trial"),
    ],
)
def test_company_matching_is_industry_agnostic(name, ticker, industry, headline):
    context = NewsCompanyContext(
        company_name=name,
        ticker=ticker,
        industry=industry,
    )
    provider = _StaticProvider(
        "gnews",
        {
            "company": (
                _article(
                    "company",
                    headline,
                    f"https://news.example/{ticker}",
                    matched_entities=(),
                ),
            )
        },
    )

    result = collect_news((provider,), context)

    assert len(result.articles) == 1
    assert result.articles[0].category == "company"
    assert result.articles[0].matched_entities == (name,)


def test_exact_url_duplicates_merge_provider_provenance():
    first = _article(
        "first",
        "Acme Bank reports revenue growth",
        "https://news.example/story?utm_source=gnews",
        provider="gnews",
    )
    second = _article(
        "second",
        "Acme Bank reports revenue growth",
        "https://www.news.example/story/",
        provider="finnhub",
    )

    articles, decisions = deduplicate_news_articles((first, second))

    assert len(articles) == 1
    assert len(articles[0].provider_attributions) == 2
    assert decisions[0].status == "exact_duplicate"
    assert len(decisions[0].original_records) == 2


def test_probable_duplicates_are_explicit_and_not_discarded():
    first = _article(
        "first",
        "Acme Bank announces quarterly results with improved revenue growth",
        "https://wire.example/story-a",
    )
    second = _article(
        "second",
        "Acme Bank announces quarterly results with improved revenue growth",
        "https://wire.example/story-b",
        provider="finnhub",
    )

    articles, decisions = deduplicate_news_articles((first, second))

    assert len(articles) == 2
    assert len(decisions) == 1
    assert decisions[0].status == "probable_duplicate"
    assert len(decisions[0].original_records) == 2


def test_news_event_association_is_temporal_not_causal():
    article = _article(
        "event-news",
        "Acme Bank earnings show revenue growth",
        "https://news.example/earnings",
        published_at=datetime(2025, 1, 3, 10, 0, tzinfo=timezone.utc),
    )
    event = EarningsEvent(
        company_identifier="acme-id",
        ticker="ACME",
        event_date=date(2025, 1, 2),
        event_type="earnings announcement",
        source="company filing",
    )

    associations = associate_news_with_events((article,), (event,), max_days=2)

    assert len(associations) == 1
    assert associations[0].day_offset == 1
    assert "company_identifier" in associations[0].match_basis
    assert associations[0].causal_relationship_established is False
    assert associate_news_with_events((article,), (event,), max_days=0) == ()


def _valid_llm_response(article: NewsArticle) -> dict:
    quote = "Revenue rose 12% in the quarter."
    return {
        "main_topic": "Quarterly revenue growth",
        "main_topic_evidence_quote": quote,
        "category": article.category,
        "related_entities": ["Acme Bank"],
        "claims": [
            {
                "claim": "Revenue increased by 12%.",
                "evidence_quote": quote,
                "claim_type": "reported_fact",
            }
        ],
        "potential_business_impact": "Could support operating growth, subject to costs.",
        "impact_evidence_quote": quote,
        "sentiment": "positive",
        "materiality": "medium",
        "relevance": "high",
        "relevance_reason": "Company is named in the article.",
        "time_sensitivity": "near_term",
        "confidence": 0.8,
        "uncertainty": "The article does not provide cost details.",
    }


def test_llm_analysis_accepts_exact_evidence_and_separates_fields(monkeypatch):
    article = _article(
        "llm-article",
        "Acme Bank quarterly results",
        "https://news.example/llm",
        description="Revenue rose 12% in the quarter.",
    )
    response = _valid_llm_response(article)
    calls = []

    def fake_generate(prompt, _schema):
        calls.append((prompt, _schema))
        return json.dumps(response)

    monkeypatch.setattr("agents.news_analysis.generate_structured_response", fake_generate)

    result = analyze_news_articles((article,))

    assessment = result.assessments[0]
    assert assessment.validation_status == "verified"
    assert assessment.sentiment == "positive"
    assert assessment.materiality == "medium"
    assert assessment.relevance == "high"
    assert assessment.claims[0].evidence_quote in article.description
    assert assessment.claims[0].claim_type == "reported_fact"
    assert assessment.potential_business_impact is not None
    assert len(calls) == 1
    assert "one news article" in calls[0][0]


def test_ungrounded_llm_claims_are_omitted_and_marked(monkeypatch):
    article = _article(
        "ungrounded",
        "Acme Bank quarterly results",
        "https://news.example/ungrounded",
        description="Revenue rose 12% in the quarter.",
    )
    response = _valid_llm_response(article)
    response["potential_business_impact"] = "The company will double its profits."
    response["impact_evidence_quote"] = "The article supports no such conclusion."
    response["claims"] = [
        {
            "claim": "Profit doubled.",
            "evidence_quote": "Profit doubled.",
            "claim_type": "reported_fact",
        }
    ]

    def fake_generate(prompt, schema):
        assert "one news article" in prompt
        assert schema["type"] == "object"
        return json.dumps(response)

    monkeypatch.setattr("agents.news_analysis.generate_structured_response", fake_generate)

    assessment = analyze_news_articles((article,)).assessments[0]

    assert assessment.potential_business_impact is None
    assert assessment.claims == ()
    assert assessment.validation_status == "partially_verified"
    assert any("not verbatim" in warning for warning in assessment.warnings)


def test_malformed_llm_json_is_returned_as_unverified(monkeypatch):
    article = _article(
        "malformed",
        "Acme Bank quarterly results",
        "https://news.example/malformed",
        description="Revenue rose 12% in the quarter.",
    )
    def malformed_response(prompt, schema):
        assert "Article text" in prompt
        assert schema["type"] == "object"
        return "{not json"

    monkeypatch.setattr(
        "agents.news_analysis.generate_structured_response",
        malformed_response,
    )

    result = analyze_news_articles((article,))

    assert result.assessments[0].validation_status == "unverified"
    assert result.assessments[0].sentiment == "unclear"
    assert result.assessments[0].materiality == "unknown"
    assert result.warnings


def test_invalid_sentiment_materiality_and_model_relevance_are_conservative(monkeypatch):
    article = _article(
        "invalid-values",
        "Acme Bank quarterly results",
        "https://news.example/invalid",
        description="Revenue rose 12% in the quarter.",
    )
    response = _valid_llm_response(article)
    response["sentiment"] = "bullish"
    response["materiality"] = "extreme"
    response["relevance"] = "high"
    response["main_topic"] = "A fabricated event"
    response["main_topic_evidence_quote"] = "unsupported quote"

    def fake_generate(prompt, schema):
        assert "Assigned category" in prompt
        assert schema["type"] == "object"
        return json.dumps(response)

    monkeypatch.setattr("agents.news_analysis.generate_structured_response", fake_generate)

    assessment = analyze_news_articles((article,)).assessments[0]

    assert assessment.sentiment == "unclear"
    assert assessment.materiality == "unknown"
    assert assessment.main_topic is None
    assert assessment.relevance == "high"
    assert assessment.model_relevance == "high"
    assert assessment.validation_status == "partially_verified"
    assert assessment.warnings


def test_forecast_claim_keeps_its_attribution_type(monkeypatch):
    article = _article(
        "forecast",
        "Acme Bank outlook",
        "https://news.example/forecast",
        description="Management expects revenue to grow by 10% next year.",
    )
    response = _valid_llm_response(article)
    forecast_quote = "Management expects revenue to grow by 10% next year."
    response["claims"] = [
        {
            "claim": "Revenue is expected to grow by 10% next year.",
            "evidence_quote": forecast_quote,
            "claim_type": "forecast",
        }
    ]
    response["main_topic_evidence_quote"] = forecast_quote
    response["impact_evidence_quote"] = forecast_quote

    def fake_generate(prompt, schema):
        assert "Article text" in prompt
        assert schema["type"] == "object"
        return json.dumps(response)

    monkeypatch.setattr(
        "agents.news_analysis.generate_structured_response",
        fake_generate,
    )

    assessment = analyze_news_articles((article,)).assessments[0]

    assert assessment.claims[0].claim_type == "forecast"
    assert assessment.claims[0].claim_type != "reported_fact"


def test_local_llm_analysis_is_bounded_by_article_count(monkeypatch):
    articles = tuple(
        _article(
            f"bounded-{index}",
            "Acme Bank quarterly results",
            f"https://news.example/bounded-{index}",
            description="Revenue rose 12% in the quarter.",
        )
        for index in range(3)
    )
    calls = []

    def fake_generate(prompt, schema):
        assert schema["type"] == "object"
        calls.append(prompt)
        return json.dumps(_valid_llm_response(articles[0]))

    monkeypatch.setattr("agents.news_analysis.generate_structured_response", fake_generate)

    result = analyze_news_articles(articles, max_articles=1)

    assert len(calls) == 1
    assert len(result.assessments) == 1
    assert any("capped at 1" in warning for warning in result.warnings)
