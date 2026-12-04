import json
from dataclasses import replace
from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

from agents.synthesis_agent import SYNTHESIS_RESPONSE_SCHEMA, synthesize_intelligence
from agents.qualitative_agent import compare_qualitative_documents
from ingestion.document import SourceLocation
from models.financial import (
    DerivedMetric,
    FinancialAnalysisResult,
    FinancialExtractionResult,
    FinancialNormalizationResult,
    FinancialObservation,
    NormalizedObservation,
    NormalizedPeriod,
)
from models.market import (
    EarningsEvent,
    EarningsEventAnalysis,
    EventVolumeResult,
    MarketDataProvenance,
    MarketInstrument,
    MarketMetricResult,
    VolatilityChangeResult,
)
from models.news import (
    NewsAnalysisResult,
    NewsArticle,
    NewsAssessment,
    NewsSearchResult,
)
from models.qualitative import (
    QualitativeAnalysisResult,
    QualitativeObservation,
    ResolvedQualitativeMetadata,
)
from models.synthesis import (
    MarketMetricInput,
    SynthesisCompany,
    SynthesisEngineFailure,
    SynthesisInput,
)


def _company(**values):
    defaults = {
        "name": "Acme Industries",
        "identifier": "acme-id",
        "ticker": "ACME",
        "industry": "manufacturing",
        "country": "India",
        "market": "NSE",
    }
    defaults.update(values)
    return SynthesisCompany(**defaults)


def _financial(
    *,
    value="120",
    document_id="report-a",
    period="Q1 FY2025",
    context="consolidated",
    unit="INR crore",
    currency="INR",
    metric="Revenue",
    validation_status="verified",
    value_origin="reported",
):
    evidence = (
        f"{metric} was {value} {unit} for {period}."
        if value is not None
        else f"{metric} was not reported for {period}."
    )
    return FinancialObservation(
        metric_name=metric,
        original_label=metric,
        value=Decimal(str(value)) if value is not None else None,
        original_value=str(value) if value is not None else None,
        unit=unit,
        currency=currency,
        reporting_period=period,
        context=context,
        statement_type="income statement",
        segment=None,
        ambiguity=None,
        value_origin=value_origin,
        validation_status=validation_status,
        source_document_id=document_id,
        source_document_name=f"{document_id}.pdf",
        source_location=SourceLocation(
            location_type="page",
            location_value="4",
        ),
        evidence=evidence,
    )


def _financial_input(*observations):
    return FinancialExtractionResult(observations=list(observations))


def _qualitative():
    metadata = ResolvedQualitativeMetadata(
        company_name="Acme Industries",
        company_identifier="acme-id",
        ticker="ACME",
        document_type="annual_report",
        document_type_source="explicit",
        reporting_period="Q1 FY2025",
        publication_date=date(2025, 1, 15),
        financial_year="FY2025",
        quarter="Q1",
        scope="consolidated",
        document_id="qual-doc",
        original_filename="qual-report.pdf",
    )
    observation = QualitativeObservation(
        observation_id="qual-1",
        company_identifier="acme-id",
        document_id="qual-doc",
        document_type="annual_report",
        reporting_period="Q1 FY2025",
        category="performance_drivers",
        subcategory="distribution",
        claim="Distribution expanded during the quarter.",
        evidence_quote="Distribution expanded during the quarter.",
        source_id="paragraph-1",
        source_location=SourceLocation(
            location_type="paragraph",
            location_value="paragraph-1",
            paragraph_index=1,
        ),
        speaker="management",
        claim_type="management_statement",
        sentiment="positive",
        materiality="low",
        confidence=0.7,
        validation_status="verified",
    )
    return QualitativeAnalysisResult(metadata=metadata, observations=(observation,))


def _article(
    *,
    article_id="news-1",
    category="industry",
    description="Industry distribution expanded during the quarter.",
    published_at=datetime(2025, 1, 16, 10, tzinfo=timezone.utc),
    related_ticker=None,
    company_identifier=None,
):
    return NewsArticle(
        article_id=article_id,
        title="Sector distribution update",
        url=f"https://example.test/{article_id}",
        provider="gnews",
        retrieved_at=datetime(2025, 1, 17, 10, tzinfo=timezone.utc),
        category=category,
        published_at=published_at,
        description=description,
        publisher="Example Wire",
        related_entities=("Acme Industries",),
        related_ticker=related_ticker,
        company_identifier=company_identifier,
        relevance="high",
        relevance_reason="Industry context matches.",
        raw_metadata={"record": "fixture"},
    )


def _market_metric(value=3.0):
    instrument = MarketInstrument(
        ticker="ACME.NS",
        symbol="ACME",
        exchange="NSE",
        company_identifier="acme-id",
        company_name="Acme Industries",
        currency="INR",
        currency_source="caller",
    )
    provenance = MarketDataProvenance(
        provider="fixture-market",
        ticker=instrument.ticker,
        exchange="NSE",
        interval="1d",
        currency="INR",
        requested_start_date=date(2025, 1, 1),
        requested_end_date=date(2025, 1, 31),
        actual_start_date=date(2025, 1, 1),
        actual_end_date=date(2025, 1, 31),
        retrieved_at=datetime(2025, 2, 1, tzinfo=timezone.utc),
        price_basis="unadjusted",
    )
    metric = MarketMetricResult(
        metric_name="Cumulative return",
        value=value,
        unit="percent",
        start_date=date(2025, 1, 1),
        end_date=date(2025, 1, 31),
        observations=20,
        missing_observations=0,
        sufficient=True,
        price_basis="unadjusted",
    )
    return MarketMetricInput(metric=metric, instrument=instrument, provenance=provenance)


def _market_event_analysis():
    market_input = _market_metric()
    metric = market_input.metric
    event = EarningsEvent(
        company_identifier="acme-id",
        ticker="ACME.NS",
        event_date=date(2025, 1, 15),
        event_type="quarterly earnings",
        source="company announcement",
        source_reference="announcement-1",
        reporting_period="Q1 FY2025",
    )
    return EarningsEventAnalysis(
        event=event,
        alignment="full_reaction_session",
        reaction_session_date=date(2025, 1, 15),
        adjustment_note=None,
        previous_session_return=metric,
        pre_event_windows=(),
        event_windows=(),
        reaction_session_volume=EventVolumeResult(
            session_date=date(2025, 1, 15),
            session_volume=1000,
            baseline_average=900,
            multiple=1.1,
            baseline_start_date=date(2025, 1, 8),
            baseline_end_date=date(2025, 1, 14),
            baseline_lookback_sessions=5,
            baseline_observations=5,
            missing_observations=0,
            sufficient=True,
        ),
        volatility_change=VolatilityChangeResult(
            pre_event=metric,
            post_event=metric,
            change_percentage_points=0,
            sufficient=True,
        ),
        post_event_max_drawdown=metric,
        price_basis="unadjusted",
        stock_provenance=market_input.provenance,
        benchmark_provenance=None,
    )


def _source(company=None, **values):
    return SynthesisInput(
        company=company or _company(),
        analysis_date=date(2025, 2, 1),
        **values,
    )


def test_synthesis_retains_calculation_and_news_impact_metadata(monkeypatch):
    derived = DerivedMetric(
        metric_name="Revenue growth",
        calculation_kind="growth",
        value=Decimal("12"),
        unit="percent",
        currency=None,
        reporting_period="FY2025",
        reporting_scope="consolidated",
        formula="((current - previous) / previous) * 100",
        input_observations=(),
        status="valid",
        explanation="Growth is calculated from compatible validated period values.",
        comparison_type="year_over_year",
    )
    assessment = NewsAssessment(
        article_id="news-1",
        main_topic="Input cost pressure",
        category="industry",
        related_entities=("Acme Industries",),
        claims=(),
        potential_business_impact="Potential cost pressure from input prices.",
        impact_evidence=("Input prices increased.",),
        sentiment="positive",
        materiality="medium",
        relevance="high",
        relevance_reason="Relevant industry context.",
        model_relevance="high",
        time_sensitivity="near_term",
        supporting_evidence=("Input prices increased.",),
        confidence=0.8,
        uncertainty="The impact depends on supplier contracts.",
        validation_status="verified",
    )
    monkeypatch.setattr(
        "agents.synthesis_agent.generate_structured_response",
        lambda *_: json.dumps({"findings": []}),
    )
    result = synthesize_intelligence(
        _source(
            financial_analyses=(
                FinancialAnalysisResult(derived_metrics=(derived,)),
            ),
            news_search_results=(
                NewsSearchResult(articles=(_article(category="industry"),)),
            ),
            news_analyses=(NewsAnalysisResult(assessments=(assessment,)),),
        )
    )

    derived_reference = next(
        item
        for item in result.source_references
        if item.source_kind == "derived_financial_metric"
    )
    news_reference = next(
        item for item in result.source_references if item.source_kind == "news_assessment"
    )
    assert derived_reference.raw_metadata["calculation_kind"] == "growth"
    assert derived_reference.raw_metadata["comparison_type"] == "year_over_year"
    assessment_metadata = news_reference.raw_metadata["assessment"]
    assert assessment_metadata["potential_business_impact"] == assessment.potential_business_impact
    assert assessment_metadata["impact_evidence"] == assessment.impact_evidence


def test_financial_sources_agree_only_when_all_comparison_dimensions_match(monkeypatch):
    monkeypatch.setattr(
        "agents.synthesis_agent.generate_structured_response",
        lambda *_: pytest.fail("No LLM call is needed for deterministic financial agreement."),
    )
    result = synthesize_intelligence(
        _source(
            financial_extractions=(
                _financial_input(_financial(document_id="report-a")),
                _financial_input(_financial(document_id="report-b")),
            )
        )
    )

    agreement = next(item for item in result.findings if item.relationship == "agreement")
    assert agreement.title == "Reported values agree: Revenue"
    assert len(agreement.supporting_evidence) == 2
    assert len(agreement.source_references) == 2


def test_financial_conflicts_are_preserved_not_silently_selected():
    result = synthesize_intelligence(
        _source(
            financial_extractions=(
                _financial_input(_financial(document_id="report-a", value="120")),
                _financial_input(_financial(document_id="report-b", value="125")),
            )
        )
    )

    conflict = next(item for item in result.contradictions if "Conflicting reported" in item.title)
    assert len(conflict.contextual_evidence) == 2
    assert {ref.source_document_id for ref in result.source_references} == {
        "report-a",
        "report-b",
    }


@pytest.mark.parametrize(
    "second",
    [
        _financial(document_id="report-b", context="standalone"),
        _financial(document_id="report-b", unit="USD million", currency="USD"),
    ],
)
def test_financial_values_with_incompatible_scope_or_unit_are_unresolved(second):
    result = synthesize_intelligence(
        _source(
            financial_extractions=(
                _financial_input(_financial(document_id="report-a")),
                _financial_input(second),
            )
        )
    )

    assert not result.agreements
    assert not result.contradictions
    assert any("not directly comparable" in item.title for item in result.findings)


def test_different_reporting_periods_are_not_compared_as_conflicts():
    result = synthesize_intelligence(
        _source(
            financial_extractions=(
                _financial_input(_financial(document_id="report-a", period="Q1 FY2025")),
                _financial_input(_financial(document_id="report-b", period="FY2025")),
            )
        )
    )
    assert not result.agreements
    assert not result.contradictions
    assert not any("not directly comparable" in item.title for item in result.findings)
    assert len(result.source_references) == 2


def test_missing_financial_values_remain_missing_and_not_zero():
    observation = _financial(
        value=None,
        value_origin="missing",
        validation_status="missing",
    )
    result = synthesize_intelligence(
        _source(financial_extractions=(_financial_input(observation),))
    )
    gap = next(item for item in result.missing_information if "Value not reported" in item.title)
    reference = result.source_references[0]
    assert reference.value is None
    assert reference.value_origin == "missing"
    assert "not treated as zero" in gap.description


def test_normalized_values_keep_the_original_reported_amount_and_unit():
    observation = _financial(
        value="12000",
        unit="INR lakh",
        document_id="normalized-report",
    )
    normalized = NormalizedObservation(
        reference_id="normalized-ref-1",
        original=observation,
        normalized_value=Decimal("120"),
        normalized_unit="INR crore",
        unit_kind="currency",
        conversion_factor=Decimal("0.01"),
        currency="INR",
        period=NormalizedPeriod(
            original_text="Q1 FY2025",
            period_type="quarterly",
            basis="explicit",
            year=2025,
            quarter=1,
            status="valid",
        ),
        scope_type="consolidated",
        scope_label="consolidated",
        original_scope="consolidated",
        validation_status="valid",
    )
    result = synthesize_intelligence(
        _source(
            financial_normalizations=(
                FinancialNormalizationResult(observations=(normalized,)),
            )
        )
    )
    reference = result.source_references[0]
    assert reference.value == Decimal("12000")
    assert reference.value_text == "12000"
    assert reference.original_unit == "INR lakh"
    assert reference.normalized_value == Decimal("120")
    assert reference.unit == "INR crore"


@pytest.mark.parametrize(
    ("industry", "metric"),
    [
        ("banking", "Net interest margin"),
        ("IT", "Utilisation"),
        ("automotive", "Vehicle sales"),
        ("FMCG", "Distribution growth"),
        ("pharma", "Research expenditure"),
    ],
)
def test_synthesis_accepts_industry_specific_metrics_without_a_fixed_schema(
    industry, metric
):
    company = _company(name=f"{industry} Example", industry=industry)
    observation = _financial(metric=metric, document_id=f"{industry}-report")
    result = synthesize_intelligence(
        _source(
            company=company,
            financial_extractions=(_financial_input(observation),),
        )
    )
    assert result.source_references[0].title == metric
    assert result.company.industry == industry


def test_company_qualitative_and_industry_news_relationship_is_cited_and_capped(monkeypatch):
    def fake_response(prompt, schema):
        assert schema == SYNTHESIS_RESPONSE_SCHEMA
        batch = json.loads(prompt.split("Evidence batch:\n", 1)[1])
        qualitative = next(item for item in batch if item["engine"] == "qualitative")
        news = next(item for item in batch if item["engine"] == "news")
        return json.dumps(
            {
                "findings": [
                    {
                        "title": "Distribution expansion appears in both sources",
                        "description": "Management commentary and industry coverage describe distribution expansion.",
                        "category": "performance_driver",
                        "relationship": "agreement",
                        "supporting_evidence": [
                            {
                                "reference_id": qualitative["reference_id"],
                                "quote": qualitative["evidence"],
                            },
                            {
                                "reference_id": news["reference_id"],
                                "quote": news["evidence"].splitlines()[-1],
                            },
                        ],
                        "contradicting_evidence": [],
                        "contextual_evidence": [],
                        "confidence": "high",
                        "confidence_reason": "Two independent source types support the topic.",
                        "materiality": "high",
                        "materiality_reason": "The issue is described as important.",
                        "uncertainty": None,
                        "why_it_matters": "The two contexts may complement company reporting.",
                    }
                ]
            }
        )

    monkeypatch.setattr("agents.synthesis_agent.generate_structured_response", fake_response)
    result = synthesize_intelligence(
        _source(
            qualitative_analyses=(_qualitative(),),
            news_search_results=(NewsSearchResult(articles=(_article(),)),),
        )
    )
    finding = next(
        item for item in result.agreements
        if "Distribution expansion" in item.title
    )
    assert len(finding.supporting_evidence) == 2
    assert finding.confidence == "medium"
    assert finding.materiality == "unknown"
    assert finding.validation_status == "partially_verified"
    assert all(
        citation.quote in next(
            ref.evidence_text
            for ref in result.source_references
            if ref.reference_id == citation.reference_id
        )
        for citation in finding.supporting_evidence
    )


def test_synthesis_can_skip_local_llm_and_keep_deterministic_outputs(monkeypatch):
    monkeypatch.setattr(
        "agents.synthesis_agent.generate_structured_response",
        lambda *_: pytest.fail("LLM was disabled for this synthesis run."),
    )
    result = synthesize_intelligence(
        _source(
            financial_extractions=(_financial_input(_financial()),),
            qualitative_analyses=(_qualitative(),),
        ),
        use_llm=False,
    )
    assert result.source_references
    assert result.findings


def test_existing_qualitative_potential_contradiction_remains_unresolved():
    first = _qualitative()
    first_observation = first.observations[0]
    second_metadata = replace(
        first.metadata,
        document_id="qual-doc-2",
        original_filename="qual-report-2.pdf",
    )
    second_observation = replace(
        first_observation,
        observation_id="qual-2",
        document_id="qual-doc-2",
        claim="Distribution contracted during the quarter.",
        evidence_quote="Distribution contracted during the quarter.",
        sentiment="negative",
    )
    second = QualitativeAnalysisResult(
        metadata=second_metadata,
        observations=(second_observation,),
    )
    comparison = compare_qualitative_documents((first, second))
    result = synthesize_intelligence(
        _source(
            qualitative_analyses=(first, second),
            qualitative_comparisons=(comparison,),
        )
    )

    finding = next(
        item for item in result.findings
        if item.title == "Potential qualitative contradiction: distribution"
    )
    assert finding.relationship == "unresolved"
    assert finding.validation_status == "partially_verified"
    assert len(finding.contextual_evidence) == 2
    assert "does not adjudicate" in finding.uncertainty


def test_ungrounded_numbers_and_nonverbatim_quotes_are_rejected(monkeypatch):
    def fake_response(prompt, schema):
        assert schema["type"] == "object"
        batch = json.loads(prompt.split("Evidence batch:\n", 1)[1])
        qualitative = next(item for item in batch if item["engine"] == "qualitative")
        news = next(item for item in batch if item["engine"] == "news")
        return json.dumps(
            {
                "findings": [
                    {
                        "title": "Unsupported 2040 forecast",
                        "description": "The company will reach 2040 units.",
                        "category": "performance",
                        "relationship": "complementary",
                        "supporting_evidence": [
                            {
                                "reference_id": qualitative["reference_id"],
                                "quote": "A quote not present in the report.",
                            }
                        ],
                        "contradicting_evidence": [
                            {
                                "reference_id": "fabricated-reference",
                                "quote": "Unsupported context.",
                            }
                        ],
                        "contextual_evidence": [
                            {
                                "reference_id": news["reference_id"],
                                "quote": news["evidence"].splitlines()[-1],
                            }
                        ],
                        "confidence": "high",
                        "confidence_reason": "There are two references.",
                        "materiality": "medium",
                        "materiality_reason": "It sounds important.",
                        "uncertainty": None,
                        "why_it_matters": "It may affect the business.",
                    }
                ]
            }
        )

    monkeypatch.setattr("agents.synthesis_agent.generate_structured_response", fake_response)
    result = synthesize_intelligence(
        _source(
            qualitative_analyses=(_qualitative(),),
            news_search_results=(NewsSearchResult(articles=(_article(),)),),
        )
    )
    assert not any("Unsupported" in item.title for item in result.findings)
    assert any("not an exact source excerpt" in warning for warning in result.warnings)
    assert any("Unknown evidence reference" in warning for warning in result.warnings)


def test_ungrounded_numeric_claim_is_rejected_with_verbatim_quotes(monkeypatch):
    def fake_response(prompt, _schema):
        assert _schema["type"] == "object"
        batch = json.loads(prompt.split("Evidence batch:\n", 1)[1])
        qualitative = next(item for item in batch if item["engine"] == "qualitative")
        news = next(item for item in batch if item["engine"] == "news")
        return json.dumps(
            {
                "findings": [
                    {
                        "title": "Production reached 2040 units",
                        "description": "The cited reports establish production of 2040 units.",
                        "category": "production",
                        "relationship": "complementary",
                        "supporting_evidence": [
                            {
                                "reference_id": qualitative["reference_id"],
                                "quote": qualitative["evidence"],
                            }
                        ],
                        "contradicting_evidence": [],
                        "contextual_evidence": [
                            {
                                "reference_id": news["reference_id"],
                                "quote": news["evidence"].splitlines()[-1],
                            }
                        ],
                        "confidence": "high",
                        "confidence_reason": "Two sources describe the company.",
                        "materiality": "unknown",
                        "materiality_reason": "No financial scale is provided.",
                        "uncertainty": None,
                        "why_it_matters": "The reports should be reconciled.",
                    }
                ]
            }
        )

    monkeypatch.setattr("agents.synthesis_agent.generate_structured_response", fake_response)
    result = synthesize_intelligence(
        _source(
            qualitative_analyses=(_qualitative(),),
            news_search_results=(NewsSearchResult(articles=(_article(),)),),
        )
    )
    assert not any("2040" in item.title for item in result.findings)
    assert any("unsupported numeric token" in warning for warning in result.warnings)


def test_malformed_local_model_response_is_explicit_and_nonfatal(monkeypatch):
    monkeypatch.setattr(
        "agents.synthesis_agent.generate_structured_response",
        lambda *_: "{not json",
    )
    result = synthesize_intelligence(
        _source(
            qualitative_analyses=(_qualitative(),),
            news_search_results=(NewsSearchResult(articles=(_article(),)),),
        )
    )
    assert any("Malformed synthesis JSON" in warning for warning in result.warnings)
    assert any(ref.engine == "qualitative" for ref in result.source_references)
    assert any(ref.engine == "news" for ref in result.source_references)


def test_complementary_qualitative_and_market_evidence_is_retained(monkeypatch):
    def fake_response(prompt, _schema):
        assert _schema["type"] == "object"
        batch = json.loads(prompt.split("Evidence batch:\n", 1)[1])
        qualitative = next(item for item in batch if item["engine"] == "qualitative")
        market = next(item for item in batch if item["engine"] == "market")
        return json.dumps(
            {
                "findings": [
                    {
                        "title": "Business commentary and market data provide different context",
                        "description": "Management describes distribution expansion while the market metric records a separate trading window.",
                        "category": "complementary_context",
                        "relationship": "complementary",
                        "supporting_evidence": [
                            {
                                "reference_id": qualitative["reference_id"],
                                "quote": qualitative["evidence"],
                            }
                        ],
                        "contradicting_evidence": [],
                        "contextual_evidence": [
                            {
                                "reference_id": market["reference_id"],
                                "quote": market["evidence"],
                            }
                        ],
                        "confidence": "medium",
                        "confidence_reason": "Each cited record is validated but describes a different type of evidence.",
                        "materiality": "unknown",
                        "materiality_reason": "The evidence does not establish financial impact.",
                        "uncertainty": "The evidence windows are not directly comparable.",
                        "why_it_matters": "The qualitative and market records should be read in their own context.",
                    }
                ]
            }
        )

    monkeypatch.setattr("agents.synthesis_agent.generate_structured_response", fake_response)
    result = synthesize_intelligence(
        _source(
            qualitative_analyses=(_qualitative(),),
            market_metrics=(_market_metric(),),
        )
    )
    finding = next(item for item in result.complementary_observations)
    assert len(finding.supporting_evidence) == 1
    assert len(finding.contextual_evidence) == 1


def test_llm_financial_relationship_with_different_periods_is_downgraded(monkeypatch):
    def fake_response(prompt, _schema):
        assert _schema["type"] == "object"
        batch = json.loads(prompt.split("Evidence batch:\n", 1)[1])
        financial = [item for item in batch if item["engine"] == "financial"]
        qualitative = next(item for item in batch if item["engine"] == "qualitative")
        return json.dumps(
            {
                "findings": [
                    {
                        "title": "Revenue disclosures disagree",
                        "description": "The cited revenue disclosures appear to conflict.",
                        "category": "financial_performance",
                        "relationship": "contradiction",
                        "supporting_evidence": [
                            {
                                "reference_id": financial[0]["reference_id"],
                                "quote": financial[0]["evidence"],
                            }
                        ],
                        "contradicting_evidence": [
                            {
                                "reference_id": financial[1]["reference_id"],
                                "quote": financial[1]["evidence"],
                            }
                        ],
                        "contextual_evidence": [
                            {
                                "reference_id": qualitative["reference_id"],
                                "quote": qualitative["evidence"],
                            }
                        ],
                        "confidence": "high",
                        "confidence_reason": "The evidence appears to differ.",
                        "materiality": "unknown",
                        "materiality_reason": "No financial impact is established.",
                        "uncertainty": None,
                        "why_it_matters": "The periods should be confirmed before interpretation.",
                    }
                ]
            }
        )

    monkeypatch.setattr("agents.synthesis_agent.generate_structured_response", fake_response)
    result = synthesize_intelligence(
        _source(
            financial_extractions=(
                _financial_input(_financial(document_id="report-a", period="Q1 FY2025")),
                _financial_input(_financial(document_id="report-b", period="FY2025", value="125")),
            ),
            qualitative_analyses=(_qualitative(),),
        )
    )
    assert not result.contradictions
    finding = next(
        item for item in result.findings
        if item.title == "Revenue disclosures disagree"
    )
    assert finding.relationship == "unresolved"
    assert "downgraded" in " ".join(finding.warnings)


def test_news_and_market_provenance_and_temporal_causality_guard(monkeypatch):
    def fake_response(prompt, schema):
        assert schema["type"] == "object"
        batch = json.loads(prompt.split("Evidence batch:\n", 1)[1])
        market = next(item for item in batch if item["engine"] == "market")
        news = next(item for item in batch if item["engine"] == "news")
        return json.dumps(
            {
                "findings": [
                    {
                        "title": "News caused market gains",
                        "description": "The news caused the reported market movement.",
                        "category": "market_event",
                        "relationship": "complementary",
                        "supporting_evidence": [],
                        "contradicting_evidence": [],
                        "contextual_evidence": [
                            {
                                "reference_id": market["reference_id"],
                                "quote": market["evidence"],
                            },
                            {
                                "reference_id": news["reference_id"],
                                "quote": news["evidence"].splitlines()[-1],
                            },
                        ],
                        "confidence": "high",
                        "confidence_reason": "The dates are close.",
                        "materiality": "high",
                        "materiality_reason": "The movement seems large.",
                        "uncertainty": None,
                        "why_it_matters": "The event could affect prices.",
                    }
                ]
            }
        )

    monkeypatch.setattr("agents.synthesis_agent.generate_structured_response", fake_response)
    article = _article(category="industry")
    result = synthesize_intelligence(
        _source(
            market_metrics=(_market_metric(),),
            news_search_results=(NewsSearchResult(articles=(article,)),),
        )
    )
    market_ref = next(ref for ref in result.source_references if ref.engine == "market")
    news_ref = next(ref for ref in result.source_references if ref.engine == "news")
    assert market_ref.market_provenance.provider == "fixture-market"
    assert news_ref.published_at == article.published_at
    assert news_ref.retrieved_at == article.retrieved_at
    assert news_ref.raw_metadata["article"] == {"record": "fixture"}
    assert not any("caused market" in item.title for item in result.findings)
    assert any("Causal claims" in warning for warning in result.warnings)


def test_market_news_association_is_optional_and_noncausal(monkeypatch):
    monkeypatch.setattr(
        "agents.synthesis_agent.generate_structured_response",
        lambda *_: json.dumps({"findings": []}),
    )
    article = _article(
        article_id="earnings-news",
        category="company",
        description="Quarterly earnings were announced.",
        related_ticker="ACME",
        company_identifier="acme-id",
    )
    result = synthesize_intelligence(
        _source(
            market_event_analyses=(_market_event_analysis(),),
            news_search_results=(NewsSearchResult(articles=(article,)),),
        )
    )
    assert len(result.market_news_associations) == 1
    association = result.market_news_associations[0]
    assert association.day_offset == 1
    assert "company_identifier" in association.match_basis
    assert "topic" in association.match_basis
    assert association.causal_relationship_established is False

    limited = synthesize_intelligence(
        _source(
            market_news_max_days=0,
            market_event_analyses=(_market_event_analysis(),),
            news_search_results=(NewsSearchResult(articles=(article,)),),
        )
    )
    assert not limited.market_news_associations


def test_duplicate_article_provenance_and_missing_engine_outputs_are_exposed():
    first = _article(article_id="news-a")
    second = _article(article_id="news-b")
    from models.news import DuplicateDecision

    search = NewsSearchResult(
        articles=(first, second),
        duplicates=(
            DuplicateDecision(
                status="probable_duplicate",
                article_ids=("news-a", "news-b"),
                rationale="Same title and close publication times.",
                original_records=(first, second),
            ),
        ),
    )
    result = synthesize_intelligence(
        _source(
            news_search_results=(search,),
            engine_failures=(
                SynthesisEngineFailure(
                    engine="market",
                    code="provider_unavailable",
                    message="Market provider was unavailable.",
                ),
            ),
        )
    )
    news_refs = [ref for ref in result.source_references if ref.source_kind == "news_article"]
    assert len(news_refs) == 2
    assert news_refs[0].independence_key == news_refs[1].independence_key
    assert result.engine_coverage[2].status == "failed"
    assert any(item.engine == "financial" and item.status == "missing" for item in result.engine_coverage)
    assert any(item.engine == "market" and "provider_unavailable" in ";".join(item.errors) for item in result.engine_coverage)
    assert any("duplicate_records" in ref.raw_metadata for ref in news_refs)


def test_exact_duplicate_news_decisions_and_optional_fields_are_preserved():
    first = _article(
        article_id="exact-news",
        description=None,
        published_at=None,
    )
    second = _article(article_id="exact-news-copy")
    from models.news import DuplicateDecision

    result = synthesize_intelligence(
        _source(
            news_search_results=(
                NewsSearchResult(
                    articles=(first,),
                    duplicates=(
                        DuplicateDecision(
                            status="exact_duplicate",
                            article_ids=(first.article_id, second.article_id),
                            rationale="Canonical URLs match.",
                            original_records=(first, second),
                        ),
                    ),
                ),
            )
        )
    )
    reference = next(item for item in result.source_references if item.source_kind == "news_article")
    assert reference.description.startswith("industry:")
    assert reference.published_at is None
    assert reference.retrieved_at == first.retrieved_at
    assert reference.raw_metadata["duplicate_decisions"][0]["status"] == "exact_duplicate"
    assert len(reference.raw_metadata["duplicate_records"]) == 2


def test_company_specific_news_for_another_ticker_is_excluded():
    unrelated = _article(
        article_id="other-company",
        category="company",
        related_ticker="OTHER",
        company_identifier="other-id",
    )
    result = synthesize_intelligence(
        _source(news_search_results=(NewsSearchResult(articles=(unrelated,)),))
    )
    assert not result.source_references
    assert any("did not match the selected company" in warning for warning in result.warnings)


def test_macroeconomic_news_category_is_preserved_without_company_attribution():
    article = _article(
        article_id="macro-news",
        category="macroeconomic",
        description="The central bank announced a policy-rate decision.",
    )
    result = synthesize_intelligence(
        _source(news_search_results=(NewsSearchResult(articles=(article,)),))
    )
    reference = result.source_references[0]
    assert reference.news_category == "macroeconomic"
    assert reference.company_identifier is None
    assert reference.association_reason is None


def test_engine_failure_does_not_discard_successful_financial_sources():
    result = synthesize_intelligence(
        _source(
            financial_extractions=(_financial_input(_financial()),),
            engine_failures=(
                SynthesisEngineFailure(
                    engine="news",
                    message="No API key configured.",
                    code="missing_api_key",
                ),
            ),
        )
    )
    assert any(ref.engine == "financial" for ref in result.source_references)
    assert result.engine_coverage[0].status == "available"
    assert result.engine_coverage[3].status == "failed"
    assert any("news: missing_api_key" in error for error in result.errors)


def test_empty_input_reports_coverage_without_calling_model(monkeypatch):
    monkeypatch.setattr(
        "agents.synthesis_agent.generate_structured_response",
        lambda *_: pytest.fail("Empty synthesis must not call the local model."),
    )
    result = synthesize_intelligence(_source())
    assert result.data_quality.level == "empty"
    assert not result.source_references
    assert len(result.missing_information) == 4
    assert len(result.open_questions) == 4
    assert all(item.status == "missing" for item in result.engine_coverage)
