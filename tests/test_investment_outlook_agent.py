import json
from datetime import date
from decimal import Decimal

import pytest

from agents.investment_outlook_agent import (
    OUTLOOK_NARRATIVE_SCHEMA,
    assess_investment_outlook,
)
from models.investment_outlook import OutlookScoringConfig
from models.synthesis import (
    SynthesisCitation,
    SynthesisCompany,
    SynthesisDataQuality,
    SynthesisEvidenceReference,
    SynthesisFinding,
    SynthesisResult,
)


def _reference(
    reference_id="financial-growth",
    *,
    engine="financial",
    source_kind="derived_financial_metric",
    title="Revenue growth",
    description="Revenue growth: 12 percent.",
    evidence="Revenue increased by 12%.",
    metric_key="revenue growth",
    value=Decimal("12"),
    validation_status="verified",
    confidence=None,
    materiality="high",
    independence_key=None,
    news_category=None,
    raw_metadata=None,
):
    return SynthesisEvidenceReference(
        reference_id=reference_id,
        engine=engine,
        source_kind=source_kind,
        source_reference=reference_id,
        title=title,
        description=description,
        evidence_text=evidence,
        metric_key=metric_key,
        value=value,
        value_text=str(value) if value is not None else None,
        validation_status=validation_status,
        confidence=confidence,
        materiality=materiality,
        independence_key=independence_key or reference_id,
        news_category=news_category,
        raw_metadata=raw_metadata or {},
    )


def _synthesis(*references, findings=(), analysis_date=date(2025, 2, 1)):
    company = SynthesisCompany(
        name="Northwind Renewables",
        industry="renewable energy",
        country="India",
    )
    return SynthesisResult(
        company=company,
        analysis_date=analysis_date,
        reporting_period="FY2025",
        engine_coverage=(),
        data_quality=SynthesisDataQuality(
            level="moderate",
            explanation="Synthetic test evidence.",
            verified_references=sum(
                item.validation_status == "verified" for item in references
            ),
            unverified_references=sum(
                item.validation_status != "verified" for item in references
            ),
            available_engines=tuple(dict.fromkeys(item.engine for item in references)),
            missing_engines=(),
        ),
        source_references=tuple(references),
        findings=tuple(findings),
        missing_information=(),
    )


def _finding(
    *,
    finding_id="conflict-1",
    relationship="contradiction",
    supporting=("financial-growth",),
    contradicting=("financial-growth-down",),
    category="performance",
):
    return SynthesisFinding(
        finding_id=finding_id,
        title="Growth evidence conflicts",
        description="Sources report different growth directions.",
        category=category,
        relationship=relationship,
        related_entity="Northwind Renewables",
        reporting_period="FY2025",
        observation_date=None,
        supporting_evidence=tuple(
            SynthesisCitation(reference_id=item, quote="Revenue increased by 12%.")
            for item in supporting
        ),
        contradicting_evidence=tuple(
            SynthesisCitation(reference_id=item, quote="Revenue declined by 3%.")
            for item in contradicting
        ),
        contextual_evidence=(),
        confidence="medium",
        confidence_reason="Conflicting records.",
        materiality="medium",
        materiality_reason="The metric is material.",
        uncertainty="The reporting scopes differ.",
        why_it_matters="Growth should be interpreted cautiously.",
        validation_status="partially_verified",
    )


def test_company_agnostic_growth_scores_and_single_dimension_is_not_directional():
    source = _synthesis(
        _reference(
            title="Solar capacity growth",
            metric_key="solar capacity growth",
            description="Solar capacity growth: 12 percent.",
        )
    )
    result = assess_investment_outlook(
        source, OutlookScoringConfig(generate_narrative=False)
    )

    growth = next(item for item in result.dimensions if item.dimension == "growth")
    assert growth.score is not None and growth.score > 50
    assert result.available_dimensions == ("growth",)
    assert result.coverage > 0
    assert result.classification == "neutral"
    assert sum(result.effective_dimension_weights.values()) == pytest.approx(1.0)
    assert any("sole available dimension" in warning for warning in result.warnings)


def test_unqualified_absolute_revenue_does_not_create_a_directional_score():
    source = _synthesis(
        _reference(
            title="Revenue",
            metric_key="revenue",
            value=Decimal("500"),
            description="Revenue was 500 crore.",
            evidence="Revenue was 500 crore.",
        )
    )
    result = assess_investment_outlook(
        source, OutlookScoringConfig(generate_narrative=False)
    )
    assert result.overall_score is None
    assert result.classification == "insufficient_evidence"
    assert result.coverage == 0


def test_same_independence_group_does_not_gain_weight_from_duplicate_records():
    single = _synthesis(
        _reference(independence_key="same-report"),
    )
    duplicated = _synthesis(
        _reference(independence_key="same-report"),
        _reference("copy", independence_key="same-report"),
    )
    config = OutlookScoringConfig(generate_narrative=False)
    single_score = assess_investment_outlook(single, config).dimensions[1].score
    duplicate_score = assess_investment_outlook(duplicated, config).dimensions[1].score
    assert duplicate_score == single_score


def test_conflicting_synthesis_finding_dampens_dimension_and_marks_mixed():
    positive = _reference()
    negative = _reference(
        "financial-growth-down",
        title="Revenue growth",
        description="Revenue growth: -3 percent.",
        evidence="Revenue declined by 3%.",
        value=Decimal("-3"),
    )
    source = _synthesis(
        positive,
        negative,
        findings=(_finding(),),
    )
    result = assess_investment_outlook(
        source, OutlookScoringConfig(generate_narrative=False)
    )
    growth = next(item for item in result.dimensions if item.dimension == "growth")
    assert growth.unresolved_conflicts == 1
    assert growth.classification == "mixed"
    assert 40 < growth.score < 60


def test_configurable_weights_renormalize_only_available_dimensions():
    references = (
        _reference(),
        _reference(
            "profit-1",
            title="Operating profit margin",
            metric_key="operating profit margin",
            source_kind="financial_observation",
            value=Decimal("10"),
            description="Operating profit margin is 10%.",
        ),
        _reference(
            "management-1",
            engine="qualitative",
            source_kind="qualitative_observation",
            title="Management commentary",
            metric_key=None,
            value=None,
            raw_metadata={"sentiment": "positive"},
        ),
    )
    weights = {
        "financial_health": 0.1,
        "growth": 0.4,
        "profitability": 0.2,
        "management": 0.1,
        "market_performance": 0.1,
        "external_environment": 0.1,
    }
    config = OutlookScoringConfig(
        dimension_weights=weights,
        generate_narrative=False,
        allow_dominant_dimension=True,
        dominant_dimension_justification="Growth is the principal project objective.",
    )
    result = assess_investment_outlook(_synthesis(*references), config)
    assert result.effective_dimension_weights["growth"] == pytest.approx(4 / 7)
    assert sum(result.effective_dimension_weights.values()) == pytest.approx(1.0)


def test_news_sentiment_alone_is_not_used_as_external_impact():
    news = _reference(
        "macro-news",
        engine="news",
        source_kind="news_assessment",
        title="Inflation update",
        metric_key=None,
        value=None,
        news_category="macroeconomic",
        raw_metadata={
            "assessment": {
                "sentiment": "negative",
                "potential_business_impact": None,
            }
        },
    )
    result = assess_investment_outlook(
        _synthesis(news), OutlookScoringConfig(generate_narrative=False)
    )
    assert result.dimensions[-1].score is None


def test_explicit_news_impact_produces_cited_risk_without_using_sentiment():
    news = _reference(
        "macro-news",
        engine="news",
        source_kind="news_assessment",
        title="Inflation update",
        description="Potential cost pressure from higher input prices.",
        evidence="Input prices increased.",
        metric_key=None,
        value=None,
        news_category="macroeconomic",
        raw_metadata={
            "assessment": {
                "sentiment": "positive",
                "potential_business_impact": "Potential cost pressure from higher input prices.",
                "uncertainty": "The impact depends on contract terms.",
            }
        },
    )
    result = assess_investment_outlook(
        _synthesis(news), OutlookScoringConfig(generate_narrative=False)
    )
    external = next(
        item for item in result.dimensions if item.dimension == "external_environment"
    )
    assert external.score is not None and external.score < 50
    risk = result.risks_and_opportunities[0]
    assert risk.kind == "risk"
    assert risk.is_interpretation
    assert risk.citations


def test_qualitative_risk_is_preserved_with_claim_type_and_source_citation():
    qualitative = _reference(
        "risk-claim",
        engine="qualitative",
        source_kind="qualitative_observation",
        title="Risks",
        description="Supply interruptions may constrain production.",
        evidence="Supply interruptions may constrain production.",
        metric_key=None,
        value=None,
        raw_metadata={
            "sentiment": "negative",
            "claim_type": "management_statement",
        },
    )
    result = assess_investment_outlook(
        _synthesis(qualitative), OutlookScoringConfig(generate_narrative=False)
    )
    issue = result.risks_and_opportunities[0]
    assert issue.kind == "risk"
    assert issue.claim_type == "management_statement"
    assert issue.citations[0].quote == qualitative.evidence_text


def test_narrative_is_cited_and_cannot_modify_deterministic_score(monkeypatch):
    source = _synthesis(_reference())

    def fake_response(prompt, schema):
        assert schema == OUTLOOK_NARRATIVE_SCHEMA
        assert "Evidence records:" in prompt
        return json.dumps(
            {
                "summary": {
                    "statement": "Revenue growth is reported.",
                    "citations": [
                        {
                            "reference_id": "financial-growth",
                            "quote": "Revenue increased by 12%.",
                        }
                    ],
                },
                "supporting_arguments": [],
                "opposing_arguments": [],
                "score": 100,
                "classification": "bullish",
            }
        )

    monkeypatch.setattr(
        "agents.investment_outlook_agent.generate_structured_response",
        fake_response,
    )
    result = assess_investment_outlook(source)
    assert result.narrative is not None
    assert result.narrative.summary is not None
    assert result.narrative.summary.citations[0].reference_id == "financial-growth"
    assert result.overall_score != 100


@pytest.mark.parametrize(
    ("direction", "expected"),
    [(Decimal("8"), "bullish"), (Decimal("-8"), "bearish")],
)
def test_classification_uses_configured_directional_thresholds(
    direction, expected
):
    references = (
        _reference(
            value=direction,
            description=f"Revenue growth: {direction} percent.",
            evidence=f"Revenue changed by {direction}%.",
        ),
        _reference(
            "management-1",
            engine="qualitative",
            source_kind="qualitative_observation",
            title="Management commentary",
            metric_key=None,
            value=None,
            confidence=1.0,
            raw_metadata={"sentiment": "positive" if direction > 0 else "negative"},
        ),
        _reference(
            "market-return",
            engine="market",
            source_kind="market_metric",
            title="Cumulative return",
            metric_key="cumulative return",
            value=float(direction),
        ),
    )
    config = OutlookScoringConfig(
        neutral_prior_weight=0.1,
        minimum_confidence_for_directional_classification=0.0,
        generate_narrative=False,
    )
    result = assess_investment_outlook(_synthesis(*references), config)
    assert result.classification == expected


def test_non_directional_market_metrics_do_not_score_market_performance():
    volume = _reference(
        "volume",
        engine="market",
        source_kind="market_metric",
        title="Reaction-session volume multiple",
        metric_key="reaction-session volume multiple",
        value=Decimal("3"),
    )
    result = assess_investment_outlook(
        _synthesis(volume), OutlookScoringConfig(generate_narrative=False)
    )
    assert next(
        item for item in result.dimensions if item.dimension == "market_performance"
    ).score is None


def test_unsupported_numeric_narrative_is_rejected(monkeypatch):
    source = _synthesis(_reference())
    monkeypatch.setattr(
        "agents.investment_outlook_agent.generate_structured_response",
        lambda *_: json.dumps(
            {
                "summary": {
                    "statement": "Revenue growth will reach 99%.",
                    "citations": [
                        {
                            "reference_id": "financial-growth",
                            "quote": "Revenue increased by 12%.",
                        }
                    ],
                },
                "supporting_arguments": [],
                "opposing_arguments": [],
            }
        ),
    )
    result = assess_investment_outlook(source)
    assert result.narrative is None
    assert result.narrative_status == "rejected"
    assert any("summary was rejected" in warning for warning in result.warnings)


def test_malformed_narrative_response_does_not_block_scores(monkeypatch):
    source = _synthesis(_reference())
    monkeypatch.setattr(
        "agents.investment_outlook_agent.generate_structured_response",
        lambda *_: "not JSON",
    )
    result = assess_investment_outlook(source)
    assert result.overall_score is not None
    assert result.narrative is None
    assert result.narrative_status == "rejected"


def test_unavailable_local_model_does_not_block_scores(monkeypatch):
    source = _synthesis(_reference())

    def fail_model(*_):
        raise OSError("Ollama is unavailable")

    monkeypatch.setattr(
        "agents.investment_outlook_agent.generate_structured_response",
        fail_model,
    )
    result = assess_investment_outlook(source)
    assert result.overall_score is not None
    assert result.narrative is None
    assert result.narrative_status == "unavailable"
    assert any("Ollama is unavailable" in warning for warning in result.warnings)


def test_dominant_dimension_requires_explicit_justification():
    with pytest.raises(ValueError, match="explicit permission and justification"):
        OutlookScoringConfig(
            dimension_weights={
                "financial_health": 0.1,
                "growth": 0.5,
                "profitability": 0.1,
                "management": 0.1,
                "market_performance": 0.1,
                "external_environment": 0.1,
            }
        )
