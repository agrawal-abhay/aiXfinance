import json
import re
from datetime import date
from decimal import Decimal

import pytest

from agents.qualitative_agent import (
    analyze_qualitative_document,
    compare_qualitative_documents,
)
from ingestion.document import (
    DocumentSection,
    ExtractedTable,
    IngestedDocument,
    SourceLocation,
)
from models.financial import FinancialObservation
from models.qualitative import (
    QualitativeAnalysisResult,
    QualitativeDocumentMetadata,
    QualitativeObservation,
    ResolvedQualitativeMetadata,
)


def _document(text, *, document_id="doc-1", filename="report.txt", company=None):
    sections = (
        [
            DocumentSection(
                text=text,
                location=SourceLocation(
                    location_type="paragraph",
                    location_value="paragraph-1",
                    paragraph_index=1,
                ),
            )
        ]
        if text
        else []
    )
    return IngestedDocument(
        document_id=document_id,
        original_filename=filename,
        file_type="txt",
        extracted_text=text,
        sections=sections,
        company=company,
    )


def _source_id(prompt):
    match = re.search(r"SOURCE_ID: ([^\r\n]+)", prompt)
    assert match is not None
    return match.group(1)


def _item(prompt, **overrides):
    quote = overrides.pop("evidence_quote", "Management expects capacity expansion.")
    item = {
        "source_id": _source_id(prompt),
        "category": "opportunities",
        "subcategory": "capacity expansion",
        "claim": quote,
        "evidence_quote": quote,
        "claim_type": "management_statement",
        "sentiment": "positive",
        "materiality": "medium",
        "confidence": 0.85,
        "speaker": None,
        "related_financial_observation_ids": [],
    }
    item.update(overrides)
    return item


def _install_response(monkeypatch, response):
    prompts = []

    def fake_response(prompt, schema):
        prompts.append(prompt)
        assert schema["type"] == "object"
        answer = response(prompt) if callable(response) else response
        return answer if isinstance(answer, str) else json.dumps(answer)

    monkeypatch.setattr(
        "agents.qualitative_agent.generate_structured_response",
        fake_response,
    )
    return prompts


def _one_observation_result(
    *,
    document_id,
    company_identifier="ACME",
    company_name="Acme Ltd",
    reporting_period="FY2025",
    publication_date=date(2026, 1, 1),
    scope="consolidated",
    claim="We target 20% revenue growth.",
    category="outlook_guidance",
    subcategory="revenue guidance",
    claim_type="management_statement",
    sentiment="unclear",
):
    metadata = ResolvedQualitativeMetadata(
        company_name=company_name,
        company_identifier=company_identifier,
        ticker=None,
        document_type="quarterly_report",
        document_type_source="explicit",
        reporting_period=reporting_period,
        publication_date=publication_date,
        financial_year=None,
        quarter=None,
        scope=scope,
        document_id=document_id,
        original_filename=f"{document_id}.txt",
    )
    observation = QualitativeObservation(
        observation_id=f"observation-{document_id}",
        company_identifier=company_identifier,
        document_id=document_id,
        document_type="quarterly_report",
        reporting_period=reporting_period,
        category=category,
        subcategory=subcategory,
        claim=claim,
        evidence_quote=claim,
        source_id="text-0001-01",
        source_location=SourceLocation(
            location_type="paragraph",
            location_value=f"{document_id}-paragraph",
            paragraph_index=1,
        ),
        speaker="Management",
        claim_type=claim_type,
        sentiment=sentiment,
        materiality="medium",
        confidence=0.8,
        validation_status="verified",
    )
    return QualitativeAnalysisResult(metadata=metadata, observations=(observation,))


@pytest.mark.parametrize(
    ("filename", "text", "expected"),
    [
        ("annual.pdf", "Annual report for the financial year.", "annual_report"),
        ("q-report.pdf", "Quarterly report for Q1.", "quarterly_report"),
        (
            "slides.pdf",
            "Investor presentation and strategy overview.",
            "investor_presentation",
        ),
        (
            "call.txt",
            "Earnings call transcript with management.",
            "earnings_call_transcript",
        ),
    ],
)
def test_classifies_supported_document_types_conservatively(
    monkeypatch,
    filename,
    text,
    expected,
):
    _install_response(monkeypatch, {"observations": []})

    result = analyze_qualitative_document(_document(text, filename=filename))

    assert result.metadata.document_type == expected
    assert result.metadata.document_type_source == "heuristic"


def test_explicit_metadata_overrides_document_and_heuristics(monkeypatch):
    _install_response(monkeypatch, {"observations": []})
    document = _document(
        "Annual report text.",
        filename="annual-report.pdf",
        company="Document Company",
    )
    metadata = QualitativeDocumentMetadata(
        company_name="Caller Company",
        company_identifier="CALLER",
        document_type="investor_presentation",
        reporting_period="Q2 FY2026",
        publication_date=date(2026, 8, 1),
        financial_year="FY2026",
        quarter="Q2",
        scope="standalone",
    )

    result = analyze_qualitative_document(document, metadata=metadata)

    assert result.metadata.company_name == "Caller Company"
    assert result.metadata.company_identifier == "CALLER"
    assert result.metadata.document_type == "investor_presentation"
    assert result.metadata.document_type_source == "explicit"
    assert result.metadata.reporting_period == "Q2 FY2026"
    assert result.metadata.publication_date == date(2026, 8, 1)
    assert result.metadata.scope == "standalone"


def test_ambiguous_document_type_and_missing_metadata_are_exposed(monkeypatch):
    _install_response(monkeypatch, {"observations": []})

    result = analyze_qualitative_document(
        _document("Annual report and quarterly report references.")
    )

    assert result.metadata.document_type == "unknown"
    assert result.metadata.company_name is None
    assert result.metadata.publication_date is None
    assert any("ambiguous" in warning for warning in result.warnings)
    assert any("Company name is unavailable" in warning for warning in result.warnings)


def test_explicit_unknown_document_type_takes_precedence(monkeypatch):
    _install_response(monkeypatch, {"observations": []})
    result = analyze_qualitative_document(
        _document("Annual report."),
        metadata=QualitativeDocumentMetadata(document_type="unknown"),
    )

    assert result.metadata.document_type == "unknown"
    assert result.metadata.document_type_source == "explicit"


def test_verifies_exact_quote_and_preserves_source_location(monkeypatch):
    quote = "We expect to expand capacity next year."
    _install_response(
        monkeypatch,
        lambda _prompt: {"observations": [_item(_prompt, evidence_quote=quote)]},
    )
    document = _document(f"CEO: {quote}")
    result = analyze_qualitative_document(
        document,
        metadata=QualitativeDocumentMetadata(
            document_type="quarterly_report",
            company_identifier="ACME",
            reporting_period="Q1 FY2026",
        ),
    )

    observation = result.observations[0]
    assert observation.validation_status == "verified"
    assert observation.evidence_quote == quote
    assert observation.source_location == document.sections[0].location
    assert observation.source_id.startswith("text-")
    assert observation.claim_type == "management_statement"


def test_earnings_call_speaker_is_kept_only_when_present_in_source(monkeypatch):
    quote = "Analyst 1: Why did margins decline?"
    _install_response(
        monkeypatch,
        lambda prompt: {
            "observations": [
                _item(
                    prompt,
                    category="uncertainties_concerns",
                    subcategory="margin question",
                    evidence_quote=quote,
                    claim_type="analyst_question",
                    sentiment="negative",
                    speaker="Analyst 1",
                )
            ]
        },
    )
    result = analyze_qualitative_document(
        _document(quote, filename="call.txt"),
        metadata=QualitativeDocumentMetadata(
            document_type="earnings_call_transcript",
            company_name="Acme Ltd",
        ),
    )

    observation = result.observations[0]
    assert observation.speaker == "Analyst 1"
    assert observation.claim_type == "analyst_question"
    assert observation.validation_status == "verified"
    assert observation.sentiment == "unclear"


def test_speaker_name_elsewhere_in_context_does_not_verify_attribution(monkeypatch):
    quote = "Management plans to expand capacity."
    _install_response(
        monkeypatch,
        lambda prompt: {
            "observations": [
                _item(
                    prompt,
                    evidence_quote=quote,
                    speaker="CEO",
                )
            ]
        },
    )
    result = analyze_qualitative_document(
        _document(f"CEO: Revenue declined. {quote}"),
        metadata=QualitativeDocumentMetadata(
            document_type="earnings_call_transcript",
        ),
    )

    observation = result.observations[0]
    assert observation.speaker is None
    assert observation.validation_status == "ambiguous"


def test_invented_speaker_is_cleared_and_observation_marked_ambiguous(monkeypatch):
    quote = "Management expects demand to improve."
    _install_response(
        monkeypatch,
        lambda prompt: {
            "observations": [
                _item(prompt, evidence_quote=quote, speaker="Chief Executive")
            ]
        },
    )
    result = analyze_qualitative_document(
        _document(quote),
        metadata=QualitativeDocumentMetadata(document_type="annual_report"),
    )

    observation = result.observations[0]
    assert observation.speaker is None
    assert observation.validation_status == "ambiguous"
    assert any("Speaker attribution" in warning for warning in observation.warnings)


def test_management_target_is_not_relabelled_as_an_achieved_fact(monkeypatch):
    target_quote = "Management targets 20% revenue growth by FY2028."
    outcome_quote = "Revenue grew 12% in FY2025."
    _install_response(
        monkeypatch,
        lambda prompt: {
            "observations": [
                _item(
                    prompt,
                    evidence_quote=target_quote,
                    category="outlook_guidance",
                    subcategory="revenue growth",
                    claim_type="management_statement",
                ),
                _item(
                    prompt,
                    evidence_quote=outcome_quote,
                    category="performance_drivers",
                    subcategory="revenue growth",
                    claim_type="reported_fact",
                ),
            ]
        },
    )
    result = analyze_qualitative_document(
        _document(f"{target_quote} {outcome_quote}"),
        metadata=QualitativeDocumentMetadata(document_type="annual_report"),
    )

    assert [item.claim_type for item in result.observations] == [
        "management_statement",
        "reported_fact",
    ]


def test_explicit_ceo_attribution_cannot_be_marked_as_an_independent_fact(monkeypatch):
    quote = "CEO: We expect demand to improve."
    _install_response(
        monkeypatch,
        lambda prompt: {
            "observations": [
                _item(
                    prompt,
                    claim="We expect demand to improve.",
                    evidence_quote=quote,
                    claim_type="reported_fact",
                )
            ]
        },
    )
    result = analyze_qualitative_document(
        _document(quote),
        metadata=QualitativeDocumentMetadata(document_type="quarterly_report"),
    )

    observation = result.observations[0]
    assert observation.claim_type == "management_statement"
    assert observation.validation_status == "verified"


def test_invalid_source_reference_is_rejected(monkeypatch):
    quote = "The company plans to expand."

    def response(prompt):
        item = _item(prompt, evidence_quote=quote)
        item["source_id"] = "source-from-another-document"
        return {"observations": [item]}

    _install_response(monkeypatch, response)
    result = analyze_qualitative_document(
        _document(quote),
        metadata=QualitativeDocumentMetadata(document_type="annual_report"),
    )

    observation = result.observations[0]
    assert observation.validation_status == "rejected"
    assert observation.source_location is None
    assert any("does not belong" in warning for warning in observation.warnings)


def test_source_from_another_batch_cannot_be_referenced(monkeypatch):
    quoted_text = "Management expects expansion at the new facility."
    sections = [
        DocumentSection(
            text=(
                f"Management strategy, business model, operational performance, "
                f"regulatory risks, and expansion guidance for section {index}."
            ),
            location=SourceLocation(
                location_type="page",
                location_value=str(index),
            ),
        )
        for index in range(1, 5)
    ]
    sections.append(
        DocumentSection(
            text=quoted_text,
            location=SourceLocation(
                location_type="page",
                location_value="5",
            ),
        )
    )
    document = IngestedDocument(
        document_id="batched-doc",
        original_filename="large-report.pdf",
        file_type="pdf",
        extracted_text="\n".join(section.text for section in sections),
        sections=sections,
    )
    calls = 0

    def fake_response(prompt, schema):
        nonlocal calls
        assert schema["type"] == "object"
        calls += 1
        if calls == 1:
            item = _item(prompt, evidence_quote=quoted_text)
            item["source_id"] = "text-0005-01"
            return json.dumps({"observations": [item]})
        return json.dumps({"observations": []})

    import agents.qualitative_agent as qualitative_agent

    monkeypatch.setattr(
        qualitative_agent,
        "generate_structured_response",
        fake_response,
    )
    result = analyze_qualitative_document(
        document,
        metadata=QualitativeDocumentMetadata(document_type="annual_report"),
    )

    assert calls == 2
    assert result.observations[0].validation_status == "rejected"
    assert any("does not belong" in warning for warning in result.warnings)


def test_nonextractive_claim_remains_unverified(monkeypatch):
    quote = "The company plans to expand capacity."
    _install_response(
        monkeypatch,
        lambda prompt: {
            "observations": [
                _item(
                    prompt,
                    claim="Expansion will improve profitability.",
                    evidence_quote=quote,
                )
            ]
        },
    )
    result = analyze_qualitative_document(
        _document(quote),
        metadata=QualitativeDocumentMetadata(document_type="annual_report"),
    )

    assert result.observations[0].validation_status == "unverified"
    assert any("not an extractive span" in warning for warning in result.warnings)


def test_quote_not_present_verbatim_in_source_is_rejected(monkeypatch):
    source_text = "The company plans to expand capacity."
    _install_response(
        monkeypatch,
        lambda prompt: {
            "observations": [
                _item(
                    prompt,
                    evidence_quote="The company will expand capacity.",
                )
            ]
        },
    )
    result = analyze_qualitative_document(
        _document(source_text),
        metadata=QualitativeDocumentMetadata(document_type="annual_report"),
    )

    assert result.observations[0].validation_status == "rejected"
    assert result.observations[0].source_location is None


def test_model_interpretation_is_never_marked_as_reported_fact(monkeypatch):
    quote = "Demand was lower than expected."
    _install_response(
        monkeypatch,
        lambda prompt: {
            "observations": [
                _item(
                    prompt,
                    evidence_quote=quote,
                    claim_type="model_interpretation",
                )
            ]
        },
    )
    result = analyze_qualitative_document(
        _document(quote),
        metadata=QualitativeDocumentMetadata(document_type="quarterly_report"),
    )

    assert result.observations[0].claim_type == "model_interpretation"
    assert result.observations[0].validation_status == "unverified"


def test_malformed_model_json_is_reported_without_observations(monkeypatch):
    _install_response(monkeypatch, lambda prompt: prompt[:0] + "{invalid")
    result = analyze_qualitative_document(
        _document("Operations remain stable."),
        metadata=QualitativeDocumentMetadata(document_type="quarterly_report"),
    )

    assert result.observations == ()
    assert any("malformed qualitative JSON" in warning for warning in result.warnings)


def test_exact_duplicate_observations_are_retained_and_flagged(monkeypatch):
    quote = "Management expects capacity expansion."
    _install_response(
        monkeypatch,
        lambda prompt: {
            "observations": [
                _item(prompt, evidence_quote=quote),
                _item(prompt, evidence_quote=quote),
            ]
        },
    )
    result = analyze_qualitative_document(
        _document(quote),
        metadata=QualitativeDocumentMetadata(document_type="investor_presentation"),
    )

    assert len(result.observations) == 2
    assert {item.duplicate_status for item in result.observations} == {"exact_duplicate"}


def test_similar_observations_are_preserved_and_flagged_as_potential_duplicates(
    monkeypatch,
):
    first_quote = "Management plans to expand production capacity."
    second_quote = "Management plans to expand production capacities."
    _install_response(
        monkeypatch,
        lambda prompt: {
            "observations": [
                _item(prompt, evidence_quote=first_quote),
                _item(prompt, evidence_quote=second_quote),
            ]
        },
    )
    result = analyze_qualitative_document(
        _document(f"{first_quote} {second_quote}"),
        metadata=QualitativeDocumentMetadata(document_type="annual_report"),
    )

    assert len(result.observations) == 2
    assert {item.duplicate_status for item in result.observations} == {
        "potential_duplicate"
    }


def test_related_financial_reference_must_belong_to_same_document_and_quote(monkeypatch):
    document = _document(
        "Revenue increased 15%; management attributes growth to new contracts.",
        document_id="same-doc",
    )
    financial = FinancialObservation(
        metric_name="revenue",
        original_label="Revenue",
        value=Decimal("15"),
        original_value="15",
        unit="percent",
        currency=None,
        reporting_period="FY2025",
        context=None,
        statement_type=None,
        segment=None,
        ambiguity=None,
        value_origin="reported",
        validation_status="verified",
        source_document_id="same-doc",
        source_document_name="report.txt",
        source_location=document.sections[0].location,
        evidence="Revenue increased 15%;",
    )
    wrong_document = FinancialObservation(
        **{
            **financial.__dict__,
            "source_document_id": "other-doc",
        }
    )

    def response(prompt):
        reference = re.search(r"(finobs:[a-f0-9]{20})", prompt)
        assert reference is not None
        quote = "Revenue increased 15%; management attributes growth to new contracts."
        return {
            "observations": [
                _item(
                    prompt,
                    evidence_quote=quote,
                    category="performance_drivers",
                    subcategory="revenue growth",
                    related_financial_observation_ids=[reference.group(1)],
                )
            ]
        }

    captured = []

    def fake_response(prompt, _schema):
        assert _schema["type"] == "object"
        captured.append(prompt)
        return json.dumps(response(prompt))

    import agents.qualitative_agent as qualitative_agent

    monkeypatch.setattr(
        qualitative_agent,
        "generate_structured_response",
        fake_response,
    )
    result = analyze_qualitative_document(
        document,
        metadata=QualitativeDocumentMetadata(document_type="quarterly_report"),
        financial_observations=[financial, wrong_document],
    )
    observation = result.observations[0]

    assert len(captured) == 1
    assert observation.related_financial_observation_ids
    assert any("belongs to another document" in warning for warning in result.warnings)
    assert "caused a financial result" in captured[0]


def test_unknown_financial_reference_is_ignored(monkeypatch):
    quote = "Management discusses revenue."
    _install_response(
        monkeypatch,
        lambda prompt: {
            "observations": [
                _item(
                    prompt,
                    evidence_quote=quote,
                    related_financial_observation_ids=["missing-ref"],
                )
            ]
        },
    )
    result = analyze_qualitative_document(
        _document(quote),
        metadata=QualitativeDocumentMetadata(document_type="quarterly_report"),
    )

    assert result.observations[0].related_financial_observation_ids == ()
    assert any("Unknown or cross-document" in warning for warning in result.warnings)


def test_empty_document_returns_structured_error_without_llm_call(monkeypatch):
    def fail_if_called(*args, **kwargs):
        pytest.fail(
            "LLM must not be called for an empty document "
            f"(received {len(args)} positional and {len(kwargs)} keyword arguments)."
        )

    monkeypatch.setattr(
        "agents.qualitative_agent.generate_structured_response",
        fail_if_called,
    )
    result = analyze_qualitative_document(_document(""))

    assert result.observations == ()
    assert result.errors == ("Document contains no usable text or table content.",)


def test_short_document_is_processed_normally(monkeypatch):
    prompts = _install_response(monkeypatch, {"observations": []})
    result = analyze_qualitative_document(
        _document("Expansion planned."),
        metadata=QualitativeDocumentMetadata(document_type="annual_report"),
    )

    assert result.observations == ()
    assert len(prompts) == 1


def test_table_content_and_table_source_location_are_supported(monkeypatch):
    table_location = SourceLocation(
        location_type="table",
        location_value="table:1",
        table_index=1,
    )
    table_text = "Management commentary | Management plans capacity expansion."
    _install_response(
        monkeypatch,
        lambda prompt: {
            "observations": [
                _item(prompt, evidence_quote=table_text)
            ]
        },
    )
    document = IngestedDocument(
        document_id="table-doc",
        original_filename="presentation.xlsx",
        file_type="xlsx",
        extracted_text="",
        extracted_tables=[
            ExtractedTable(
                text="",
                location=table_location,
                headers=["Section", "Commentary"],
                rows=[["Management commentary", "Management plans capacity expansion."]],
            )
        ],
    )

    result = analyze_qualitative_document(
        document,
        metadata=QualitativeDocumentMetadata(document_type="investor_presentation"),
    )

    assert result.observations[0].validation_status == "verified"
    assert result.observations[0].source_location == table_location
    assert result.observations[0].source_id.startswith("table-")


def test_incomplete_response_shape_fails_safely(monkeypatch):
    _install_response(monkeypatch, {"unexpected": []})
    result = analyze_qualitative_document(
        _document("Operations remain stable."),
        metadata=QualitativeDocumentMetadata(document_type="annual_report"),
    )

    assert result.observations == ()
    assert any("response schema" in warning for warning in result.warnings)


def test_prompt_context_is_bounded_and_ranked(monkeypatch):
    prompts = _install_response(monkeypatch, {"observations": []})
    sections = [
        DocumentSection(
            text=f"Management discusses expansion and market opportunities. {index} "
            + ("general business text " * 60),
            location=SourceLocation(
                location_type="page",
                location_value=str(index),
            ),
        )
        for index in range(35)
    ]
    document = IngestedDocument(
        document_id="large-doc",
        original_filename="large-report.pdf",
        file_type="pdf",
        extracted_text="\n".join(section.text for section in sections),
        sections=sections,
    )

    result = analyze_qualitative_document(
        document,
        metadata=QualitativeDocumentMetadata(document_type="annual_report"),
    )

    assert 1 <= len(prompts) <= 6
    assert all(prompt.count("SOURCE_ID:") <= 4 for prompt in prompts)
    assert all(
        sum(
            len(content)
            for content in re.findall(
                r"CONTENT:\n(.*?)(?=\n\nSOURCE_ID:|\Z)",
                prompt,
                re.DOTALL,
            )
        )
        <= 5600
        for prompt in prompts
    )
    assert any("selected 24 of" in warning for warning in result.warnings)


def test_cross_document_numeric_conflict_is_flagged_not_resolved():
    first = _one_observation_result(
        document_id="q1",
        claim="We target 20% revenue growth.",
    )
    second = _one_observation_result(
        document_id="q2",
        claim="We target 12% revenue growth.",
    )

    result = compare_qualitative_documents([first, second])

    assert len(result.comparisons) == 1
    comparison = result.comparisons[0]
    assert comparison.status == "potential_contradiction"
    assert len(comparison.observations) == 2
    assert all(item.source_location is not None for item in comparison.observations)


def test_same_period_opposing_claim_sentiment_is_flagged_for_review():
    first = _one_observation_result(
        document_id="q1",
        claim="Demand is improving.",
        sentiment="positive",
    )
    second = _one_observation_result(
        document_id="q2",
        claim="Demand is weakening.",
        sentiment="negative",
    )

    result = compare_qualitative_documents([first, second])

    assert result.comparisons[0].status == "potential_contradiction"
    assert "opposing sentiment" in result.comparisons[0].explanation


def test_cross_document_comparison_never_mixes_companies():
    first = _one_observation_result(document_id="q1", company_identifier="ACME")
    second = _one_observation_result(document_id="q2", company_identifier="OTHER")

    result = compare_qualitative_documents([first, second])

    assert result.comparisons == ()
    assert any("identifiers differ" in issue.reason for issue in result.issues)


def test_cross_document_comparison_respects_scope_and_period_metadata():
    first = _one_observation_result(
        document_id="q1",
        reporting_period="FY2025",
        scope="standalone",
    )
    different_scope = _one_observation_result(
        document_id="q2",
        reporting_period="FY2025",
        scope="consolidated",
    )
    missing_period = _one_observation_result(
        document_id="q3",
        reporting_period=None,
        publication_date=None,
        scope="standalone",
    )

    scope_result = compare_qualitative_documents([first, different_scope])
    period_result = compare_qualitative_documents([first, missing_period])

    assert scope_result.comparisons == ()
    assert any("scopes differ" in issue.reason for issue in scope_result.issues)
    assert period_result.comparisons
    assert period_result.comparisons[0].status == "unresolved"
    assert "period metadata is missing" in period_result.comparisons[0].explanation


def test_time_ordered_different_periods_are_changes_not_target_achievement():
    first = _one_observation_result(
        document_id="presentation",
        reporting_period="FY2025",
        publication_date=date(2025, 2, 1),
        claim="We target 20% revenue growth.",
        claim_type="management_statement",
    )
    later = _one_observation_result(
        document_id="annual",
        reporting_period="FY2026",
        publication_date=date(2026, 2, 1),
        claim="Revenue grew 18%.",
        claim_type="reported_fact",
    )

    result = compare_qualitative_documents([later, first])

    assert result.comparisons[0].status == "changed_commentary"
    assert "does not establish that a target was achieved" in result.comparisons[0].explanation
    assert result.comparisons[0].observations[0].document_id == "presentation"


def test_same_claim_in_later_document_is_marked_repeated():
    first = _one_observation_result(
        document_id="q1",
        claim="We target 20% revenue growth.",
    )
    second = _one_observation_result(
        document_id="q2",
        claim="We target 20% revenue growth.",
        publication_date=date(2026, 2, 1),
    )

    result = compare_qualitative_documents([first, second])

    assert result.comparisons[0].status == "repeated"
    assert "does not independently verify" in result.comparisons[0].explanation
