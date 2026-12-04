import json

import pytest

from agents.financial_agent import (
    extract_financial_metrics,
    extract_financial_observations,
)
from ingestion.document import (
    DocumentSection,
    ExtractedTable,
    FormulaCell,
    IngestedDocument,
    SourceLocation,
)


def _document(text, location_type="paragraph"):
    return IngestedDocument(
        document_id="document-hash",
        original_filename="synthetic-report.txt",
        file_type="txt",
        extracted_text=text,
        sections=[
            DocumentSection(
                text=text,
                location=SourceLocation(
                    location_type=location_type,
                    location_value="section-1",
                    paragraph_index=1 if location_type == "paragraph" else None,
                ),
            )
        ],
    )


def _response(observations):
    return json.dumps({"observations": observations})


def _observation(
    *,
    label,
    value,
    evidence,
    period=None,
    unit=None,
    currency=None,
    source_id="text-001",
    ambiguity=None,
):
    return {
        "source_id": source_id,
        "metric_name": label,
        "original_label": label,
        "reported_value": value,
        "unit": unit,
        "currency": currency,
        "reporting_period": period,
        "context": None,
        "statement_type": None,
        "segment": None,
        "ambiguity": ambiguity,
        "evidence": evidence,
    }


@pytest.mark.parametrize(
    ("industry", "label", "text", "value", "unit"),
    [
        ("banking", "Net interest income", "Net interest income was 18,900 crore.", "18,900", "crore"),
        ("IT", "Attrition rate", "Attrition rate was 12.4%.", "12.4", "%"),
        ("manufacturing", "Vehicle sales", "Vehicle sales were 42,000 units.", "42,000", "units"),
        ("FMCG", "Gross margin", "Gross margin was 58.2%.", "58.2", "%"),
        ("pharma", "Research and development expenditure", "Research and development expenditure was USD 240 million.", "240", "million"),
    ],
)
def test_discovers_industry_specific_metrics_without_a_fixed_schema(
    monkeypatch,
    industry,
    label,
    text,
    value,
    unit,
):
    def fake_response(prompt, schema):
        assert "Discover metric names from the excerpts" in prompt
        assert "original_label" in schema["properties"]["observations"]["items"]["properties"]
        return _response(
            [
                _observation(
                    label=label,
                    value=value,
                    evidence=text,
                    unit=unit,
                    currency="USD" if industry == "pharma" else None,
                )
            ]
        )

    monkeypatch.setattr(
        "agents.financial_extraction.generate_structured_response",
        fake_response,
    )
    result = extract_financial_observations(_document(text))

    assert len(result.observations) == 1
    observation = result.observations[0]
    assert observation.original_label == label
    assert str(observation.value) == value.replace(",", "")
    assert observation.unit == unit
    assert observation.validation_status == "verified"
    assert observation.source_location is not None
    assert observation.source_location.location_type == "paragraph"
    assert observation.source_document_name == "synthetic-report.txt"


def test_preserves_repeated_metrics_across_periods_and_currencies(monkeypatch):
    text = (
        "Revenue in Q1 FY2025 was USD 12 million; "
        "revenue in Q2 FY2025 was USD 14 million."
    )

    def fake_response(prompt, schema):
        assert prompt
        assert schema["type"] == "object"
        return _response(
            [
                _observation(
                    label="Revenue",
                    value="12",
                    evidence="Revenue in Q1 FY2025 was USD 12 million",
                    period="Q1 FY2025",
                    unit="million",
                    currency="USD",
                ),
                _observation(
                    label="Revenue",
                    value="14",
                    evidence="revenue in Q2 FY2025 was USD 14 million",
                    period="Q2 FY2025",
                    unit="million",
                    currency="USD",
                ),
            ]
        )

    monkeypatch.setattr(
        "agents.financial_extraction.generate_structured_response",
        fake_response,
    )
    result = extract_financial_observations(_document(text))

    assert [str(item.value) for item in result.observations] == ["12", "14"]
    assert [item.reporting_period for item in result.observations] == [
        "Q1 FY2025",
        "Q2 FY2025",
    ]
    assert all(item.currency == "USD" for item in result.observations)


def test_table_is_prioritized_and_excel_cell_reference_is_retained(monkeypatch):
    table_location = SourceLocation(
        location_type="worksheet",
        location_value="Sheet1",
        worksheet="Sheet1",
    )
    cell_sections = [
        DocumentSection(
            text="Sheet1!A2: Vehicle sales",
            location=SourceLocation(
                location_type="cell",
                location_value="Sheet1!A2",
                worksheet="Sheet1",
                row=2,
                column=1,
                cell_reference="A2",
            ),
        ),
        DocumentSection(
            text="Sheet1!B2: 125",
            location=SourceLocation(
                location_type="cell",
                location_value="Sheet1!B2",
                worksheet="Sheet1",
                row=2,
                column=2,
                cell_reference="B2",
            ),
        ),
    ]
    document = IngestedDocument(
        document_id="spreadsheet-hash",
        original_filename="sales.xlsx",
        file_type="xlsx",
        extracted_text="Vehicle sales were reported at 125 units.",
        sections=cell_sections + [
            DocumentSection(
                text="Vehicle sales were reported at 125 units.",
                location=SourceLocation(
                    location_type="paragraph",
                    location_value="sales-narrative",
                ),
            )
        ],
        extracted_tables=[
            ExtractedTable(
                text="Vehicle sales | 125",
                location=table_location,
                headers=["Metric", "Q1 FY2025"],
                rows=[["Vehicle sales", 125]],
                row_numbers=[2],
                worksheet_name="Sheet1",
            )
        ],
    )
    prompts = []

    def fake_response(prompt, schema):
        prompts.append(prompt)
        assert schema["type"] == "object"
        return _response(
            [
                _observation(
                    label="Vehicle sales",
                    value="125",
                    evidence="Metric=Vehicle sales | Q1 FY2025=125",
                    period="Q1 FY2025",
                    unit="units",
                    source_id="table-001-row-0002",
                )
            ]
        )

    monkeypatch.setattr(
        "agents.financial_extraction.generate_structured_response",
        fake_response,
    )
    result = extract_financial_observations(document)

    observation = result.observations[0]
    assert prompts[0].index("SOURCE_KIND: table") < prompts[0].index("SOURCE_KIND: text")
    assert observation.validation_status == "verified"
    assert observation.source_document_id == "spreadsheet-hash"
    assert observation.source_location is not None
    assert observation.source_location.cell_reference == "B2"
    assert observation.source_location.worksheet == "Sheet1"


def test_zero_is_distinct_from_explicitly_missing_value(monkeypatch):
    text = "Vehicle sales were 0 units; free cash flow was not reported."

    def fake_response(prompt, schema):
        assert prompt
        assert schema["type"] == "object"
        return _response(
            [
                _observation(
                    label="Vehicle sales",
                    value="0",
                    evidence="Vehicle sales were 0 units",
                    unit="units",
                ),
                _observation(
                    label="free cash flow",
                    value=None,
                    evidence="free cash flow was not reported",
                ),
            ]
        )

    monkeypatch.setattr(
        "agents.financial_extraction.generate_structured_response",
        fake_response,
    )
    result = extract_financial_observations(_document(text))

    zero, missing = result.observations
    assert zero.value == 0
    assert zero.validation_status == "verified"
    assert missing.value is None
    assert missing.validation_status == "missing"
    assert missing.value_origin == "missing"


def test_conflicting_values_are_retained_and_flagged(monkeypatch):
    text = "Operating margin was 10% in FY2025; operating margin was 12% in FY2025."

    def fake_response(prompt, schema):
        assert prompt
        assert schema["type"] == "object"
        return _response(
            [
                _observation(
                    label="Operating margin",
                    value="10",
                    evidence="Operating margin was 10% in FY2025",
                    period="FY2025",
                    unit="%",
                ),
                _observation(
                    label="Operating margin",
                    value="12",
                    evidence="operating margin was 12% in FY2025",
                    period="FY2025",
                    unit="%",
                ),
            ]
        )

    monkeypatch.setattr(
        "agents.financial_extraction.generate_structured_response",
        fake_response,
    )
    result = extract_financial_observations(_document(text))

    assert [str(item.value) for item in result.observations] == ["10", "12"]
    assert all(item.validation_status == "conflict" for item in result.observations)
    assert any("Conflicting reported values" in warning for warning in result.warnings)


def test_ambiguous_metric_interpretation_is_explicit(monkeypatch):
    text = "Margin was 12% in FY2025."

    def fake_response(prompt, schema):
        assert prompt
        assert schema["type"] == "object"
        return _response(
            [
                _observation(
                    label="Margin",
                    value="12",
                    evidence=text,
                    period="FY2025",
                    unit="%",
                    ambiguity="The report does not specify which margin definition is used.",
                )
            ]
        )

    monkeypatch.setattr(
        "agents.financial_extraction.generate_structured_response",
        fake_response,
    )
    result = extract_financial_observations(_document(text))

    observation = result.observations[0]
    assert observation.value == 12
    assert observation.validation_status == "ambiguous"
    assert observation.ambiguity is not None
    assert any("is ambiguous" in warning for warning in result.warnings)


def test_ungrounded_value_is_retained_only_as_unverified(monkeypatch):
    text = "Revenue was 12 crore in FY2025."

    def fake_response(prompt, schema):
        assert prompt
        assert schema["type"] == "object"
        return _response(
            [
                _observation(
                    label="Revenue",
                    value="999",
                    evidence="Revenue was 12 crore in FY2025",
                    period="FY2025",
                    unit="crore",
                )
            ]
        )

    monkeypatch.setattr(
        "agents.financial_extraction.generate_structured_response",
        fake_response,
    )
    result = extract_financial_observations(_document(text))

    observation = result.observations[0]
    assert observation.value is None
    assert observation.validation_status == "unverified"
    assert observation.source_location is None
    assert result.warnings


def test_invalid_optional_llm_field_cannot_verify_observation(monkeypatch):
    text = "Revenue was 12 crore."

    def fake_response(prompt, schema):
        assert prompt
        assert schema["type"] == "object"
        item = _observation(
            label="Revenue",
            value="12",
            evidence=text,
        )
        item["unit"] = 12
        return _response([item])

    monkeypatch.setattr(
        "agents.financial_extraction.generate_structured_response",
        fake_response,
    )
    result = extract_financial_observations(_document(text))

    observation = result.observations[0]
    assert observation.value is None
    assert observation.unit is None
    assert observation.validation_status == "unverified"
    assert any("non-text values" in warning for warning in result.warnings)


def test_malformed_json_is_reported_as_warning(monkeypatch):
    def malformed_response(prompt, schema):
        assert prompt
        assert schema["type"] == "object"
        return "{not json"

    monkeypatch.setattr(
        "agents.financial_extraction.generate_structured_response",
        malformed_response,
    )

    result = extract_financial_observations(_document("Revenue was 12 crore."))

    assert result.observations == []
    assert any("malformed JSON" in warning for warning in result.warnings)


def test_ingestion_errors_and_warnings_remain_distinguishable(monkeypatch):
    document = _document("Revenue was 12 crore.")
    document.errors = ["One page could not be extracted."]
    document.warnings = ["A page contained unusually little text."]

    def empty_response(prompt, schema):
        assert prompt
        assert schema["type"] == "object"
        return _response([])

    monkeypatch.setattr(
        "agents.financial_extraction.generate_structured_response",
        empty_response,
    )

    result = extract_financial_observations(document)

    assert result.errors == ["One page could not be extracted."]
    assert "A page contained unusually little text." in result.warnings


def test_unknown_source_and_mismatched_label_cannot_verify_numeric_value(monkeypatch):
    text = "Revenue was 12 crore."

    def fake_response(prompt, schema):
        assert prompt
        assert schema["type"] == "object"
        item = _observation(
            label="Revenue",
            value="12",
            evidence="Revenue was 12 crore.",
            unit="crore",
            source_id="unknown-source",
        )
        return _response([item])

    monkeypatch.setattr(
        "agents.financial_extraction.generate_structured_response",
        fake_response,
    )
    result = extract_financial_observations(_document(text))

    assert result.observations[0].validation_status == "unverified"
    assert result.observations[0].value is None


def test_table_period_header_cannot_be_mistaken_for_reported_value(monkeypatch):
    evidence = (
        "Headers: Metric | FY2025\n"
        "Row 2: Metric=Revenue | FY2025=100"
    )
    document = IngestedDocument(
        document_id="table-hash",
        original_filename="revenue.csv",
        file_type="csv",
        extracted_text="Revenue was 100 in FY2025.",
        extracted_tables=[
            ExtractedTable(
                text="Revenue | 100",
                location=SourceLocation(
                    location_type="table",
                    location_value="table:1",
                ),
                headers=["Metric", "FY2025"],
                rows=[["Revenue", 100]],
                row_numbers=[2],
            )
        ],
    )

    def fake_response(prompt, schema):
        assert prompt
        assert schema["type"] == "object"
        return _response(
            [
                _observation(
                    label="Revenue",
                    value="2025",
                    evidence=evidence,
                    period="FY2025",
                    source_id="table-001-row-0002",
                )
            ]
        )

    monkeypatch.setattr(
        "agents.financial_extraction.generate_structured_response",
        fake_response,
    )
    result = extract_financial_observations(document)

    assert result.observations[0].value is None
    assert result.observations[0].validation_status == "unverified"


def test_cached_spreadsheet_formula_is_marked_calculated(monkeypatch):
    row_sections = [
        DocumentSection(
            text="Sheet1!A2: Revenue",
            location=SourceLocation(
                location_type="cell",
                location_value="Sheet1!A2",
                worksheet="Sheet1",
                row=2,
                column=1,
                cell_reference="A2",
            ),
        ),
        DocumentSection(
            text="Sheet1!B2: =A1+1 (cached value: 12)",
            location=SourceLocation(
                location_type="cell",
                location_value="Sheet1!B2",
                worksheet="Sheet1",
                row=2,
                column=2,
                cell_reference="B2",
            ),
        ),
    ]
    document = IngestedDocument(
        document_id="formula-hash",
        original_filename="results.xlsx",
        file_type="xlsx",
        extracted_text="Revenue",
        sections=row_sections,
        extracted_tables=[
            ExtractedTable(
                text="Revenue | 12",
                location=SourceLocation(
                    location_type="worksheet",
                    location_value="Sheet1",
                    worksheet="Sheet1",
                ),
                headers=["Metric", "FY2025"],
                rows=[["Revenue", 12]],
                row_numbers=[2],
                worksheet_name="Sheet1",
                formulas=[FormulaCell("B2", "=A1+1", 12)],
            )
        ],
    )

    def fake_response(prompt, schema):
        assert prompt
        assert schema["type"] == "object"
        return _response(
            [
                _observation(
                    label="Revenue",
                    value="12",
                    evidence="Metric=Revenue | FY2025=12",
                    period="FY2025",
                    source_id="table-001-row-0002",
                )
            ]
        )

    monkeypatch.setattr(
        "agents.financial_extraction.generate_structured_response",
        fake_response,
    )
    result = extract_financial_observations(document)

    observation = result.observations[0]
    assert observation.value == 12
    assert observation.value_origin == "calculated"
    assert observation.validation_status == "verified"


def test_chunk_list_compatibility_and_stable_document_identity(monkeypatch):
    def empty_response(prompt, schema):
        assert prompt
        assert schema["type"] == "object"
        return _response([])

    monkeypatch.setattr(
        "agents.financial_extraction.generate_structured_response",
        empty_response,
    )

    first = extract_financial_metrics(["Revenue was 12 crore."])
    second = extract_financial_metrics(["Revenue was 12 crore."])

    assert first.observations == []
    assert first.observations == second.observations
    assert first.model_name == second.model_name
