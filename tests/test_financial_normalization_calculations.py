from decimal import Decimal

import pytest

from agents.financial_calculations import calculate_financial_metrics
from agents.financial_normalization import normalize_financial_observations
from ingestion.document import SourceLocation
from models.financial import FinancialObservation


def _observation(
    label,
    value,
    *,
    period="FY2025",
    unit="million",
    currency="USD",
    scope="consolidated",
    evidence=None,
    source_id="report-a",
    location_value="paragraph-1",
    validation_status="verified",
):
    numeric_text = str(value)
    evidence_text = evidence or (
        f"{label} was {numeric_text} {unit or ''} {currency or ''} "
        f"in {period or ''} {scope or ''}."
    )
    return FinancialObservation(
        metric_name=label,
        original_label=label,
        value=Decimal(numeric_text),
        original_value=numeric_text,
        unit=unit,
        currency=currency,
        reporting_period=period,
        context=scope,
        statement_type=scope,
        segment=None,
        ambiguity=None,
        value_origin="reported",
        validation_status=validation_status,
        source_document_id=source_id,
        source_document_name=f"{source_id}.txt",
        source_location=SourceLocation(
            location_type="paragraph",
            location_value=location_value,
            paragraph_index=1,
        ),
        evidence=evidence_text,
    )


def _normalized(*observations):
    return normalize_financial_observations(list(observations))


def test_normalization_preserves_original_and_applies_evidenced_scale():
    original = _observation(
        "Revenue",
        "12",
        unit="crore",
        currency="INR",
        evidence="Revenue was 12 crore INR in FY2025 consolidated.",
    )

    result = normalize_financial_observations([original])
    normalized = result.observations[0]

    assert normalized.normalized_value == Decimal("120000000")
    assert normalized.normalized_unit == "currency_unit"
    assert normalized.currency == "INR"
    assert normalized.original is original
    assert normalized.conversion_factor == Decimal("10000000")


def test_calculates_annual_growth_and_retains_source_references():
    previous = _observation("Revenue", "100", period="FY2024")
    current = _observation(
        "Revenue",
        "120",
        period="FY2025",
        location_value="paragraph-2",
    )

    result = calculate_financial_metrics(_normalized(previous, current))
    growth = next(item for item in result.derived_metrics if item.calculation_kind == "growth")

    assert growth.value == Decimal("20")
    assert growth.unit == "percent"
    assert growth.comparison_type == "year_over_year"
    assert [item.original for item in growth.input_observations] == [previous, current]
    assert growth.input_observations[1].original.source_location.location_value == "paragraph-2"


def test_rate_growth_is_reported_as_percentage_point_change():
    previous = _observation(
        "Net interest margin",
        "300",
        period="Q1 FY2025",
        unit="basis points",
        currency=None,
        evidence="Net interest margin was 300 basis points in Q1 FY2025 consolidated.",
    )
    current = _observation(
        "Net interest margin",
        "325",
        period="Q2 FY2025",
        unit="basis points",
        currency=None,
        evidence="Net interest margin was 325 basis points in Q2 FY2025 consolidated.",
    )

    result = calculate_financial_metrics(_normalized(previous, current))
    change = next(
        item for item in result.derived_metrics if item.calculation_kind == "period_change"
    )

    assert change.value == Decimal("0.25")
    assert change.unit == "percentage_point"
    assert change.comparison_type == "quarter_over_quarter"


def test_quarter_labels_without_fiscal_basis_remain_comparable():
    previous = _observation("Revenue", "100", period="Q1 2025")
    current = _observation("Revenue", "110", period="Q2 2025")

    result = calculate_financial_metrics(_normalized(previous, current))
    growth = next(item for item in result.derived_metrics if item.calculation_kind == "growth")

    assert growth.value == Decimal("10")
    assert growth.comparison_type == "quarter_over_quarter"
    assert growth.warnings == ()


def test_ratio_uses_same_period_currency_and_scope():
    revenue = _observation("Revenue", "200", evidence="Revenue was 200 million USD in FY2025 consolidated.")
    profit = _observation("Net profit", "50", evidence="Net profit was 50 million USD in FY2025 consolidated.")

    result = calculate_financial_metrics(_normalized(revenue, profit))
    margin = next(
        item for item in result.derived_metrics if item.metric_name == "net_profit_margin"
    )

    assert margin.value == Decimal("25")
    assert margin.unit == "percent"
    assert margin.currency is None
    assert margin.formula == "Net profit / Revenue * 100"
    assert margin.input_observations[0].original is profit
    assert margin.input_observations[1].original is revenue


def test_liquidity_leverage_and_return_ratios_use_labeled_inputs():
    observations = (
        _observation(
            "Current assets",
            "150",
            evidence="Current assets were 150 million USD in FY2025 consolidated.",
        ),
        _observation(
            "Inventory",
            "30",
            evidence="Inventory was 30 million USD in FY2025 consolidated.",
        ),
        _observation(
            "Current liabilities",
            "75",
            evidence="Current liabilities were 75 million USD in FY2025 consolidated.",
        ),
        _observation(
            "Cash and cash equivalents",
            "60",
            evidence="Cash and cash equivalents were 60 million USD in FY2025 consolidated.",
        ),
        _observation(
            "Total debt",
            "90",
            evidence="Total debt was 90 million USD in FY2025 consolidated.",
        ),
        _observation(
            "Total equity",
            "120",
            evidence="Total equity was 120 million USD in FY2025 consolidated.",
        ),
        _observation(
            "Total assets",
            "300",
            evidence="Total assets were 300 million USD in FY2025 consolidated.",
        ),
        _observation(
            "Net profit",
            "30",
            evidence="Net profit was 30 million USD in FY2025 consolidated.",
        ),
    )

    result = calculate_financial_metrics(_normalized(*observations))
    values = {item.metric_name: item.value for item in result.derived_metrics}

    assert values["current_ratio"] == Decimal("2")
    assert values["quick_ratio"] == Decimal("1.6")
    assert values["cash_ratio"] == Decimal("0.8")
    assert values["debt_to_equity"] == Decimal("0.75")
    assert values["debt_to_assets"] == Decimal("0.3")
    assert values["return_on_assets"] == Decimal("10")
    assert values["return_on_equity"] == Decimal("25")


def test_exact_duplicate_observations_are_used_once():
    previous = _observation("Revenue", "100", period="FY2024")
    current = _observation("Revenue", "120", period="FY2025")

    result = calculate_financial_metrics(
        _normalized(previous, previous, current, current)
    )
    growth_metrics = [
        item for item in result.derived_metrics if item.calculation_kind == "growth"
    ]

    assert len(growth_metrics) == 1
    assert growth_metrics[0].value == Decimal("20")


@pytest.mark.parametrize("prior_value", ["0", "-10"])
def test_growth_is_blocked_for_zero_or_negative_prior_value(prior_value):
    previous = _observation("Revenue", prior_value, period="FY2024")
    current = _observation("Revenue", "20", period="FY2025")

    result = calculate_financial_metrics(_normalized(previous, current))

    assert not any(item.calculation_kind == "growth" for item in result.derived_metrics)
    assert any("zero or negative prior-period" in item.reason for item in result.issues)


@pytest.mark.parametrize("denominator", ["0", "-10"])
def test_ratio_is_blocked_for_zero_or_negative_denominator(denominator):
    assets = _observation(
        "Total assets",
        denominator,
        evidence=f"Total assets were {denominator} million USD in FY2025 consolidated.",
    )
    profit = _observation(
        "Net profit",
        "5",
        evidence="Net profit was 5 million USD in FY2025 consolidated.",
    )

    result = calculate_financial_metrics(_normalized(assets, profit))

    assert not any(item.metric_name == "return_on_assets" for item in result.derived_metrics)
    assert any("zero or negative denominator" in item.reason for item in result.issues)


def test_conflicting_values_are_not_used_for_growth():
    previous = _observation("Revenue", "100", period="FY2024")
    conflict = _observation(
        "Revenue",
        "110",
        period="FY2024",
        location_value="paragraph-2",
    )
    current = _observation("Revenue", "120", period="FY2025")

    result = calculate_financial_metrics(_normalized(previous, conflict, current))

    assert not any(item.calculation_kind == "growth" for item in result.derived_metrics)
    assert any("duplicate status 'conflict'" in item.reason for item in result.issues)


def test_growth_does_not_compare_different_currencies():
    previous = _observation("Revenue", "100", period="FY2024", currency="USD")
    current = _observation("Revenue", "120", period="FY2025", currency="EUR")

    result = calculate_financial_metrics(_normalized(previous, current))

    assert not any(item.calculation_kind == "growth" for item in result.derived_metrics)
    assert any("different units or currencies" in item.reason for item in result.issues)


def test_reporting_scope_difference_prevents_cross_scope_growth():
    previous = _observation("Revenue", "100", period="FY2024", scope="standalone")
    current = _observation("Revenue", "120", period="FY2025", scope="consolidated")

    result = calculate_financial_metrics(_normalized(previous, current))

    assert not any(item.calculation_kind == "growth" for item in result.derived_metrics)


def test_annual_growth_requires_matching_explicit_period_boundaries():
    previous = _observation(
        "Revenue",
        "100",
        period="Year ended 31 December 2024",
        evidence="Revenue was 100 million USD for year ended 31 December 2024 consolidated.",
    )
    current = _observation(
        "Revenue",
        "120",
        period="Year ended 30 June 2025",
        evidence="Revenue was 120 million USD for year ended 30 June 2025 consolidated.",
    )

    result = calculate_financial_metrics(_normalized(previous, current))

    assert not any(item.calculation_kind == "growth" for item in result.derived_metrics)


def test_missing_period_or_unverified_input_is_blocked():
    missing_period = _observation("Revenue", "100", period=None)
    unverified = _observation(
        "Revenue",
        "120",
        period="FY2025",
        validation_status="unverified",
    )

    result = calculate_financial_metrics(_normalized(missing_period, unverified))

    assert result.derived_metrics == ()
    assert result.issues
