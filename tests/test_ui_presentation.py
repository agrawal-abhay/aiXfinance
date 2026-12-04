from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
from dataclasses import replace

from models.financial import (
    FinancialNormalizationResult,
    FinancialObservation,
    NormalizedObservation,
    NormalizedPeriod,
)
from models.market import (
    HistoricalMarketData,
    MarketBar,
    MarketDataProvenance,
    MarketInstrument,
)
from models.synthesis import SynthesisCompany
from state import WorkflowDataQuality, WorkflowResult
from ui.presentation import (
    benchmark_comparison_rows,
    financial_chart_series,
    market_price_rows,
    stage_rows,
)


_NOW = datetime(2025, 2, 1, tzinfo=timezone.utc)


def _market_data(
    ticker: str,
    prices: tuple[float, ...],
    *,
    start_day: int = 1,
) -> HistoricalMarketData:
    instrument = MarketInstrument(
        ticker=ticker,
        symbol=ticker,
        exchange="NSE",
        currency="INR",
    )
    bars = tuple(
        MarketBar(
            date=date(2025, 1, start_day + index),
            open=price,
            high=price,
            low=price,
            close=price,
            adjusted_close=price,
            volume=1000 + index,
        )
        for index, price in enumerate(prices)
    )
    return HistoricalMarketData(
        instrument=instrument,
        bars=bars,
        provenance=MarketDataProvenance(
            provider="fixture",
            ticker=ticker,
            exchange="NSE",
            interval="1d",
            currency="INR",
            requested_start_date=date(2025, 1, start_day),
            requested_end_date=date(2025, 1, start_day + len(prices)),
            actual_start_date=bars[0].date,
            actual_end_date=bars[-1].date,
            retrieved_at=_NOW,
            price_basis="adjusted",
        ),
    )


def _empty_result() -> WorkflowResult:
    return WorkflowResult(
        run_id="run-ui-test",
        company=SynthesisCompany(name="Example Motors", industry="Automotive"),
        analysis_date=date(2025, 2, 1),
        reporting_period=None,
        started_at=_NOW,
        ended_at=_NOW,
        status="completed",
        documents=(),
        stages=(),
        data_quality=WorkflowDataQuality(),
    )


def test_market_price_rows_use_actual_price_basis_and_keep_missing_values():
    data = _market_data("EXAMPLE.NS", (100.0, 105.0))

    rows = market_price_rows(data)

    assert rows[0]["Price"] == 100.0
    assert rows[1]["Date"] == "2025-01-02"
    assert rows[1]["Volume"] == 1001
    assert all(row["Price basis"] == "adjusted" for row in rows)


def test_benchmark_comparison_only_uses_common_observation_dates():
    stock = _market_data("EXAMPLE.NS", (100.0, 110.0, 120.0))
    benchmark = _market_data("^NSEI", (200.0, 220.0), start_day=2)

    rows = benchmark_comparison_rows(stock, benchmark)

    assert [row["Date"] for row in rows] == ["2025-01-02", "2025-01-03"]
    assert rows[0]["EXAMPLE.NS (100-based)"] == 100.0
    assert rows[0]["^NSEI (100-based)"] == 100.0
    assert rows[1]["EXAMPLE.NS (100-based)"] > 100.0


def test_financial_trends_keep_periods_and_currency_series_separate():
    result = _empty_result()
    observations = []
    for year, value, currency in (
        (2024, "100", "INR"),
        (2025, "125", "INR"),
        (2024, "70", "USD"),
    ):
        original = FinancialObservation(
            metric_name="Revenue",
            original_label="Revenue",
            value=Decimal(value),
            original_value=value,
            unit="million",
            currency=currency,
            reporting_period=f"FY{year}",
            context="consolidated",
            statement_type="income statement",
            segment=None,
            ambiguity=None,
            value_origin="reported",
            validation_status="verified",
            source_document_id=f"doc-{year}-{currency}",
            source_document_name=f"annual-{year}.txt",
            source_location=None,
            evidence=f"Revenue of {value} {currency}.",
        )
        observations.append(
            NormalizedObservation(
                reference_id=f"ref-{year}-{currency}",
                original=original,
                normalized_value=Decimal(value),
                normalized_unit="million",
                unit_kind="currency",
                conversion_factor=Decimal("1"),
                currency=currency,
                period=NormalizedPeriod(
                    original_text=f"FY{year}",
                    period_type="annual",
                    basis="fiscal_year",
                    year=year,
                    status="valid",
                ),
                scope_type="consolidated",
                scope_label="consolidated",
                original_scope="consolidated",
                validation_status="valid",
            )
        )
    result = replace(
        result,
        financial_normalizations=(
            FinancialNormalizationResult(observations=tuple(observations)),
        ),
    )

    series = financial_chart_series(result, "Revenue")

    assert len(series) == 1
    assert "INR" in series[0].label
    assert [row["Period"] for row in series[0].rows] == ["FY2024", "FY2025"]
    assert [row["Value"] for row in series[0].rows] == [100.0, 125.0]


def test_stage_rows_keep_failed_skipped_status_and_diagnostics():
    from state import WorkflowError, WorkflowStageResult

    result = _empty_result()
    stage = WorkflowStageResult(
        name="news_collection",
        status="failed",
        errors=(
            WorkflowError(
                stage="news_collection",
                code="missing_api_key",
                message="GNews key is not configured.",
            ),
        ),
    )
    from dataclasses import replace

    result = replace(result, stages=(stage,))

    rows = stage_rows(result)

    assert rows[0]["Status"] == "Failed"
    assert "missing_api_key" in rows[0]["Errors"]
