"""Pure result-to-view helpers shared by Streamlit and offline tests."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from agents.market_analysis import calculate_daily_returns
from models.financial import NormalizedObservation
from models.market import HistoricalMarketData
from state import WorkflowResult


_DIMENSION_LABELS = {
    "financial_health": "Financial health",
    "growth": "Growth",
    "profitability": "Profitability",
    "management": "Management and business outlook",
    "market_performance": "Market performance",
    "external_environment": "External environment and news risk",
}


@dataclass(frozen=True)
class FinancialChartSeries:
    metric_name: str
    label: str
    rows: tuple[dict[str, object], ...]


def stage_rows(result: WorkflowResult) -> list[dict[str, object]]:
    return [
        {
            "Stage": stage.name.replace("_", " ").title(),
            "Status": stage.status.replace("_", " ").title(),
            "Duration (s)": stage.duration_seconds,
            "Input available": stage.input_available,
            "Output available": stage.output_available,
            "Skip reason": stage.skip_reason,
            "Warnings": " | ".join(stage.warnings),
            "Errors": " | ".join(
                f"{error.code}: {error.message}" for error in stage.errors
            ),
        }
        for stage in result.stages
    ]


def outlook_dimension_rows(result: WorkflowResult) -> list[dict[str, object]]:
    outlook = result.investment_outlook
    if outlook is None:
        return []
    return [
        {
            "Dimension": _DIMENSION_LABELS.get(item.dimension, item.dimension),
            "Score": item.score,
            "Classification": item.classification.replace("_", " ").title(),
            "Confidence": item.confidence,
            "Coverage": item.coverage,
            "Explanation": item.explanation,
            "Independent evidence": item.independent_evidence_count,
            "Unresolved conflicts": item.unresolved_conflicts,
        }
        for item in outlook.dimensions
    ]


def financial_observation_rows(result: WorkflowResult) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for extraction in result.financial_extractions:
        for item in extraction.observations:
            rows.append(
                {
                    "Metric": item.metric_name,
                    "Reported label": item.original_label,
                    "Reported value": (
                        str(item.value) if item.value is not None else None
                    ),
                    "Unit": item.unit,
                    "Currency": item.currency,
                    "Period": item.reporting_period,
                    "Context": item.context,
                    "Segment": item.segment,
                    "Origin": item.value_origin,
                    "Validation": item.validation_status,
                    "Document": item.source_document_name,
                    "Location": _location_text(item.source_location),
                    "Evidence": item.evidence,
                    "Ambiguity": item.ambiguity,
                }
            )
    return rows


def normalized_observation_rows(result: WorkflowResult) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for normalization in result.financial_normalizations:
        for item in normalization.observations:
            rows.append(
                {
                    "Metric": item.original.metric_name,
                    "Reported label": item.original.original_label,
                    "Reported value": (
                        str(item.original.value)
                        if item.original.value is not None
                        else None
                    ),
                    "Normalized value": (
                        str(item.normalized_value)
                        if item.normalized_value is not None
                        else None
                    ),
                    "Normalized unit": item.normalized_unit,
                    "Currency": item.currency,
                    "Period": item.period.original_text,
                    "Period type": item.period.period_type,
                    "Scope": item.scope_label,
                    "Validation": item.validation_status,
                    "Duplicate status": item.duplicate_status,
                    "Issues": " | ".join(item.issues),
                    "Document": item.original.source_document_name,
                    "Location": _location_text(item.original.source_location),
                }
            )
    return rows


def calculated_metric_rows(result: WorkflowResult) -> list[dict[str, object]]:
    return [
        {
            "Metric": metric.metric_name,
            "Value": str(metric.value) if metric.value is not None else None,
            "Unit": metric.unit,
            "Currency": metric.currency,
            "Period": metric.reporting_period,
            "Scope": metric.reporting_scope,
            "Calculation": metric.calculation_kind,
            "Formula": metric.formula,
            "Status": metric.status,
            "Explanation": metric.explanation,
            "Evidence": ", ".join(
                item.reference_id for item in metric.input_observations
            ),
        }
        for analysis in result.financial_analyses
        for metric in analysis.derived_metrics
    ]


def financial_chart_series(
    result: WorkflowResult,
    metric_name: str,
) -> tuple[FinancialChartSeries, ...]:
    groups: dict[tuple[object, ...], list[NormalizedObservation]] = {}
    for analysis in result.financial_normalizations:
        for item in analysis.observations:
            if (
                item.original.metric_name != metric_name
                or item.normalized_value is None
                or item.validation_status != "valid"
                or item.duplicate_status != "unique"
                or item.period.year is None
            ):
                continue
            key = (
                item.normalized_unit,
                item.currency,
                item.scope_label,
                item.period.period_type,
                item.period.basis,
                item.period.cumulative,
            )
            groups.setdefault(key, []).append(item)

    series: list[FinancialChartSeries] = []
    for (unit, currency, scope, period_type, _basis, _cumulative), observations in groups.items():
        observations.sort(key=_period_sort_key)
        identities = [_period_identity(item) for item in observations]
        if len(observations) < 2 or len(set(identities)) != len(identities):
            continue
        rows = tuple(
            {
                "Period": identity,
                "Value": float(item.normalized_value),
            }
            for identity, item in zip(identities, observations)
            if item.normalized_value is not None
        )
        series.append(
            FinancialChartSeries(
                metric_name=metric_name,
                label=" · ".join(
                    part for part in (str(scope or "scope unknown"), str(period_type), str(unit or "unit unknown"), str(currency or "")) if part
                ),
                rows=rows,
            )
        )
    return tuple(series)


def market_price_rows(
    data: HistoricalMarketData,
) -> list[dict[str, object]]:
    basis = data.provenance.price_basis
    return [
        {
            "Date": item.date.isoformat(),
            "Price": item.adjusted_close if basis == "adjusted" else item.close,
            "Volume": item.volume,
            "Price basis": basis,
            "Instrument": data.instrument.ticker,
        }
        for item in data.bars
    ]


def market_return_rows(
    data: HistoricalMarketData,
) -> list[dict[str, object]]:
    return [
        {
            "Date": item.observation_date.isoformat(),
            "Return (%)": item.value_percent,
            "Price basis": item.price_basis,
            "Sufficient": item.sufficient,
            "Reason": item.reason,
        }
        for item in calculate_daily_returns(data)
    ]


def benchmark_comparison_rows(
    stock: HistoricalMarketData,
    benchmark: HistoricalMarketData,
) -> list[dict[str, object]]:
    stock_prices = _valid_prices(stock)
    benchmark_prices = _valid_prices(benchmark)
    common_dates = sorted(stock_prices.keys() & benchmark_prices.keys())
    if not common_dates:
        return []
    first_day = common_dates[0]
    stock_base = stock_prices[first_day]
    benchmark_base = benchmark_prices[first_day]
    if stock_base <= 0 or benchmark_base <= 0:
        return []
    return [
        {
            "Date": day.isoformat(),
            f"{stock.instrument.ticker} (100-based)": stock_prices[day] / stock_base * 100,
            f"{benchmark.instrument.ticker} (100-based)": (
                benchmark_prices[day] / benchmark_base * 100
            ),
        }
        for day in common_dates
    ]


def news_article_rows(result: WorkflowResult) -> list[dict[str, object]]:
    if result.news_search_result is None:
        return []
    assessments = (
        {
            item.article_id: item
            for item in result.news_analysis_result.assessments
        }
        if result.news_analysis_result is not None
        else {}
    )
    rows: list[dict[str, object]] = []
    for article in result.news_search_result.articles:
        assessment = assessments.get(article.article_id)
        rows.append(
            {
                "Title": article.title,
                "Publisher": article.publisher,
                "URL": article.url,
                "Category": article.category,
                "Relevance": (
                    assessment.relevance if assessment else article.relevance
                ),
                "Sentiment": assessment.sentiment if assessment else None,
                "Materiality": assessment.materiality if assessment else None,
                "Confidence": assessment.confidence if assessment else None,
                "Publication time": (
                    article.published_at.isoformat()
                    if article.published_at
                    else None
                ),
                "Retrieved time": article.retrieved_at.isoformat(),
                "Potential impact": (
                    assessment.potential_business_impact if assessment else None
                ),
                "Uncertainty": assessment.uncertainty if assessment else None,
                "Provider": article.provider,
                "Other providers": ", ".join(
                    item.provider for item in article.provider_attributions
                ),
            }
        )
    return rows


def synthesis_reference_map(result: WorkflowResult) -> dict[str, object]:
    return {
        reference.reference_id: reference
        for reference in result.source_references
    }


def _location_text(location: object) -> str | None:
    if location is None:
        return None
    location_type = getattr(location, "location_type", None)
    location_value = getattr(location, "location_value", None)
    if location_type == "page":
        return f"Page {location_value}"
    if location_type == "cell":
        return str(
            getattr(location, "cell_reference", None) or location_value
        )
    worksheet = getattr(location, "worksheet", None)
    if worksheet:
        return f"{worksheet}: {location_value}"
    return f"{location_type}: {location_value}"


def _period_sort_key(item: NormalizedObservation) -> tuple[int, int, int]:
    period = item.period
    return (
        period.year or 0,
        period.quarter or period.half or period.month or 0,
        period.period_start.toordinal() if period.period_start else 0,
    )


def _period_identity(item: NormalizedObservation) -> str:
    return (
        item.period.original_text
        or item.original.reporting_period
        or str(item.period.year)
    )


def _valid_prices(data: HistoricalMarketData) -> dict[date, float]:
    use_adjusted = data.provenance.price_basis == "adjusted"
    prices: dict[date, float] = {}
    for bar in data.bars:
        price = bar.adjusted_close if use_adjusted else bar.close
        if price is not None:
            prices[bar.date] = price
    return prices


def format_decimal(value: Decimal | None) -> str | None:
    return str(value) if value is not None else None
