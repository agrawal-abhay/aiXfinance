"""Deterministic growth and ratio calculations over normalized observations."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from typing import Literal

from models.financial import (
    CalculationIssue,
    CalculationStatus,
    DerivedMetric,
    FinancialAnalysisResult,
    FinancialNormalizationResult,
    NormalizedObservation,
    NormalizedPeriod,
)


def _clean(value: str | None) -> str:
    return " ".join((value or "").casefold().split())


def _metric_name(observation: NormalizedObservation) -> str:
    return observation.original.metric_name.strip() or observation.original.original_label.strip()


def _period_identity(period: NormalizedPeriod) -> tuple[object, ...] | None:
    if period.period_type == "unknown":
        return None
    if period.period_start and period.period_end:
        return (
            period.period_type,
            period.period_start,
            period.period_end,
            period.cumulative,
        )
    if period.year is not None:
        return (
            period.period_type,
            period.basis,
            period.year,
            period.quarter,
            period.half,
            period.month,
            period.cumulative,
            period.period_end,
        )
    return None


def _can_calculate(observation: NormalizedObservation) -> bool:
    return (
        observation.validation_status in {"valid", "warning"}
        and observation.original.validation_status == "verified"
        and observation.normalized_value is not None
        and observation.normalized_value.is_finite()
        and observation.normalized_unit is not None
        and observation.scope_type != "unknown"
        and observation.period.period_type != "unknown"
        and observation.period.status != "unresolved"
        and _period_identity(observation.period) is not None
        and (
            observation.unit_kind not in {"currency", "per_share"}
            or observation.currency is not None
        )
    )


def _scope_key(observation: NormalizedObservation) -> tuple[str, str]:
    return observation.scope_type, _clean(observation.scope_label)


def _same_year_boundary(
    previous: NormalizedPeriod,
    current: NormalizedPeriod,
) -> bool:
    if (previous.period_end is None) != (current.period_end is None):
        return False
    if previous.period_end is None or current.period_end is None:
        return True
    return (
        previous.period_end.month == current.period_end.month
        and previous.period_end.day == current.period_end.day
    )


def _comparison(
    previous: NormalizedPeriod,
    current: NormalizedPeriod,
) -> str | None:
    if previous.period_type != current.period_type or previous.basis != current.basis:
        return None

    if previous.period_type in {"annual", "calendar_year"}:
        if (
            previous.year is not None
            and current.year == previous.year + 1
            and previous.cumulative == current.cumulative
            and _same_year_boundary(previous, current)
        ):
            return "year_over_year"
        return None

    if previous.period_type == "quarterly":
        if previous.year is None or current.year is None:
            return None
        if previous.cumulative != current.cumulative:
            return None
        if (
            previous.cumulative
            and current.year == previous.year
            and current.quarter == (previous.quarter or 0) + 1
        ):
            return None
        if current.year == previous.year and current.quarter == (previous.quarter or 0) + 1:
            return "quarter_over_quarter"
        if current.year == previous.year + 1 and current.quarter == previous.quarter:
            return "year_over_year"
        if (
            current.year == previous.year + 1
            and previous.quarter == 4
            and current.quarter == 1
        ):
            return "quarter_over_quarter"
        return None

    if previous.period_type in {"half_year", "nine_month"}:
        if previous.year is None or current.year != previous.year + 1:
            return None
        if previous.half != current.half:
            return None
        if not _same_year_boundary(previous, current):
            return None
        return "year_over_year"

    if previous.period_type == "monthly":
        if previous.period_end is None or current.period_end is None:
            return None
        if (previous.period_end + timedelta(days=1)) == current.period_start:
            return "month_over_month"
        if (
            previous.month == current.month
            and previous.year is not None
            and current.year == previous.year + 1
        ):
            return "year_over_year"
        return None

    if previous.period_type == "date_range":
        if (
            previous.period_start is None
            or previous.period_end is None
            or current.period_start is None
            or current.period_end is None
        ):
            return None
        previous_duration = (previous.period_end - previous.period_start).days
        current_duration = (current.period_end - current.period_start).days
        if (
            previous_duration == current_duration
            and current.period_start == previous.period_end + timedelta(days=1)
        ):
            return "period_over_period"
        if (
            previous.period_start.month == current.period_start.month
            and previous.period_start.day == current.period_start.day
            and previous.period_end.month == current.period_end.month
            and previous.period_end.day == current.period_end.day
            and current.period_end.year == previous.period_end.year + 1
            and previous.cumulative == current.cumulative
        ):
            return "year_over_year"
    return None


def _reporting_period(
    previous: NormalizedObservation,
    current: NormalizedObservation,
) -> str:
    return (
        f"{current.period.original_text or 'current period'} vs "
        f"{previous.period.original_text or 'previous period'}"
    )


def _normalization_warnings(
    observations: tuple[NormalizedObservation, ...],
) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            issue
            for observation in observations
            for issue in observation.issues
        )
    )


def _observation_issue(
    observation: NormalizedObservation,
    reason: str,
    status: CalculationStatus = "unresolved",
) -> CalculationIssue:
    return CalculationIssue(
        metric_name=_metric_name(observation),
        status=status,
        reason=reason,
        input_observations=(observation,),
    )


def _usable_observations(
    observations: tuple[NormalizedObservation, ...],
) -> tuple[list[NormalizedObservation], list[CalculationIssue]]:
    usable: list[NormalizedObservation] = []
    issues: list[CalculationIssue] = []
    exact_duplicate_keys: set[tuple[object, ...]] = set()

    for observation in observations:
        if observation.duplicate_status == "exact_duplicate":
            key = (
                _clean(_metric_name(observation)),
                _period_identity(observation.period),
                _scope_key(observation),
                observation.normalized_unit,
                observation.currency,
                observation.normalized_value,
                observation.original.source_document_id,
                observation.original.source_location,
                observation.original.evidence,
            )
            if key in exact_duplicate_keys:
                continue
            exact_duplicate_keys.add(key)
            issues.append(
                _observation_issue(
                    observation,
                    "Exact duplicate retained in normalized data; calculations use one instance.",
                    "warning",
                )
            )
        elif observation.duplicate_status != "unique":
            issues.append(
                _observation_issue(
                    observation,
                    f"Observation has duplicate status '{observation.duplicate_status}'.",
                    "invalid",
                )
            )
            continue

        if not _can_calculate(observation):
            reason = "; ".join(observation.issues) or (
                "Observation is not fully validated for calculation."
            )
            issues.append(_observation_issue(observation, reason))
            continue
        usable.append(observation)
    return usable, issues


def _calculate_growth(
    observations: list[NormalizedObservation],
) -> tuple[list[DerivedMetric], list[CalculationIssue]]:
    groups: dict[tuple[object, ...], list[NormalizedObservation]] = {}
    metric_scope: dict[tuple[object, ...], list[NormalizedObservation]] = {}
    for observation in observations:
        metric = _clean(_metric_name(observation))
        shared_key = (metric, _scope_key(observation), observation.period.period_type)
        metric_scope.setdefault(shared_key, []).append(observation)
        compatibility_key = (
            shared_key,
            observation.period.basis,
            observation.normalized_unit,
            observation.unit_kind,
            observation.currency,
        )
        groups.setdefault(compatibility_key, []).append(observation)

    derived: list[DerivedMetric] = []
    issues: list[CalculationIssue] = []

    for group in groups.values():
        candidates = sorted(
            group,
            key=lambda item: (
                item.period.year or 0,
                item.period.quarter or 0,
                item.period.half or 0,
                item.period.month or 0,
                item.period.period_end or date.min,
                item.reference_id,
            ),
        )
        for current_index, current in enumerate(candidates):
            for previous in candidates[:current_index]:
                comparison_type = _comparison(previous.period, current.period)
                if comparison_type is None:
                    continue
                assert previous.normalized_value is not None
                assert current.normalized_value is not None
                is_rate = current.unit_kind in {"percentage", "percentage_point"}
                if is_rate:
                    value = current.normalized_value - previous.normalized_value
                    calculation_kind = "period_change"
                    unit = "percentage_point"
                    formula = "current normalized value - previous normalized value"
                elif previous.normalized_value <= 0:
                    issues.append(
                        CalculationIssue(
                            metric_name=_metric_name(current),
                            status="unresolved",
                            reason=(
                                "Growth is undefined for a zero or negative prior-period "
                                "value; no growth percentage was produced."
                            ),
                            input_observations=(previous, current),
                        )
                    )
                    continue
                else:
                    value = (
                        (current.normalized_value - previous.normalized_value)
                        / previous.normalized_value
                    ) * Decimal(100)
                    calculation_kind = "growth"
                    unit = "percent"
                    formula = "((current - previous) / previous) * 100"

                inputs = (previous, current)
                derived.append(
                    DerivedMetric(
                        metric_name=f"{_metric_name(current)} {calculation_kind}",
                        calculation_kind=calculation_kind,
                        value=value,
                        unit=unit,
                        currency=None,
                        reporting_period=_reporting_period(previous, current),
                        reporting_scope=current.scope_label or current.scope_type,
                        formula=formula,
                        input_observations=inputs,
                        status="warning" if _normalization_warnings(inputs) else "valid",
                        explanation=(
                            "Rate observations are compared in percentage points."
                            if is_rate
                            else "Growth is calculated from compatible validated period values."
                        ),
                        warnings=_normalization_warnings(inputs),
                        comparison_type=comparison_type,
                    )
                )

    # Keep unit and currency conflicts explicit instead of pairing across groups.
    for group in metric_scope.values():
        for index, first in enumerate(group):
            for second in group[index + 1 :]:
                are_comparable_periods = (
                    _period_identity(first.period) == _period_identity(second.period)
                    or _comparison(first.period, second.period) is not None
                    or _comparison(second.period, first.period) is not None
                )
                if not are_comparable_periods:
                    continue
                if (
                    first.normalized_unit != second.normalized_unit
                    or first.unit_kind != second.unit_kind
                    or first.currency != second.currency
                ):
                    issues.append(
                        CalculationIssue(
                            metric_name=_metric_name(first),
                            status="unresolved",
                            reason="Observations with different units or currencies cannot be compared.",
                            input_observations=(first, second),
                        )
                    )
    return derived, issues


@dataclass(frozen=True)
class _RatioRule:
    name: str
    kind: Literal["profitability", "return", "liquidity", "leverage"]
    numerator: re.Pattern[str]
    denominator: re.Pattern[str]
    output_unit: str
    needs_inventory: bool = False


_REVENUE = re.compile(r"\b(?:revenue|net sales|sales|turnover)\b")
_NET_PROFIT = re.compile(
    r"\b(?:net profit|net income|profit after tax|pat)\b"
)
_OPERATING_PROFIT = re.compile(
    r"\b(?:operating profit|operating income|ebit)\b"
)
_GROSS_PROFIT = re.compile(r"\b(?:gross profit|gross income)\b")
_EBITDA = re.compile(r"\bebitda\b")
_TOTAL_ASSETS = re.compile(r"\btotal assets\b")
_EQUITY = re.compile(
    r"\b(?:total equity|shareholders'? equity|stockholders'? equity|net worth)\b"
)
_CURRENT_ASSETS = re.compile(r"\bcurrent assets\b")
_INVENTORY = re.compile(r"\b(?:inventory|inventories|stock in trade)\b")
_CURRENT_LIABILITIES = re.compile(r"\bcurrent liabilities\b")
_CASH = re.compile(r"\b(?:cash and cash equivalents|cash equivalents)\b")
_TOTAL_DEBT = re.compile(r"\b(?:total debt|gross debt|borrowings)\b")


_RATIO_RULES = (
    _RatioRule(
        "gross_profit_margin",
        "profitability",
        _GROSS_PROFIT,
        _REVENUE,
        "percent",
    ),
    _RatioRule(
        "operating_profit_margin",
        "profitability",
        _OPERATING_PROFIT,
        _REVENUE,
        "percent",
    ),
    _RatioRule(
        "ebitda_margin",
        "profitability",
        _EBITDA,
        _REVENUE,
        "percent",
    ),
    _RatioRule(
        "net_profit_margin",
        "profitability",
        _NET_PROFIT,
        _REVENUE,
        "percent",
    ),
    _RatioRule(
        "return_on_assets",
        "return",
        _NET_PROFIT,
        _TOTAL_ASSETS,
        "percent",
    ),
    _RatioRule(
        "return_on_equity",
        "return",
        _NET_PROFIT,
        _EQUITY,
        "percent",
    ),
    _RatioRule(
        "current_ratio",
        "liquidity",
        _CURRENT_ASSETS,
        _CURRENT_LIABILITIES,
        "ratio",
    ),
    _RatioRule(
        "quick_ratio",
        "liquidity",
        _CURRENT_ASSETS,
        _CURRENT_LIABILITIES,
        "ratio",
        needs_inventory=True,
    ),
    _RatioRule(
        "cash_ratio",
        "liquidity",
        _CASH,
        _CURRENT_LIABILITIES,
        "ratio",
    ),
    _RatioRule(
        "debt_to_equity",
        "leverage",
        _TOTAL_DEBT,
        _EQUITY,
        "ratio",
    ),
    _RatioRule(
        "debt_to_assets",
        "leverage",
        _TOTAL_DEBT,
        _TOTAL_ASSETS,
        "ratio",
    ),
)


def _compatible_monetary_inputs(
    observations: tuple[NormalizedObservation, ...],
) -> bool:
    first = observations[0]
    return all(
        item.unit_kind == "currency"
        and item.normalized_unit == first.normalized_unit
        and item.currency == first.currency
        and item.currency is not None
        for item in observations
    )


def _ratio_groups(
    observations: list[NormalizedObservation],
) -> dict[tuple[object, ...], list[NormalizedObservation]]:
    groups: dict[tuple[object, ...], list[NormalizedObservation]] = {}
    for observation in observations:
        key = (_period_identity(observation.period), _scope_key(observation))
        groups.setdefault(key, []).append(observation)
    return groups


def _calculate_ratios(
    observations: list[NormalizedObservation],
) -> tuple[list[DerivedMetric], list[CalculationIssue]]:
    derived: list[DerivedMetric] = []
    issues: list[CalculationIssue] = []

    for group in _ratio_groups(observations).values():
        labels = {item: _clean(_metric_name(item)) for item in group}
        for rule in _RATIO_RULES:
            numerator_matches = [
                item for item, label in labels.items() if rule.numerator.search(label)
            ]
            denominator_matches = [
                item for item, label in labels.items() if rule.denominator.search(label)
            ]
            if not numerator_matches and not denominator_matches:
                continue
            if len(numerator_matches) != 1 or len(denominator_matches) != 1:
                inputs = tuple(numerator_matches + denominator_matches)
                issues.append(
                    CalculationIssue(
                        metric_name=rule.name,
                        status="unresolved",
                        reason=(
                            "The ratio inputs are missing or ambiguous; exactly one "
                            "numerator and denominator are required."
                        ),
                        input_observations=inputs,
                    )
                )
                continue

            numerator = numerator_matches[0]
            denominator = denominator_matches[0]
            inventory_matches = [
                item for item, label in labels.items() if _INVENTORY.search(label)
            ]
            inputs = (numerator, denominator)
            if rule.needs_inventory:
                if len(inventory_matches) != 1:
                    issues.append(
                        CalculationIssue(
                            metric_name=rule.name,
                            status="unresolved",
                            reason="Quick ratio requires one unambiguous inventory observation.",
                            input_observations=tuple(inputs + tuple(inventory_matches)),
                        )
                    )
                    continue
                inputs = (numerator, inventory_matches[0], denominator)
            if not _compatible_monetary_inputs(inputs):
                issues.append(
                    CalculationIssue(
                        metric_name=rule.name,
                        status="unresolved",
                        reason="Ratio inputs must use the same validated currency and normalized unit.",
                        input_observations=inputs,
                    )
                )
                continue

            assert numerator.normalized_value is not None
            assert denominator.normalized_value is not None
            if rule.needs_inventory:
                inventory = inputs[1]
                assert inventory.normalized_value is not None
                numerator_value = numerator.normalized_value - inventory.normalized_value
            else:
                numerator_value = numerator.normalized_value

            if denominator.normalized_value <= 0:
                issues.append(
                    CalculationIssue(
                        metric_name=rule.name,
                        status="unresolved",
                        reason="A ratio is not calculated with a zero or negative denominator.",
                        input_observations=inputs,
                    )
                )
                continue
            value = numerator_value / denominator.normalized_value
            if rule.output_unit == "percent":
                value *= Decimal(100)

            warnings = _normalization_warnings(inputs)
            if rule.needs_inventory:
                formula = "(current assets - inventory) / current liabilities"
            else:
                formula = (
                    f"{_metric_name(numerator)} / {_metric_name(denominator)}"
                )
            if rule.output_unit == "percent":
                formula += " * 100"
            derived.append(
                DerivedMetric(
                    metric_name=rule.name,
                    calculation_kind=rule.kind,
                    value=value,
                    unit=rule.output_unit,
                    currency=None,
                    reporting_period=numerator.period.original_text,
                    reporting_scope=numerator.scope_label or numerator.scope_type,
                    formula=formula,
                    input_observations=inputs,
                    status="warning" if warnings else "valid",
                    explanation=(
                        "Calculated only from compatible, validated monetary observations."
                    ),
                    warnings=warnings,
                )
            )
    return derived, issues


def calculate_financial_metrics(
    result: FinancialNormalizationResult,
) -> FinancialAnalysisResult:
    """Calculate growth and supported ratios from a validated normalization result."""
    observations, input_issues = _usable_observations(result.observations)
    growth, growth_issues = _calculate_growth(observations)
    ratios, ratio_issues = _calculate_ratios(observations)
    return FinancialAnalysisResult(
        derived_metrics=tuple(growth + ratios),
        issues=tuple(input_issues + growth_issues + ratio_issues),
    )


def calculate_growth(
    result: FinancialNormalizationResult,
) -> FinancialAnalysisResult:
    """Compatibility entry point for growth calculations over normalized data."""
    observations, input_issues = _usable_observations(result.observations)
    growth, growth_issues = _calculate_growth(observations)
    return FinancialAnalysisResult(
        derived_metrics=tuple(growth),
        issues=tuple(input_issues + growth_issues),
    )
