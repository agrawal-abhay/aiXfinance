"""IPO-specific profile views over the shared extraction and normalization output."""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from decimal import Decimal
from typing import Iterable, Sequence

from models.financial import FinancialNormalizationResult, NormalizedObservation

from ipo.models import IPOFinancialObservation, IPOFinancialProfile, IPOKPI


_METRIC_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("revenue", (r"\brevenue\b", r"\bturnover\b", r"\bsales\b")),
    ("ebitda", (r"\bebitda\b", r"\bearnings before interest.*depreciation")),
    ("ebit", (r"\bebit\b", r"\boperating profit\b", r"\boperating income\b")),
    ("pat", (r"\bpat\b", r"\bprofit after tax\b", r"\bprofit for the year\b", r"\bnet profit\b")),
    ("eps", (r"\beps\b", r"\bearning per share\b")),
    ("net_worth", (r"\bnet worth\b", r"\bshareholders.? equity\b", r"\btotal equity\b")),
    ("debt", (r"\bborrowings?\b", r"\btotal debt\b", r"\bfinancial liabilities\b")),
    ("cash", (r"\bcash and cash equivalents?\b", r"\bcash equivalents?\b")),
    ("operating_cash_flow", (r"\boperating cash flow\b", r"\bcash generated from operations\b")),
    ("capital_expenditure", (r"\bcapital expenditure\b", r"\bcapex\b", r"\bpurchase of property")),
    ("total_assets", (r"\btotal assets?\b",)),
    ("total_liabilities", (r"\btotal liabilities\b",)),
    ("working_capital", (r"\bworking capital\b",)),
    ("roe", (r"\breturn on equity\b", r"\broe\b")),
    ("roce", (r"\breturn on capital employed\b", r"\broce\b")),
    ("depreciation", (r"\bdepreciation and amorti[sz]ation\b", r"\bdepreciation\b")),
)


def canonical_metric(label: str) -> str:
    normalized = " ".join(label.casefold().replace("&", " and ").split())
    for metric, patterns in _METRIC_PATTERNS:
        if any(re.search(pattern, normalized) for pattern in patterns):
            return metric
    return normalized


def build_financial_profile(
    results: Sequence[FinancialNormalizationResult],
) -> IPOFinancialProfile:
    """Preserve all source observations and calculate only compatible IPO KPIs."""
    observations: list[IPOFinancialObservation] = []
    warnings: list[str] = []
    for result in results:
        warnings.extend(issue.message for issue in result.issues)
        for normalized in result.observations:
            observations.append(_profile_observation(normalized))
    kpis = _calculate_kpis(observations)
    warnings.extend(_detect_conflicts(observations))
    return IPOFinancialProfile(
        observations=tuple(observations),
        kpis=kpis,
        warnings=tuple(dict.fromkeys(warnings)),
    )


def _profile_observation(item: NormalizedObservation) -> IPOFinancialObservation:
    original = item.original
    observation_id = item.reference_id.strip() or _fallback_id(item)
    if item.duplicate_status == "conflict" or original.validation_status == "conflict":
        validation = "conflict"
    elif original.value is None or original.validation_status == "missing":
        validation = "missing"
    elif item.validation_status == "valid" and original.validation_status == "verified":
        validation = "verified"
    else:
        validation = "partially_verified" if item.validation_status == "warning" else "unverified"
    return IPOFinancialObservation(
        observation_id=observation_id,
        metric_name=canonical_metric(original.metric_name or original.original_label),
        original_label=original.original_label,
        reported_value=original.value,
        original_value=original.original_value,
        reported_unit=original.unit,
        currency=item.currency or original.currency,
        normalized_value=item.normalized_value,
        normalized_unit=item.normalized_unit,
        reporting_period=original.reporting_period,
        period_year=item.period.year,
        period_type=item.period.period_type,
        reporting_scope=item.scope_label or original.context,
        segment=original.segment,
        source_document_id=original.source_document_id,
        source_document_name=original.source_document_name,
        source_location=original.source_location,
        evidence=original.evidence,
        validation_status=validation,
        duplicate_status=item.duplicate_status,
        warnings=item.issues,
    )


def _fallback_id(item: NormalizedObservation) -> str:
    original = item.original
    basis = "|".join(
        (
            original.source_document_id,
            original.metric_name,
            original.reporting_period or "",
            original.evidence,
        )
    )
    return hashlib.sha256(basis.encode("utf-8")).hexdigest()[:20]


def _calculate_kpis(
    observations: Sequence[IPOFinancialObservation],
) -> tuple[IPOKPI, ...]:
    eligible = [
        item
        for item in observations
        if item.validation_status in {"verified", "partially_verified"}
        and item.duplicate_status == "unique"
        and item.normalized_value is not None
        and item.normalized_unit is not None
    ]
    by_key: dict[tuple[object, ...], list[IPOFinancialObservation]] = defaultdict(list)
    for item in eligible:
        by_key[
            (
                item.period_year,
                item.reporting_period,
                item.reporting_scope,
                item.currency,
                item.normalized_unit,
            )
        ].append(item)

    kpis: list[IPOKPI] = []
    for group in by_key.values():
        metrics: dict[str, IPOFinancialObservation] = {}
        conflicted_metrics: set[str] = set()
        for item in group:
            key = canonical_metric(item.metric_name)
            if key in conflicted_metrics:
                continue
            if key not in metrics:
                metrics[key] = item
            elif metrics[key].normalized_value != item.normalized_value:
                kpis.append(
                    IPOKPI(
                        metric_name=f"{key} (period conflict)",
                        value=None,
                        unit=item.normalized_unit or "unknown",
                        reporting_period=item.reporting_period,
                        scope=item.reporting_scope,
                        formula="Not calculated",
                        source_observation_ids=(
                            metrics[key].observation_id,
                            item.observation_id,
                        ),
                        status="conflict",
                        explanation=(
                            "Conflicting reported observations exist for the same "
                            "period, scope, currency and normalized unit."
                        ),
                    )
                )
                metrics.pop(key, None)
                conflicted_metrics.add(key)

        for numerator, denominator, label in (
            ("ebitda", "revenue", "ebitda_margin"),
            ("ebit", "revenue", "ebit_margin"),
            ("pat", "revenue", "pat_margin"),
            ("debt", "net_worth", "debt_to_equity"),
            ("operating_cash_flow", "pat", "cash_conversion"),
        ):
            first = metrics.get(numerator)
            second = metrics.get(denominator)
            if first is None or second is None:
                continue
            value = _ratio(first.normalized_value, second.normalized_value)
            if value is None:
                continue
            is_margin = label.endswith("_margin")
            displayed = value * 100 if is_margin else value
            kpis.append(
                IPOKPI(
                    metric_name=label,
                    value=displayed,
                    unit="percent" if is_margin else "ratio",
                    reporting_period=first.reporting_period,
                    scope=first.reporting_scope,
                    formula=(
                        f"{numerator} / {denominator} × "
                        + ("100" if is_margin else "1")
                    ),
                    source_observation_ids=(
                        first.observation_id,
                        second.observation_id,
                    ),
                    status="valid",
                    explanation="Calculated from compatible validated observations.",
                )
            )

        for key in ("roe", "roce"):
            item = metrics.get(key)
            if item is not None:
                kpis.append(
                    IPOKPI(
                        metric_name=key,
                        value=item.normalized_value,
                        unit=item.normalized_unit or "unknown",
                        reporting_period=item.reporting_period,
                        scope=item.reporting_scope,
                        formula="Reported; no recomputation performed",
                        source_observation_ids=(item.observation_id,),
                        status="valid",
                        explanation="Reported value retained without reinterpretation.",
                    )
                )

    by_metric: dict[str, list[IPOFinancialObservation]] = defaultdict(list)
    for item in eligible:
        by_metric[canonical_metric(item.metric_name)].append(item)
    for metric in ("revenue", "ebitda", "pat"):
        ordered = sorted(
            by_metric.get(metric, ()),
            key=lambda item: (item.period_year or 0, item.reporting_period or ""),
        )
        for previous, current in zip(ordered, ordered[1:]):
            if (
                previous.period_year is None
                or current.period_year != previous.period_year + 1
                or previous.reporting_scope != current.reporting_scope
                or previous.period_type != current.period_type
                or previous.currency != current.currency
                or previous.normalized_unit != current.normalized_unit
                or previous.duplicate_status != "unique"
                or current.duplicate_status != "unique"
            ):
                continue
            if previous.normalized_value in (None, Decimal(0)):
                continue
            assert current.normalized_value is not None
            assert previous.normalized_value is not None
            growth = (
                current.normalized_value - previous.normalized_value
            ) / abs(previous.normalized_value) * Decimal(100)
            kpis.append(
                IPOKPI(
                    metric_name=f"{metric}_growth",
                    value=growth,
                    unit="percent",
                    reporting_period=current.reporting_period,
                    scope=current.reporting_scope,
                    formula=f"({metric}_current - {metric}_prior) / abs({metric}_prior) × 100",
                    source_observation_ids=(
                        previous.observation_id,
                        current.observation_id,
                    ),
                    status="valid",
                    explanation="Year-over-year growth; periods, scope, currency and units match.",
                )
            )
    return tuple(kpis)


def _ratio(
    numerator: Decimal | None,
    denominator: Decimal | None,
) -> Decimal | None:
    if numerator is None or denominator in (None, Decimal(0)):
        return None
    return numerator / denominator


def _detect_conflicts(
    observations: Iterable[IPOFinancialObservation],
) -> tuple[str, ...]:
    grouped: dict[tuple[object, ...], list[IPOFinancialObservation]] = defaultdict(list)
    for item in observations:
        if item.validation_status not in {"verified", "partially_verified"}:
            continue
        grouped[
            (
                canonical_metric(item.metric_name),
                item.reporting_period,
                item.reporting_scope,
                item.currency,
                item.normalized_unit,
            )
        ].append(item)
    return tuple(
        f"Conflicting values for {key[0]} in {key[1] or 'an unspecified period'} "
        f"({key[2] or 'scope unknown'})."
        for key, items in grouped.items()
        if len({item.normalized_value for item in items}) > 1
    )


def select_financial_observation(
    profile: IPOFinancialProfile,
    metric: str,
    *,
    period: str | None = None,
    scope: str | None = None,
) -> tuple[IPOFinancialObservation | None, str | None]:
    """Return one unambiguous validated metric or explain why it is unavailable."""
    candidates = [
        item
        for item in profile.observations
        if canonical_metric(item.metric_name) == canonical_metric(metric)
        and item.validation_status == "verified"
        and item.duplicate_status == "unique"
        and item.normalized_value is not None
        and item.normalized_unit is not None
    ]
    if period:
        candidates = [
            item
            for item in candidates
            if (item.reporting_period or "").casefold() == period.casefold()
        ]
    if scope:
        candidates = [
            item
            for item in candidates
            if (item.reporting_scope or "").casefold() == scope.casefold()
        ]
    if not candidates:
        return None, f"No verified {metric} observation matches the selected period/scope."
    scopes = {item.reporting_scope for item in candidates}
    if not scope and len(scopes) > 1:
        return None, f"{metric} has multiple reporting scopes; select one explicitly."
    years = [item.period_year for item in candidates if item.period_year is not None]
    if not period and years:
        latest = max(years)
        candidates = [
            item for item in candidates if item.period_year == latest
        ]
    if len(candidates) != 1:
        return None, f"{metric} has multiple conflicting or repeated source observations."
    return candidates[0], None
