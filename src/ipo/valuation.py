"""Relative/DCF valuation, scenario aggregation, and internally calculated EIP."""
from __future__ import annotations

from decimal import Decimal
from typing import Mapping, Sequence

from ipo.financial import canonical_metric, select_financial_observation
from ipo.models import (
    DcfAssumptions,
    IPOFinancialObservation,
    IPOFinancialProfile,
    IPOIssue,
    IPOPeerComparison,
    IPOPremiumEstimate,
    IPOPremiumResult,
    IPOScenarioResult,
    IPOValuationConfig,
    IPOValuationMethodResult,
    IPOValuationResult,
    IPOValuationScenario,
    ScenarioName,
    ValuationMethod,
)
from ipo.peers import peer_multiple_distribution


_SCENARIOS: tuple[ScenarioName, ...] = ("conservative", "base", "optimistic")
_HUNDRED = Decimal("100")


def value_issue(
    issue: IPOIssue,
    profile: IPOFinancialProfile,
    peers: Sequence[IPOPeerComparison],
    config: IPOValuationConfig,
) -> IPOValuationResult:
    """Value post-IPO equity only where financials, terms and sources align."""
    currency = issue.currency
    share_count = issue.resolved_post_issue_shares
    methods: list[IPOValuationMethodResult] = []
    selected_financials, selection_warnings = _select_financials(
        profile,
        config.financial_period,
        config.financial_scope,
    )
    for method in config.methods:
        if method == "DCF":
            methods.append(
                _dcf_method(
                    issue,
                    selected_financials,
                    selection_warnings,
                    config,
                )
            )
        else:
            methods.append(
                _relative_method(
                    issue,
                    selected_financials,
                    selection_warnings,
                    peers,
                    method,
                    config,
                )
            )
    weights = _normalized_weights(methods, config.method_weights)
    warnings = list(selection_warnings)
    if share_count is None or share_count <= 0:
        warnings.append(
            "Post-issue share count is missing; no per-share valuation or EIP can be calculated."
        )
    if not currency:
        warnings.append("Issue currency is missing; monetary valuation is unavailable.")
    if not methods:
        warnings.append("No valuation methods were selected.")
    return IPOValuationResult(
        currency=currency,
        post_issue_shares=share_count,
        methods=tuple(methods),
        method_weights=weights,
        warnings=tuple(dict.fromkeys(warnings)),
    )


def generate_scenarios(
    valuation: IPOValuationResult,
    *,
    configured_risks: Sequence[str] = (),
) -> IPOScenarioResult:
    scenarios: list[IPOValuationScenario] = []
    for name in _SCENARIOS:
        values: list[tuple[ValuationMethod, Decimal, Decimal]] = []
        assumptions: list[str] = []
        references: list[str] = []
        sensitivity: dict[str, Decimal] = {}
        risk_factors: list[str] = list(configured_risks)
        coverage_values: list[float] = []
        confidence_levels: list[str] = []
        for method in valuation.methods:
            value = method.scenario_fair_values_per_share.get(name)
            weight = valuation.method_weights.get(method.method)
            if (
                method.status not in {"available", "warning"}
                or value is None
                or weight is None
            ):
                continue
            values.append((method.method, value, weight))
            assumptions.extend(method.assumptions)
            references.extend(method.evidence_references)
            coverage_values.append(method.data_coverage)
            confidence_levels.append(method.confidence)
            risk_factors.extend(method.warnings)
            if name == "base":
                sensitivity.update(
                    {
                        f"{method.method}:{key}": result
                        for key, result in method.sensitivity.items()
                    }
                )
        if values:
            total_weight = sum((weight for _, _, weight in values), Decimal(0))
            fair_value = sum(
                (value * weight for _, value, weight in values),
                Decimal(0),
            ) / total_weight
            method_values = [value for _, value, _ in values]
            low = min(method_values)
            high = max(method_values)
            methods_used = tuple(method for method, _, _ in values)
            used_weights = {
                method: weight / total_weight for method, _, weight in values
            }
            applied = {
                method.method: method.applied_multiples[name]
                for method in valuation.methods
                if method.method in methods_used
                and name in method.applied_multiples
            }
            coverage = (
                sum(coverage_values) / len(coverage_values)
                if coverage_values
                else 0.0
            )
            confidence = _combine_confidence(confidence_levels)
            status = "verified" if confidence in {"high", "medium"} else "partially_verified"
            explanation = (
                "Weighted combination of available valuation methods using the "
                "displayed weights. No unavailable method contributes a value."
            )
            if len(values) == 1:
                explanation += " Only one valuation method was sufficiently supported."
        else:
            fair_value = low = high = None
            methods_used = ()
            used_weights = {}
            applied = {}
            coverage = 0.0
            confidence = "low"
            status = "missing"
            explanation = (
                "No selected valuation method produced an evidence-backed per-share value."
            )
        scenarios.append(
            IPOValuationScenario(
                name=name,
                fair_value_per_share=fair_value,
                valuation_range_low=low,
                valuation_range_high=high,
                methods_used=methods_used,
                method_weights=used_weights,
                applied_multiples=applied,
                assumptions=tuple(dict.fromkeys(assumptions)),
                evidence_references=tuple(dict.fromkeys(references)),
                risk_factors=tuple(dict.fromkeys(risk_factors)),
                evidence_coverage=coverage,
                confidence=confidence,
                sensitivity=sensitivity,
                validation_status=status,
                explanation=explanation,
            )
        )

    supported = [
        scenario.fair_value_per_share
        for scenario in scenarios
        if scenario.fair_value_per_share is not None
    ]
    warnings = []
    if len(supported) == 3 and len(set(supported)) == 1:
        warnings.append(
            "Scenario values are identical because available peer data have no "
            "dispersion and no distinct DCF assumptions were supplied."
        )
    if any(value is None for value in supported) or not supported:
        warnings.append(
            "One or more valuation scenarios are unavailable; assumptions were not invented."
        )
    return IPOScenarioResult(
        scenarios=tuple(scenarios),
        warnings=tuple(warnings),
    )


def calculate_eip(
    issue: IPOIssue,
    scenarios: IPOScenarioResult,
) -> IPOPremiumResult:
    """Calculate AIxFinance EIP from fair value and only known issue prices."""
    prices = (
        ("lower_price_band", issue.price_band_lower),
        ("upper_price_band", issue.price_band_upper),
        ("price_band_midpoint", issue.price_band_midpoint),
        ("final_issue_price", issue.final_issue_price),
    )
    estimates: list[IPOPremiumEstimate] = []
    warnings: list[str] = []
    if not issue.currency:
        warnings.append("EIP unavailable: issue currency was not supplied.")
    for scenario in scenarios.scenarios:
        fair_value = scenario.fair_value_per_share
        if fair_value is None:
            warnings.append(f"EIP unavailable for {scenario.name}: fair value is missing.")
            continue
        for basis, price in prices:
            if price is None:
                continue
            if price <= 0:
                warnings.append(f"EIP unavailable for {basis}: issue price must be positive.")
                continue
            if not issue.currency:
                continue
            amount = fair_value - price
            percentage = amount / price * _HUNDRED
            estimates.append(
                IPOPremiumEstimate(
                    scenario=scenario.name,
                    price_basis=basis,  # type: ignore[arg-type]
                    fair_value_per_share=fair_value,
                    issue_price=price,
                    premium_amount=amount,
                    premium_percentage=percentage,
                    currency=issue.currency,
                )
            )
    if not any(price is not None for _, price in prices):
        warnings.append(
            "EIP unavailable: no issue price or price band was supplied."
        )
    return IPOPremiumResult(estimates=tuple(estimates), warnings=tuple(dict.fromkeys(warnings)))


def _relative_method(
    issue: IPOIssue,
    selected: Mapping[str, IPOFinancialObservation],
    selection_warnings: Sequence[str],
    peers: Sequence[IPOPeerComparison],
    method: ValuationMethod,
    config: IPOValuationConfig,
) -> IPOValuationMethodResult:
    warnings = list(selection_warnings)
    currency = issue.currency
    shares = issue.resolved_post_issue_shares
    fresh_proceeds, proceeds_warning = _fresh_issue_base(issue)
    if proceeds_warning:
        warnings.append(proceeds_warning)
    if not currency or not shares or shares <= 0 or fresh_proceeds is None:
        return _unavailable_method(
            method,
            "Issue currency, post-issue shares, or fresh-issue amount is unresolved.",
            warnings,
            selected,
        )
    denominator_key = {
        "PE": "pat",
        "PB": "net_worth",
        "EV_EBITDA": "ebitda",
        "EV_SALES": "revenue",
    }.get(method)
    denominator = selected.get(denominator_key or "")
    if denominator is None:
        return _unavailable_method(
            method,
            f"Required issuer financial input '{denominator_key}' is unavailable.",
            warnings,
            selected,
        )
    if denominator.currency and denominator.currency.upper() != currency:
        return _unavailable_method(
            method,
            "Issuer financial currency does not match issue currency.",
            warnings,
            selected,
        )
    denominator_value = denominator.normalized_value
    if denominator_value is None or denominator_value <= 0:
        return _unavailable_method(
            method,
            f"{denominator_key} must be positive for {method} valuation.",
            warnings,
            selected,
        )

    distribution = peer_multiple_distribution(peers, method)
    manual = config.manual_scenario_multiples.get(method)
    if manual:
        multiples = dict(manual)
        peer_names = tuple(name for name, _ in distribution)
        median_value = _quantile([value for _, value in distribution], Decimal("0.5"))
        method_assumptions = [
            "User-entered scenario multiples; review the saved rationale before use.",
            config.manual_multiple_rationales[method],
        ]
        confidence = "low"
        data_coverage = 0.35
        warnings.append("Manual multiples are user assumptions, not observed market facts.")
    elif distribution:
        multiple_values = [value for _, value in distribution]
        multiples = {
            "conservative": _quantile(multiple_values, Decimal("0.25")),
            "base": _quantile(multiple_values, Decimal("0.50")),
            "optimistic": _quantile(multiple_values, Decimal("0.75")),
        }
        peer_names = tuple(name for name, _ in distribution)
        median_value = multiples["base"]
        method_assumptions = [
            "Peer distribution percentiles: 25th percentile / median / 75th percentile.",
            f"Selected peers: {', '.join(peer_names)}.",
        ]
        confidence = "medium" if len(distribution) >= 3 else "low"
        data_coverage = min(1.0, len(distribution) / 5)
        if len(distribution) < 3:
            warnings.append("Fewer than three compatible peers; multiple dispersion is limited.")
    else:
        return _unavailable_method(
            method,
            "No compatible, sourced peer multiple or justified manual multiple is available.",
            warnings,
            selected,
        )

    scenario_values: dict[ScenarioName, Decimal] = {}
    scenario_enterprise_values: dict[ScenarioName, Decimal | None] = {}
    scenario_equity_values: dict[ScenarioName, Decimal | None] = {}
    for name in ("conservative", "base", "optimistic"):
        multiple = multiples[name]
        if multiple <= 0:
            continue
        implied = denominator_value * multiple
        if method in {"EV_EBITDA", "EV_SALES"}:
            enterprise_value = implied
            debt, cash, net_debt_warning = _net_debt(
                selected,
                denominator,
            )
            if net_debt_warning:
                warnings.append(net_debt_warning)
                continue
            assert debt is not None and cash is not None
            equity_before_fresh = enterprise_value - debt + cash
        else:
            enterprise_value = None
            equity_before_fresh = implied
        post_money_equity = equity_before_fresh + fresh_proceeds
        fair_value = post_money_equity / shares
        if fair_value <= 0:
            warnings.append(f"{method} {name} case implies non-positive equity value.")
            continue
        scenario_values[name] = fair_value
        scenario_enterprise_values[name] = enterprise_value
        scenario_equity_values[name] = post_money_equity

    if not scenario_values:
        return _unavailable_method(
            method,
            "All scenario equity values were non-positive or unresolved.",
            warnings,
            selected,
        )
    assumptions = list(method_assumptions)
    assumptions.extend(
        (
            f"Denominator: {denominator.metric_name} = {denominator_value} "
            f"{denominator.normalized_unit} ({denominator.reporting_period}, "
            f"{denominator.reporting_scope}).",
            "Post-issue share count is used; only fresh-issue proceeds are added. "
            "OFS proceeds are not added to company equity.",
        )
    )
    references = tuple(
        dict.fromkeys(
            observation.observation_id
            for observation in selected.values()
            if observation.observation_id
        )
    )
    return IPOValuationMethodResult(
        method=method,
        status="available" if not warnings else "warning",
        scenario_fair_values_per_share=scenario_values,
        enterprise_value=scenario_enterprise_values.get("base"),
        equity_value=scenario_equity_values.get("base"),
        applied_multiples=multiples,
        peer_median=median_value,
        peer_names=peer_names,
        financial_period=denominator.reporting_period,
        financial_scope=denominator.reporting_scope,
        assumptions=tuple(dict.fromkeys(assumptions)),
        evidence_references=references,
        data_coverage=data_coverage,
        confidence=confidence,
        warnings=tuple(dict.fromkeys(warnings)),
        sensitivity={
            "peer_25th_percentile": _quantile(
                [value for _, value in distribution], Decimal("0.25")
            ),
            "peer_75th_percentile": _quantile(
                [value for _, value in distribution], Decimal("0.75")
            ),
        }
        if distribution
        else {},
    )


def _dcf_method(
    issue: IPOIssue,
    selected: Mapping[str, IPOFinancialObservation],
    selection_warnings: Sequence[str],
    config: IPOValuationConfig,
) -> IPOValuationMethodResult:
    warnings = list(selection_warnings)
    shares = issue.resolved_post_issue_shares
    currency = issue.currency
    proceeds, proceeds_warning = _fresh_issue_base(issue)
    if proceeds_warning:
        warnings.append(proceeds_warning)
    required = ("revenue", "operating_cash_flow", "capital_expenditure", "debt", "cash")
    missing = [metric for metric in required if metric not in selected]
    if missing or not currency or not shares or shares <= 0 or proceeds is None:
        warnings.append(
            "DCF requires verified revenue, historical operating cash flow, "
            "capital expenditure, net-debt inputs, issue currency and post-issue shares."
        )
        return _unavailable_method(
            "DCF",
            "Required historical financial and issue inputs are missing.",
            warnings,
            selected,
        )
    revenue = selected["revenue"]
    ocf = selected["operating_cash_flow"]
    capex = selected["capital_expenditure"]
    if any(
        item.currency is not None and item.currency.upper() != currency
        for item in (revenue, ocf, capex, selected["debt"], selected["cash"])
    ):
        return _unavailable_method(
            "DCF",
            "DCF financial inputs do not share the IPO issue currency.",
            warnings,
            selected,
        )
    if revenue.normalized_value is None or revenue.normalized_value <= 0:
        return _unavailable_method(
            "DCF",
            "DCF requires positive verified revenue.",
            warnings,
            selected,
        )
    if ocf.normalized_value is None or capex.normalized_value is None:
        return _unavailable_method(
            "DCF",
            "Historical free cash flow cannot be calculated from the supplied data.",
            warnings,
            selected,
        )
    historical_fcf = ocf.normalized_value - abs(capex.normalized_value)
    assumptions_by_scenario = config.dcf_scenarios
    if set(assumptions_by_scenario) != set(_SCENARIOS):
        return _unavailable_method(
            "DCF",
            "DCF requires explicit assumptions for conservative, base and optimistic cases.",
            warnings,
            selected,
        )
    scenario_values: dict[ScenarioName, Decimal] = {}
    sensitivity: dict[str, Decimal] = {}
    base_enterprise_value: Decimal | None = None
    base_equity_value: Decimal | None = None
    for name in _SCENARIOS:
        assumptions = assumptions_by_scenario[name]
        invalid = assumptions.validate()
        if invalid:
            warnings.extend(f"{name}: {item}" for item in invalid)
            continue
        dcf_values = _calculate_dcf(
            revenue.normalized_value,
            selected["debt"].normalized_value,
            selected["cash"].normalized_value,
            proceeds,
            shares,
            assumptions,
        )
        if dcf_values is None:
            warnings.append(f"{name}: DCF did not produce a positive equity value.")
            continue
        per_share, enterprise_value, equity_value = dcf_values
        scenario_values[name] = per_share
        if name == "base":
            base_enterprise_value = enterprise_value
            base_equity_value = equity_value
        if name == "base":
            for wacc_delta, growth_delta, suffix in (
                (Decimal("0.01"), Decimal(0), "wacc_up_1pct"),
                (Decimal("-0.01"), Decimal(0), "wacc_down_1pct"),
                (Decimal(0), Decimal("0.005"), "growth_up_0_5pct"),
                (Decimal(0), Decimal("-0.005"), "growth_down_0_5pct"),
            ):
                adjusted = DcfAssumptions(
                    **{
                        **assumptions.__dict__,
                        "discount_rate": assumptions.discount_rate + wacc_delta,
                        "terminal_growth": assumptions.terminal_growth + growth_delta,
                    }
                )
                if not adjusted.validate():
                    adjusted_values = _calculate_dcf(
                        revenue.normalized_value,
                        selected["debt"].normalized_value,
                        selected["cash"].normalized_value,
                        proceeds,
                        shares,
                        adjusted,
                    )
                    if adjusted_values is not None:
                        sensitivity[suffix] = adjusted_values[0]
    if not scenario_values:
        return _unavailable_method(
            "DCF",
            "No DCF scenario had complete valid assumptions and positive equity value.",
            warnings,
            selected,
        )
    method_assumptions = [
        "DCF forecast uses explicitly entered scenario assumptions.",
        f"Historical free cash flow: {historical_fcf} {revenue.normalized_unit}; "
        "calculated as operating cash flow less absolute capital expenditure.",
        "Discounted cash flows are firm cash flows; equity value subtracts debt, "
        "adds cash and fresh issue proceeds, then divides by post-issue shares.",
    ]
    method_assumptions.extend(
        f"{name.title()} case: " + _describe_dcf(assumptions_by_scenario[name])
        for name in _SCENARIOS
    )
    return IPOValuationMethodResult(
        method="DCF",
        status="available" if not warnings else "warning",
        scenario_fair_values_per_share=scenario_values,
        enterprise_value=base_enterprise_value,
        equity_value=base_equity_value,
        applied_multiples={},
        peer_median=None,
        peer_names=(),
        financial_period=revenue.reporting_period,
        financial_scope=revenue.reporting_scope,
        assumptions=tuple(method_assumptions),
        evidence_references=tuple(
            selected[key].observation_id for key in required if key in selected
        ),
        data_coverage=min(1.0, len(scenario_values) / 3),
        confidence="medium" if len(scenario_values) == 3 else "low",
        warnings=tuple(dict.fromkeys(warnings)),
        sensitivity=sensitivity,
    )


def _calculate_dcf(
    revenue_base: Decimal,
    debt: Decimal | None,
    cash: Decimal | None,
    fresh_proceeds: Decimal,
    shares: Decimal,
    assumptions: DcfAssumptions,
) -> tuple[Decimal, Decimal, Decimal] | None:
    if (
        debt is None
        or cash is None
        or assumptions.revenue_growth is None
        or assumptions.ebit_margin is None
        or assumptions.tax_rate is None
        or assumptions.depreciation_pct_revenue is None
        or assumptions.capex_pct_revenue is None
        or assumptions.working_capital_pct_revenue_change is None
        or assumptions.discount_rate is None
        or assumptions.terminal_growth is None
    ):
        return None
    previous_revenue = revenue_base
    present_value = Decimal(0)
    final_cash_flow: Decimal | None = None
    for year in range(1, assumptions.forecast_years + 1):
        revenue = previous_revenue * (Decimal(1) + assumptions.revenue_growth)
        ebit = revenue * assumptions.ebit_margin
        tax = max(ebit, Decimal(0)) * assumptions.tax_rate
        depreciation = revenue * assumptions.depreciation_pct_revenue
        capital_expenditure = revenue * assumptions.capex_pct_revenue
        change_working_capital = (
            revenue - previous_revenue
        ) * assumptions.working_capital_pct_revenue_change
        cash_flow = ebit - tax + depreciation - capital_expenditure - change_working_capital
        present_value += cash_flow / (
            (Decimal(1) + assumptions.discount_rate) ** year
        )
        previous_revenue = revenue
        final_cash_flow = cash_flow
    if final_cash_flow is None:
        return None
    terminal_value = (
        final_cash_flow
        * (Decimal(1) + assumptions.terminal_growth)
        / (assumptions.discount_rate - assumptions.terminal_growth)
    )
    terminal_pv = terminal_value / (
        (Decimal(1) + assumptions.discount_rate) ** assumptions.forecast_years
    )
    enterprise_value = present_value + terminal_pv
    equity_value = enterprise_value - debt + cash + fresh_proceeds
    fair_value = equity_value / shares
    return (fair_value, enterprise_value, equity_value) if fair_value > 0 else None


def _select_financials(
    profile: IPOFinancialProfile,
    period: str | None,
    scope: str | None,
) -> tuple[dict[str, IPOFinancialObservation], tuple[str, ...]]:
    metrics = (
        "revenue",
        "ebitda",
        "ebit",
        "pat",
        "net_worth",
        "debt",
        "cash",
        "operating_cash_flow",
        "capital_expenditure",
    )
    selected: dict[str, IPOFinancialObservation] = {}
    warnings: list[str] = []
    for metric in metrics:
        observation, warning = select_financial_observation(
            profile,
            metric,
            period=period,
            scope=scope,
        )
        if observation is not None:
            selected[metric] = observation
        elif warning and any(
            canonical_metric(item.metric_name) == canonical_metric(metric)
            for item in profile.observations
        ):
            warnings.append(warning)
    bases = {
        (
            item.reporting_period,
            item.reporting_scope,
            item.currency,
            item.normalized_unit,
        )
        for item in selected.values()
    }
    if len(bases) > 1:
        warnings.append(
            "Selected financial inputs differ in period, scope, currency or normalized unit."
        )
        selected.clear()
    return selected, tuple(dict.fromkeys(warnings))


def _fresh_issue_base(issue: IPOIssue) -> tuple[Decimal | None, str | None]:
    if issue.issue_type == "ofs":
        if issue.fresh_issue and issue.fresh_issue.amount not in (None, Decimal(0)):
            return None, "OFS-only issue conflicts with a non-zero fresh issue amount."
        return Decimal(0), None
    if issue.fresh_issue is None:
        return None, "Fresh issue proceeds are missing; OFS proceeds are not treated as company cash."
    if issue.currency is None or issue.fresh_issue.currency != issue.currency:
        return None, "Fresh issue proceeds currency does not match the IPO currency."
    amount = issue.fresh_issue.base_units()
    if amount is None:
        return None, "Fresh issue proceeds unit is missing or unsupported."
    return amount, None


def _net_debt(
    selected: Mapping[str, IPOFinancialObservation],
    denominator: IPOFinancialObservation,
) -> tuple[Decimal | None, Decimal | None, str | None]:
    debt = selected.get("debt")
    cash = selected.get("cash")
    if debt is None or cash is None:
        return None, None, "Enterprise-value methods require both debt and cash."
    for item in (debt, cash):
        if (
            item.currency != denominator.currency
            or item.normalized_unit != denominator.normalized_unit
            or item.reporting_period != denominator.reporting_period
            or item.reporting_scope != denominator.reporting_scope
        ):
            return None, None, "Debt/cash must match denominator period, scope, unit and currency."
    return debt.normalized_value, cash.normalized_value, None


def _unavailable_method(
    method: ValuationMethod,
    reason: str,
    warnings: Sequence[str],
    selected: Mapping[str, IPOFinancialObservation],
) -> IPOValuationMethodResult:
    return IPOValuationMethodResult(
        method=method,
        status="unavailable",
        scenario_fair_values_per_share={},
        enterprise_value=None,
        equity_value=None,
        applied_multiples={},
        peer_median=None,
        peer_names=(),
        financial_period=None,
        financial_scope=None,
        assumptions=(),
        evidence_references=tuple(
            item.observation_id for item in selected.values()
        ),
        data_coverage=0.0,
        confidence="low",
        warnings=tuple(dict.fromkeys((*warnings, reason))),
    )


def _normalized_weights(
    methods: Sequence[IPOValuationMethodResult],
    configured: Mapping[ValuationMethod, Decimal],
) -> dict[ValuationMethod, Decimal]:
    available = [
        item
        for item in methods
        if item.status in {"available", "warning"}
        and item.scenario_fair_values_per_share
    ]
    weights = {
        item.method: configured[item.method]
        for item in available
        if item.method in configured
    }
    if not weights and available:
        equal = Decimal(1) / Decimal(len(available))
        return {item.method: equal for item in available}
    if not weights:
        return {}
    total = sum(weights.values(), Decimal(0))
    return {method: value / total for method, value in weights.items()}


def _quantile(values: Sequence[Decimal], fraction: Decimal) -> Decimal:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * Decimal(len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    blend = position - lower
    return ordered[lower] * (Decimal(1) - blend) + ordered[upper] * blend


def _combine_confidence(values: Sequence[str]) -> str:
    if values and all(value == "high" for value in values):
        return "high"
    if values and all(value in {"high", "medium"} for value in values):
        return "medium"
    return "low"


def _describe_dcf(assumptions: DcfAssumptions) -> str:
    return (
        f"revenue growth={assumptions.revenue_growth}, "
        f"EBIT margin={assumptions.ebit_margin}, tax={assumptions.tax_rate}, "
        f"D&A/revenue={assumptions.depreciation_pct_revenue}, "
        f"capex/revenue={assumptions.capex_pct_revenue}, "
        f"working-capital change/revenue change="
        f"{assumptions.working_capital_pct_revenue_change}, "
        f"discount rate={assumptions.discount_rate}, "
        f"terminal growth={assumptions.terminal_growth}, "
        f"years={assumptions.forecast_years}"
    )
