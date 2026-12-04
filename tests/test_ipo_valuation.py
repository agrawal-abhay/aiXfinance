from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

from ipo.models import (
    DcfAssumptions,
    IPOAmount,
    IPOCompany,
    IPODataProvenance,
    IPOFinancialObservation,
    IPOFinancialProfile,
    IPOFinancialSnapshot,
    IPOIssue,
    IPOPeer,
    IPOValuationConfig,
)
from ipo.peers import compare_peers
from ipo.valuation import calculate_eip, generate_scenarios, value_issue


_NOW = datetime(2026, 3, 10, 12, tzinfo=timezone.utc)


def _issue(issue_type: str = "fresh_issue") -> IPOIssue:
    return IPOIssue(
        ipo_id="EXAMPLE-IPO",
        company=IPOCompany(
            name="Example Systems",
            industry="Software",
            business_model="enterprise software",
        ),
        exchange="NSE",
        status="upcoming",
        issue_type=issue_type,  # type: ignore[arg-type]
        price_band_lower=Decimal("100"),
        price_band_upper=Decimal("110"),
        currency="INR",
        pre_issue_shares=Decimal("9000000"),
        fresh_issue_shares=Decimal("1000000") if issue_type != "ofs" else None,
        post_issue_shares=Decimal("10000000"),
        fresh_issue=(
            IPOAmount(Decimal("100000000"), "INR", "rupees")
            if issue_type != "ofs"
            else None
        ),
        provenance=(
            IPODataProvenance(
                provider="official-snapshot",
                retrieved_at=_NOW,
                source_reference="official issue reference",
            ),
        ),
        validation_status="partially_verified",
    )


def _observation(metric: str, value: str, identifier: str) -> IPOFinancialObservation:
    return IPOFinancialObservation(
        observation_id=identifier,
        metric_name=metric,
        original_label=metric,
        reported_value=Decimal(value),
        original_value=value,
        reported_unit="rupees",
        currency="INR",
        normalized_value=Decimal(value),
        normalized_unit="rupees",
        reporting_period="FY2025",
        period_year=2025,
        period_type="annual",
        reporting_scope="consolidated",
        segment=None,
        source_document_id="document-1",
        source_document_name="prospectus.pdf",
        source_location=None,
        evidence=f"{metric} was reported as {value} rupees.",
        validation_status="verified",
    )


def _profile(*metrics: tuple[str, str]) -> IPOFinancialProfile:
    return IPOFinancialProfile(
        observations=tuple(
            _observation(metric, value, f"obs-{metric}")
            for metric, value in metrics
        )
    )


def _peer(name: str, market_cap: str) -> IPOPeer:
    return IPOPeer(
        name=name,
        ticker=name.upper(),
        exchange="NSE",
        industry="Software",
        business_model="enterprise software",
        currency="INR",
        financials=_peer_financials(market_cap),
        provenance=(
            IPODataProvenance(
                provider="manual-official-snapshot",
                retrieved_at=_NOW,
                source_reference=f"source:{name}",
            ),
        ),
        validation_status="partially_verified",
    )


def _peer_financials(market_cap: str) -> IPOFinancialSnapshot:
    return IPOFinancialSnapshot(
        pat=Decimal("100000000"),
        net_worth=Decimal("500000000"),
        market_cap=Decimal(market_cap),
        unit="rupees",
        reporting_period="FY2025",
        as_of=date(2026, 3, 1),
    )


def test_peer_percentiles_produce_distinct_scenarios_and_preserve_sources():
    issue = _issue()
    profile = _profile(("pat", "100000000"))
    peers = compare_peers(
        issue,
        (
            _peer("Peer A", "1000000000"),
            _peer("Peer B", "1500000000"),
            _peer("Peer C", "2000000000"),
        ),
    )

    valuation = value_issue(
        issue,
        profile,
        peers,
        IPOValuationConfig(methods=("PE",)),
    )
    scenarios = generate_scenarios(valuation)
    eip = calculate_eip(issue, scenarios)

    method = valuation.methods[0]
    assert method.peer_names == ("Peer A", "Peer B", "Peer C")
    assert method.applied_multiples["conservative"] == Decimal("12.50")
    assert method.applied_multiples["base"] == Decimal("15.0")
    assert method.applied_multiples["optimistic"] == Decimal("17.50")
    assert method.scenario_fair_values_per_share["base"] == Decimal("160")
    assert all(item.fair_value_per_share is not None for item in scenarios.scenarios)
    assert len(eip.estimates) == 9
    assert eip.label.endswith("not actual grey-market GMP.")


def test_ofs_only_valuation_does_not_add_ofs_proceeds_to_company_equity():
    issue = _issue("ofs")
    peers = compare_peers(
        issue,
        (_peer("Peer A", "1000000000"),),
    )

    valuation = value_issue(
        issue,
        _profile(("pat", "100000000")),
        peers,
        IPOValuationConfig(methods=("PE",)),
    )

    assert valuation.methods[0].scenario_fair_values_per_share["base"] == Decimal("100")
    assert any("OFS proceeds are not added" in item for item in valuation.methods[0].assumptions)


def test_dcf_requires_and_uses_three_ordered_explicit_scenarios():
    issue = _issue()
    profile = _profile(
        ("revenue", "1000000000"),
        ("operating_cash_flow", "150000000"),
        ("capital_expenditure", "40000000"),
        ("debt", "200000000"),
        ("cash", "50000000"),
    )
    scenarios = {
        "conservative": DcfAssumptions(
            revenue_growth=Decimal("0.02"),
            ebit_margin=Decimal("0.15"),
            tax_rate=Decimal("0.25"),
            depreciation_pct_revenue=Decimal("0.03"),
            capex_pct_revenue=Decimal("0.04"),
            working_capital_pct_revenue_change=Decimal("0.10"),
            discount_rate=Decimal("0.12"),
            terminal_growth=Decimal("0.02"),
        ),
        "base": DcfAssumptions(
            revenue_growth=Decimal("0.05"),
            ebit_margin=Decimal("0.16"),
            tax_rate=Decimal("0.25"),
            depreciation_pct_revenue=Decimal("0.03"),
            capex_pct_revenue=Decimal("0.04"),
            working_capital_pct_revenue_change=Decimal("0.10"),
            discount_rate=Decimal("0.10"),
            terminal_growth=Decimal("0.02"),
        ),
        "optimistic": DcfAssumptions(
            revenue_growth=Decimal("0.08"),
            ebit_margin=Decimal("0.17"),
            tax_rate=Decimal("0.25"),
            depreciation_pct_revenue=Decimal("0.03"),
            capex_pct_revenue=Decimal("0.04"),
            working_capital_pct_revenue_change=Decimal("0.10"),
            discount_rate=Decimal("0.09"),
            terminal_growth=Decimal("0.025"),
        ),
    }

    valuation = value_issue(
        issue,
        profile,
        (),
        IPOValuationConfig(methods=("DCF",), dcf_scenarios=scenarios),
    )

    assert valuation.methods[0].status == "available", valuation.methods[0].warnings
    values = valuation.methods[0].scenario_fair_values_per_share
    assert values["conservative"] < values["base"] < values["optimistic"]
    assert valuation.methods[0].sensitivity


def test_dcf_rejects_missing_or_invalid_assumptions():
    assert DcfAssumptions().validate()
    invalid = DcfAssumptions(
        revenue_growth=Decimal("0.05"),
        ebit_margin=Decimal("0.15"),
        tax_rate=Decimal("0.25"),
        depreciation_pct_revenue=Decimal("0.03"),
        capex_pct_revenue=Decimal("0.04"),
        working_capital_pct_revenue_change=Decimal("0.1"),
        discount_rate=Decimal("0.05"),
        terminal_growth=Decimal("0.05"),
    )
    assert any("discount_rate must exceed" in item for item in invalid.validate())

    valid = DcfAssumptions(
        revenue_growth=Decimal("0.05"),
        ebit_margin=Decimal("0.15"),
        tax_rate=Decimal("0.25"),
        depreciation_pct_revenue=Decimal("0.03"),
        capex_pct_revenue=Decimal("0.04"),
        working_capital_pct_revenue_change=Decimal("0.1"),
        discount_rate=Decimal("0.1"),
        terminal_growth=Decimal("0.02"),
    )
    with pytest.raises(ValueError, match="scenario assumptions must be distinct"):
        IPOValuationConfig(
            methods=("DCF",),
            dcf_scenarios={
                "conservative": valid,
                "base": valid,
                "optimistic": valid,
            },
        )
