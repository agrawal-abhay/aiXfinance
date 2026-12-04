from __future__ import annotations

from datetime import timezone
from decimal import Decimal

from ipo.providers import (
    parse_official_subscription_csv,
    parse_ipo_snapshot,
    parse_subscription_snapshot,
    validate_issue_metadata,
)


def test_official_snapshot_preserves_company_context_and_unknown_scalar_units():
    result = parse_ipo_snapshot(
        {
            "source_reference": "https://exchange.example/issue-list",
            "issues": [
                {
                    "ipo_id": "EXAMPLE-2026",
                    "company_name": "Example BioSystems",
                    "industry": "Biotechnology",
                    "board": "mainboard",
                    "status": "open",
                    "issue_type": "combined",
                    "issue_size": "125",
                    "currency": "INR",
                    "price_band_lower": "100",
                    "price_band_upper": "110",
                },
                {
                    "ipo_id": "BAD-ROW",
                    "company_name": "Invalid Status Ltd",
                    "status": "openish",
                },
            ],
        },
        provider="nse-official-snapshot",
        exchange="NSE",
    )

    assert result.status == "partial"
    assert len(result.issues) == 1
    issue = result.issues[0]
    assert issue.company.name == "Example BioSystems"
    assert issue.company.industry == "Biotechnology"
    assert issue.issue_size is not None
    assert issue.issue_size.amount == Decimal("125")
    assert issue.issue_size.base_units() is None
    assert issue.provenance[0].source_reference == "https://exchange.example/issue-list"
    assert issue.provenance[0].retrieved_at.tzinfo == timezone.utc
    assert any("row 2 was rejected" in warning for warning in result.warnings)


def test_subscription_import_requires_a_source_and_timezone_aware_observation():
    missing_source = parse_subscription_snapshot(
        {"observations": []},
        provider="nse",
        exchange="NSE",
        issue_id="EXAMPLE-2026",
    )
    assert missing_source.status == "failed"
    assert "source reference" in (missing_source.error or "")

    result = parse_subscription_snapshot(
        {
            "source_reference": "https://exchange.example/subscription.csv",
            "observations": [
                {
                    "category": "retail",
                    "shares_offered": "100",
                    "shares_bid": "250",
                    "observed_at": "2026-03-10T12:00:00+05:30",
                },
                {
                    "category": "qib",
                    "subscription_multiple": "1.5",
                    "observed_at": "2026-03-10T12:00:00",
                },
            ],
        },
        provider="bse-official-subscription",
        exchange="BSE",
        issue_id="EXAMPLE-2026",
    )

    assert result.status == "partial"
    assert len(result.observations) == 1
    observation = result.observations[0]
    assert observation.subscription_multiple == Decimal("2.5")
    assert observation.observed_at.utcoffset() is not None
    assert observation.validation_status == "partially_verified"
    assert observation.provenance.source_url == "https://exchange.example/subscription.csv"
    assert any("row 2 was rejected" in warning for warning in result.warnings)


def test_issue_metadata_validation_reports_gaps_without_filling_them():
    parsed = parse_ipo_snapshot(
        {
            "source_reference": "official reference",
            "issues": [{"ipo_id": "EXAMPLE", "company_name": "Example Foods"}],
        },
        provider="bse-official-snapshot",
        exchange="BSE",
    )
    issue = parsed.issues[0]

    warnings = validate_issue_metadata(issue)

    assert issue.currency is None
    assert issue.price_band_lower is None
    assert issue.resolved_post_issue_shares is None
    assert any("currency" in warning for warning in warnings)
    assert any("Post-issue share count" in warning for warning in warnings)


def test_official_subscription_csv_retains_issue_and_source_provenance():
    result = parse_official_subscription_csv(
        "category,subscription_multiple,shares_offered,shares_bid,observed_at\n"
        "retail,2.0,100,200,2026-03-10T12:00:00+05:30\n",
        exchange="NSE",
        source_url="https://exchange.example/subscription.csv",
        issue_id="EXAMPLE-2026",
    )

    assert result.status == "available"
    observation = result.observations[0]
    assert observation.provenance.source_reference == "EXAMPLE-2026:retail"
    assert observation.provenance.source_url == "https://exchange.example/subscription.csv"
    assert observation.validation_status == "partially_verified"
