"""Conservative peer suitability and valuation-multiple calculations."""
from __future__ import annotations

from decimal import Decimal
import re
from typing import Iterable

from ipo.models import (
    IPOAmount,
    IPOIssue,
    IPOPeer,
    IPOPeerComparison,
    IPOFinancialSnapshot,
    ValuationMethod,
)


_RELATIVE_METHODS: tuple[ValuationMethod, ...] = (
    "PE",
    "PB",
    "EV_EBITDA",
    "EV_SALES",
)


def compare_peers(
    issue: IPOIssue,
    peers: Iterable[IPOPeer],
) -> tuple[IPOPeerComparison, ...]:
    comparisons: list[IPOPeerComparison] = []
    for peer in peers:
        reasons: list[str] = []
        compatibility = "compatible"
        issue_industry = _normalize(issue.company.industry)
        peer_industry = _normalize(peer.industry)
        issue_model = _normalize(issue.company.business_model)
        peer_model = _normalize(peer.business_model)

        if not peer.selected:
            compatibility = "excluded"
            reasons.append("Peer was not selected for comparison.")
        if not issue_industry or not peer_industry:
            if compatibility != "excluded":
                compatibility = "limited"
            reasons.append("Industry classification is missing.")
        elif issue_industry != peer_industry:
            compatibility = "excluded"
            reasons.append("Peer industry does not match the IPO company.")
        elif issue_model and peer_model and issue_model != peer_model:
            compatibility = "excluded"
            reasons.append("Business models differ despite a shared industry label.")
        elif not issue_model or not peer_model:
            if compatibility != "excluded":
                compatibility = "limited"
            reasons.append("Business model is incomplete; comparability is uncertain.")

        if not issue.currency or not peer.currency:
            if compatibility != "excluded":
                compatibility = "limited"
            reasons.append("Currency is missing; monetary multiples are not comparable.")
        elif issue.currency.casefold() != peer.currency.casefold():
            compatibility = "excluded"
            reasons.append(
                f"Currency mismatch ({issue.currency} vs {peer.currency}); "
                "conversion is not performed."
            )
        if peer.validation_status not in {"verified", "partially_verified"}:
            if compatibility != "excluded":
                compatibility = "limited"
            reasons.append("Peer financial data are not validated.")
        if not peer.provenance:
            if compatibility != "excluded":
                compatibility = "limited"
            reasons.append("Peer data have no source provenance.")
        if not peer.financials.as_of:
            if compatibility != "excluded":
                compatibility = "limited"
            reasons.append("Peer data date is missing.")

        multiples = {
            method: _multiple(peer.financials, peer.currency, method)
            for method in _RELATIVE_METHODS
        }
        comparisons.append(
            IPOPeerComparison(
                peer=peer,
                compatibility=compatibility,
                reasons=tuple(dict.fromkeys(reasons)),
                multiples=multiples,
            )
        )
    return tuple(comparisons)


def peer_multiple_distribution(
    comparisons: Iterable[IPOPeerComparison],
    method: ValuationMethod,
) -> tuple[tuple[str, Decimal], ...]:
    """Return sourced comparable multiples in peer order."""
    return tuple(
        (comparison.peer.name, multiple)
        for comparison in comparisons
        if comparison.compatibility == "compatible"
        and comparison.peer.selected
        and comparison.peer.validation_status in {"verified", "partially_verified"}
        and (multiple := comparison.multiples.get(method)) is not None
        and multiple > 0
    )


def _multiple(
    snapshot: IPOFinancialSnapshot,
    currency: str | None,
    method: ValuationMethod,
) -> Decimal | None:
    if method not in _RELATIVE_METHODS:
        return None
    cap = _to_base(snapshot.market_cap, currency, snapshot.unit)
    if method == "PE":
        denominator = _to_base(snapshot.pat, currency, snapshot.unit)
        return cap / denominator if cap and denominator and denominator > 0 else None
    if method == "PB":
        denominator = _to_base(snapshot.net_worth, currency, snapshot.unit)
        return cap / denominator if cap and denominator and denominator > 0 else None
    enterprise_value = _enterprise_value(snapshot, currency)
    denominator_value = (
        snapshot.ebitda if method == "EV_EBITDA" else snapshot.revenue
    )
    denominator = _to_base(denominator_value, currency, snapshot.unit)
    if (
        enterprise_value is None
        or denominator is None
        or enterprise_value <= 0
        or denominator <= 0
    ):
        return None
    return enterprise_value / denominator


def _enterprise_value(
    snapshot: IPOFinancialSnapshot,
    currency: str | None,
) -> Decimal | None:
    if snapshot.enterprise_value is not None:
        return _to_base(snapshot.enterprise_value, currency, snapshot.unit)
    market_cap = _to_base(snapshot.market_cap, currency, snapshot.unit)
    debt = _to_base(snapshot.debt, currency, snapshot.unit)
    cash = _to_base(snapshot.cash, currency, snapshot.unit)
    if market_cap is None or debt is None or cash is None:
        return None
    return market_cap + debt - cash


def _to_base(
    value: Decimal | None,
    currency: str | None,
    unit: str | None,
) -> Decimal | None:
    if value is None or currency is None or unit is None:
        return None
    return IPOAmount(value, currency, unit).base_units()


def _normalize(value: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (value or "").casefold()).strip()
