"""Replaceable official-data adapters and strict snapshot importers for IPOs."""
from __future__ import annotations

import csv
import json
from dataclasses import replace
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from io import StringIO
from typing import Callable, Mapping, Protocol, Sequence

from ipo.models import (
    IPOAmount,
    IPOCompany,
    IPODataProvenance,
    IPODiscoveryQuery,
    IPOExchange,
    IPOIssue,
    IPOProviderResult,
    IPOSubscriptionObservation,
    IPOSubscriptionProviderResult,
    SubscriptionCategory,
)


class IPOProvider(Protocol):
    """Discovery provider contract; data must carry source attribution."""

    provider_name: str

    def discover(self, query: IPODiscoveryQuery) -> IPOProviderResult: ...


class SubscriptionProvider(Protocol):
    """Fetch exchange-sourced subscription observations for one issue."""

    provider_name: str

    def fetch(self, issue: IPOIssue) -> IPOSubscriptionProviderResult: ...


class _OfficialSnapshotProvider:
    """Adapter for a provider-supplied normalized official JSON snapshot.

    No undocumented exchange endpoint is called by default. A caller may
    inject an official JSON transport once its source contract is verified.
    """

    provider_name = "official-snapshot"

    def __init__(
        self,
        exchange: IPOExchange,
        fetch_snapshot: Callable[[], object] | None = None,
    ) -> None:
        self.exchange = exchange
        self._fetch_snapshot = fetch_snapshot
        self.provider_name = f"{exchange.lower()}-official-snapshot"

    def discover(self, query: IPODiscoveryQuery) -> IPOProviderResult:
        if self._fetch_snapshot is None:
            return IPOProviderResult(
                provider=self.provider_name,
                status="unavailable",
                warnings=(
                    "No verified public exchange API transport is configured. "
                    "Use a manually entered IPO or import an official normalized snapshot.",
                ),
            )
        try:
            payload = self._fetch_snapshot()
            result = parse_ipo_snapshot(
                payload,
                provider=self.provider_name,
                exchange=self.exchange,
            )
        except Exception as exc:
            return IPOProviderResult(
                provider=self.provider_name,
                status="failed",
                error=f"Official snapshot request failed ({type(exc).__name__}).",
            )
        return filter_ipo_provider_result(result, query)


class NSEIPOProvider(_OfficialSnapshotProvider):
    """NSE adapter that accepts a verified official JSON snapshot transport."""

    def __init__(self, fetch_snapshot: Callable[[], object] | None = None) -> None:
        super().__init__("NSE", fetch_snapshot)


class BSEIPOProvider(_OfficialSnapshotProvider):
    """BSE adapter that accepts a verified official JSON snapshot transport."""

    def __init__(self, fetch_snapshot: Callable[[], object] | None = None) -> None:
        super().__init__("BSE", fetch_snapshot)


class _OfficialSubscriptionSnapshotProvider:
    """Provider adapter; default behavior is explicitly unavailable, not guessed."""

    def __init__(
        self,
        exchange: IPOExchange,
        fetch_snapshot: Callable[[IPOIssue], object] | None = None,
    ) -> None:
        self.exchange = exchange
        self.provider_name = f"{exchange.lower()}-official-subscription"
        self._fetch_snapshot = fetch_snapshot

    def fetch(self, issue: IPOIssue) -> IPOSubscriptionProviderResult:
        if self._fetch_snapshot is None:
            return IPOSubscriptionProviderResult(
                provider=self.provider_name,
                status="unavailable",
                warnings=(
                    "No verified public subscription endpoint is configured. "
                    "Import an official exchange CSV snapshot or enter sourced observations.",
                ),
            )
        try:
            payload = self._fetch_snapshot(issue)
            return parse_subscription_snapshot(
                payload,
                provider=self.provider_name,
                exchange=self.exchange,
                issue_id=issue.ipo_id,
            )
        except Exception as exc:
            return IPOSubscriptionProviderResult(
                provider=self.provider_name,
                status="failed",
                error=f"Official subscription request failed ({type(exc).__name__}).",
            )


class NSESubscriptionProvider(_OfficialSubscriptionSnapshotProvider):
    def __init__(
        self,
        fetch_snapshot: Callable[[IPOIssue], object] | None = None,
    ) -> None:
        super().__init__("NSE", fetch_snapshot)


class BSESubscriptionProvider(_OfficialSubscriptionSnapshotProvider):
    def __init__(
        self,
        fetch_snapshot: Callable[[IPOIssue], object] | None = None,
    ) -> None:
        super().__init__("BSE", fetch_snapshot)


def parse_ipo_snapshot(
    payload: object,
    *,
    provider: str,
    exchange: IPOExchange,
) -> IPOProviderResult:
    """Normalize documented snapshot rows without inferring absent issue facts.

    Expected JSON shape: ``{"source_reference": "...", "issues": [...]}``.
    Each row uses IPOIssue field names plus ``company_name`` and optional
    company metadata. This format is deliberately vendor-neutral.
    """
    retrieved_at = datetime.now(timezone.utc)
    if isinstance(payload, (str, bytes)):
        try:
            payload = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            return IPOProviderResult(
                provider=provider,
                status="failed",
                retrieved_at=retrieved_at,
                error=f"Snapshot JSON is malformed ({type(exc).__name__}).",
            )
    if not isinstance(payload, Mapping):
        return IPOProviderResult(
            provider=provider,
            status="failed",
            retrieved_at=retrieved_at,
            error="Snapshot must be a JSON object.",
        )
    rows = payload.get("issues")
    if not isinstance(rows, list):
        return IPOProviderResult(
            provider=provider,
            status="failed",
            retrieved_at=retrieved_at,
            error="Snapshot must contain an 'issues' array.",
        )
    source_reference = _optional_text(payload.get("source_reference"))
    source_url = _optional_text(payload.get("source_url"))
    if source_url is None and _is_url(source_reference):
        source_url = source_reference
    issues: list[IPOIssue] = []
    warnings: list[str] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            warnings.append(f"Snapshot row {index + 1} is not an object and was skipped.")
            continue
        try:
            issue = _issue_from_row(
                row,
                provider=provider,
                exchange=exchange,
                source_reference=source_reference,
                source_url=source_url,
                retrieved_at=retrieved_at,
            )
        except (ValueError, TypeError, InvalidOperation) as exc:
            warnings.append(
                f"Snapshot row {index + 1} was rejected ({type(exc).__name__})."
            )
            continue
        issues.append(issue)
    status = "available" if issues and not warnings else (
        "partial" if issues else "failed"
    )
    return IPOProviderResult(
        provider=provider,
        status=status,
        issues=tuple(issues),
        retrieved_at=retrieved_at,
        source_reference=source_reference,
        warnings=tuple(warnings),
        error=None if issues else "No valid IPO rows were found in the snapshot.",
    )


def filter_ipo_provider_result(
    result: IPOProviderResult,
    query: IPODiscoveryQuery,
) -> IPOProviderResult:
    """Apply local filters without altering provider source records."""
    filtered = tuple(
        issue
        for issue in result.issues
        if (not query.exchanges or issue.exchange in query.exchanges)
        and (not query.boards or issue.board in query.boards)
        and (not query.statuses or issue.status in query.statuses)
        and _within_date_range(issue, query.start_date, query.end_date)
        and (
            not query.company_query
            or query.company_query.casefold()
            in issue.company.name.casefold()
        )
    )
    return IPOProviderResult(
        provider=result.provider,
        status=result.status if filtered else (
            "available" if result.status == "available" else result.status
        ),
        issues=filtered,
        retrieved_at=result.retrieved_at,
        source_reference=result.source_reference,
        warnings=result.warnings,
        error=result.error if filtered else None,
    )


def combine_discovery_results(
    results: Sequence[IPOProviderResult],
) -> tuple[IPOIssue, ...]:
    """Merge exact issue IDs, retaining issue records from both sources."""
    unique: dict[tuple[str, str], IPOIssue] = {}
    for result in results:
        for issue in result.issues:
            key = ((issue.exchange or "").upper(), issue.ipo_id.casefold())
            existing = unique.get(key)
            if existing is None:
                unique[key] = issue
            elif existing != issue:
                merged_provenance = tuple(
                    dict.fromkeys(existing.provenance + issue.provenance)
                )
                unique[key] = replace(
                    existing,
                    provenance=merged_provenance,
                    validation_status="conflict",
                    warnings=existing.warnings
                    + ("Provider records conflict for this issue ID.",),
                )
    return tuple(unique.values())


def validate_issue_metadata(issue: IPOIssue) -> tuple[str, ...]:
    """Report fields required downstream without filling them by assumption."""
    warnings: list[str] = []
    if issue.currency is None:
        warnings.append("Issue currency is not specified.")
    if issue.price_band_lower is None and issue.final_issue_price is None:
        warnings.append("No issue price is available for estimated premium analysis.")
    if issue.resolved_post_issue_shares is None:
        warnings.append("Post-issue share count is unavailable for per-share valuation.")
    if issue.issue_type == "unknown":
        warnings.append("Fresh issue versus offer-for-sale composition is unknown.")
    if not issue.provenance and not issue.official_references:
        warnings.append("No source reference accompanies the issue metadata.")
    for label, amount in (
        ("Issue size", issue.issue_size),
        ("Fresh issue amount", issue.fresh_issue),
        ("Offer-for-sale amount", issue.ofs),
    ):
        if amount is not None and amount.amount is not None and amount.base_units() is None:
            warnings.append(f"{label} has no recognized unit; it is not normalized.")
    return tuple(warnings)


def parse_subscription_snapshot(
    payload: object,
    *,
    provider: str,
    exchange: IPOExchange,
    issue_id: str,
) -> IPOSubscriptionProviderResult:
    """Normalize a vendor-neutral official subscription snapshot."""
    retrieved_at = datetime.now(timezone.utc)
    if isinstance(payload, (str, bytes)):
        try:
            payload = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            return IPOSubscriptionProviderResult(
                provider=provider,
                status="failed",
                retrieved_at=retrieved_at,
                error=f"Subscription JSON is malformed ({type(exc).__name__}).",
            )
    if not isinstance(payload, Mapping) or not isinstance(payload.get("observations"), list):
        return IPOSubscriptionProviderResult(
            provider=provider,
            status="failed",
            retrieved_at=retrieved_at,
            error="Subscription snapshot must contain an observations array.",
        )
    source_reference = _optional_text(payload.get("source_reference"))
    source_url = _optional_text(payload.get("source_url"))
    if source_url is None and _is_url(source_reference):
        source_url = source_reference
    if not source_reference:
        return IPOSubscriptionProviderResult(
            provider=provider,
            status="failed",
            retrieved_at=retrieved_at,
            error="Subscription snapshot is missing its official source reference.",
        )
    observations: list[IPOSubscriptionObservation] = []
    warnings: list[str] = []
    for index, row in enumerate(payload["observations"]):
        if not isinstance(row, Mapping):
            warnings.append(f"Subscription row {index + 1} is not an object.")
            continue
        try:
            category = _normalize_category(row.get("category"))
            observed_at = _parse_datetime(row.get("observed_at"))
            shares_offered = _decimal(row.get("shares_offered"))
            shares_bid = _decimal(row.get("shares_bid"))
            multiple = _decimal(row.get("subscription_multiple"))
            if multiple is None and shares_offered and shares_bid is not None:
                multiple = shares_bid / shares_offered
            provenance = IPODataProvenance(
                provider=provider,
                retrieved_at=retrieved_at,
                source_url=source_url,
                source_reference=(
                    _optional_text(row.get("source_reference"))
                    or (
                        source_reference
                        if source_url is None
                        else None
                    )
                    or f"{issue_id}:{category}"
                ),
            )
            observations.append(
                IPOSubscriptionObservation(
                    category=category,
                    subscription_multiple=multiple,
                    shares_offered=shares_offered,
                    shares_bid=shares_bid,
                    observed_at=observed_at,
                    exchange=exchange,
                    provenance=provenance,
                    validation_status="partially_verified",
                )
            )
        except (ValueError, TypeError, InvalidOperation) as exc:
            warnings.append(
                f"Subscription row {index + 1} was rejected ({type(exc).__name__})."
            )
    return IPOSubscriptionProviderResult(
        provider=provider,
        status="available" if observations and not warnings else (
            "partial" if observations else "failed"
        ),
        observations=tuple(observations),
        retrieved_at=retrieved_at,
        warnings=tuple(warnings),
        error=None if observations else "No valid subscription observations were found.",
    )


def parse_official_subscription_csv(
    text: str,
    *,
    exchange: IPOExchange,
    source_url: str,
    provider: str = "official-csv-import",
    issue_id: str = "manual-import",
    source_reference: str | None = None,
) -> IPOSubscriptionProviderResult:
    """Import an exchange-downloaded CSV with explicit source and timestamps.

    Required headers: category, subscription_multiple, shares_offered,
    shares_bid, observed_at. Blanks stay missing.
    """
    reference = source_reference or source_url
    if not reference.strip():
        return IPOSubscriptionProviderResult(
            provider=provider,
            status="failed",
            error="An official source URL or reference is required.",
        )
    try:
        payload = list(csv.DictReader(StringIO(text)))
    except csv.Error as exc:
        return IPOSubscriptionProviderResult(
            provider=provider,
            status="failed",
            error=f"CSV could not be read ({type(exc).__name__}).",
        )
    normalized_rows = [
        {
            "category": row.get("category"),
            "subscription_multiple": row.get("subscription_multiple"),
            "shares_offered": row.get("shares_offered"),
            "shares_bid": row.get("shares_bid"),
            "observed_at": row.get("observed_at"),
        }
        for row in payload
    ]
    return parse_subscription_snapshot(
        {
            "source_reference": reference,
            "source_url": source_url if _is_url(source_url) else None,
            "observations": normalized_rows,
        },
        provider=provider,
        exchange=exchange,
        issue_id=issue_id,
    )


def _issue_from_row(
    row: Mapping[str, object],
    *,
    provider: str,
    exchange: IPOExchange,
    source_reference: str | None,
    source_url: str | None,
    retrieved_at: datetime,
) -> IPOIssue:
    company_name = _required_text(row.get("company_name"))
    ipo_id = _required_text(row.get("ipo_id"))
    industry = _optional_text(row.get("industry"))
    company = IPOCompany(
        name=company_name,
        identifier=_optional_text(row.get("company_identifier")),
        industry=industry,
        business_model=_optional_text(row.get("business_model")),
        aliases=_string_tuple(row.get("aliases")),
        website=_optional_text(row.get("website")),
    )
    provenance = IPODataProvenance(
        provider=provider,
        retrieved_at=retrieved_at,
        source_url=_optional_text(row.get("source_url")) or source_url,
        source_reference=(
            _optional_text(row.get("source_reference")) or source_reference
        ),
    )
    issue_currency = _optional_text(row.get("currency"))
    return IPOIssue(
        ipo_id=ipo_id,
        company=company,
        exchange=exchange,
        board=_one_of(row.get("board"), {"mainboard", "sme"}),
        status=_one_of(
            row.get("status"),
            {
                "upcoming",
                "open",
                "closed",
                "allotment_pending",
                "listed",
                "withdrawn",
                "cancelled",
                "unknown",
            },
            "unknown",
        ),
        issue_type=_one_of(
            row.get("issue_type"),
            {"fresh_issue", "ofs", "combined", "unknown"},
            "unknown",
        ),
        open_date=_parse_date(row.get("open_date")),
        close_date=_parse_date(row.get("close_date")),
        allotment_date=_parse_date(row.get("allotment_date")),
        listing_date=_parse_date(row.get("listing_date")),
        price_band_lower=_decimal(row.get("price_band_lower")),
        price_band_upper=_decimal(row.get("price_band_upper")),
        final_issue_price=_decimal(row.get("final_issue_price")),
        currency=issue_currency,
        lot_size=_integer(row.get("lot_size")),
        issue_size=_amount(row.get("issue_size"), issue_currency),
        fresh_issue=_amount(row.get("fresh_issue"), issue_currency),
        ofs=_amount(row.get("ofs"), issue_currency),
        face_value=_amount(row.get("face_value"), issue_currency),
        pre_issue_shares=_decimal(row.get("pre_issue_shares")),
        fresh_issue_shares=_decimal(row.get("fresh_issue_shares")),
        post_issue_shares=_decimal(row.get("post_issue_shares")),
        promoter_holding_before=_decimal(row.get("promoter_holding_before")),
        promoter_holding_after=_decimal(row.get("promoter_holding_after")),
        promoters=_string_tuple(row.get("promoters")),
        lead_managers=_string_tuple(row.get("lead_managers")),
        registrar=_optional_text(row.get("registrar")),
        drhp_url=_optional_text(row.get("drhp_url")),
        rhp_url=_optional_text(row.get("rhp_url")),
        official_references=_string_tuple(row.get("official_references")),
        provenance=(provenance,),
        validation_status="partially_verified",
    )


def _amount(value: object, currency: str | None) -> IPOAmount | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        amount = _decimal(value.get("amount"))
        if amount is None:
            return None
        return IPOAmount(
            amount=amount,
            currency=_optional_text(value.get("currency")) or currency,
            unit=_optional_text(value.get("unit")),
        )
    amount = _decimal(value)
    return IPOAmount(amount, currency, None) if amount is not None else None


def _within_date_range(
    issue: IPOIssue,
    start: date | None,
    end: date | None,
) -> bool:
    relevant_date = issue.open_date or issue.listing_date or issue.close_date
    if relevant_date is None:
        return start is None and end is None
    return (start is None or relevant_date >= start) and (
        end is None or relevant_date <= end
    )


def _required_text(value: object) -> str:
    text = _optional_text(value)
    if not text:
        raise ValueError("Required text is missing.")
    return text


def _optional_text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _is_url(value: str | None) -> bool:
    return bool(value and value.casefold().startswith(("https://", "http://")))


def _string_tuple(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return tuple(part.strip() for part in value.split(",") if part.strip())
    if isinstance(value, Sequence):
        return tuple(str(part).strip() for part in value if str(part).strip())
    return ()


def _decimal(value: object) -> Decimal | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, Decimal):
        parsed = value
    else:
        parsed = Decimal(str(value).replace(",", "").strip())
    if not parsed.is_finite():
        raise ValueError("Numeric value must be finite.")
    return parsed


def _integer(value: object) -> int | None:
    parsed = _decimal(value)
    if parsed is None:
        return None
    if parsed != parsed.to_integral_value():
        raise ValueError("Expected an integer.")
    return int(parsed)


def _parse_date(value: object) -> date | None:
    text = _optional_text(value)
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        for pattern in ("%d-%b-%Y", "%d/%m/%Y", "%d-%m-%Y"):
            try:
                return datetime.strptime(text, pattern).date()
            except ValueError:
                continue
    raise ValueError("Date must use ISO, DD-Mon-YYYY or DD/MM/YYYY format.")


def _parse_datetime(value: object) -> datetime:
    text = _required_text(value)
    parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("Timestamp must include a timezone.")
    return parsed


def _normalize_category(value: object) -> SubscriptionCategory:
    normalized = (_optional_text(value) or "").casefold().replace(" ", "_")
    aliases = {"non_institutional": "nii", "non_institutional_investors": "nii"}
    normalized = aliases.get(normalized, normalized)
    allowed = {
        "retail",
        "nii",
        "qib",
        "employee",
        "shareholder",
        "total",
        "other",
    }
    if normalized not in allowed:
        raise ValueError("Unsupported subscription category.")
    return normalized  # type: ignore[return-value]


def _one_of(value, options: set[str], fallback=None):
    text = _optional_text(value)
    if text is None:
        return fallback
    normalized = text.casefold().replace(" ", "_")
    if normalized in options:
        return normalized
    raise ValueError(f"Value {value!r} is not supported.")
