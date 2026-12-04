"""Deterministic normalization and validation for extracted financial observations."""
from __future__ import annotations

import calendar
import re
import unicodedata
from collections import defaultdict
from dataclasses import replace
from datetime import date
from decimal import Decimal, InvalidOperation

from models.financial import (
    FinancialExtractionResult,
    FinancialNormalizationResult,
    FinancialObservation,
    NormalizationIssue,
    NormalizedObservation,
    NormalizedPeriod,
)
_NUMBER_PATTERN = re.compile(
    r"(?<![\w.])[-+]?\(?\d[\d,]*(?:\.\d+)?%?\)?(?![\w.])"
)


_SCALE_ALIASES: tuple[tuple[str, Decimal, tuple[str, ...]], ...] = (
    ("trillion", Decimal("1000000000000"), ("trillion", "trn")),
    ("billion", Decimal("1000000000"), ("billion", "bn")),
    ("million", Decimal("1000000"), ("million", "mn")),
    ("lakh", Decimal("100000"), ("lakh", "lakhs", "lac", "lacs")),
    ("crore", Decimal("10000000"), ("crore", "crores", "cr")),
    ("thousand", Decimal("1000"), ("thousand", "thousands")),
)
_CURRENCY_CODES = {
    "AED", "ARS", "AUD", "BDT", "BRL", "CAD", "CHF", "CLP", "CNY", "COP",
    "CZK", "DKK", "EGP", "EUR", "GBP", "HKD", "HUF", "IDR", "ILS", "INR",
    "JPY", "KES", "KRW", "KWD", "LKR", "MXN", "MYR", "NGN", "NOK", "NZD",
    "PKR", "PHP", "PLN", "QAR", "RON", "SAR", "SEK", "SGD", "THB", "TRY",
    "TWD", "UAH", "USD", "VND", "ZAR",
}
_CURRENCY_WORDS = {
    "inr": "INR",
    "rupee": "INR",
    "rupees": "INR",
    "rs": "INR",
    "usd": "USD",
    "us dollar": "USD",
    "us dollars": "USD",
    "eur": "EUR",
    "euro": "EUR",
    "euros": "EUR",
    "gbp": "GBP",
    "pound sterling": "GBP",
    "jpy": "JPY",
    "cny": "CNY",
}
_QUANTITY_ALIASES = {
    "unit": "units",
    "units": "units",
    "vehicle": "vehicles",
    "vehicles": "vehicles",
    "car": "cars",
    "cars": "cars",
    "share": "shares",
    "shares": "shares",
    "employee": "employees",
    "employees": "employees",
    "tonne": "tonnes",
    "tonnes": "tonnes",
    "metric ton": "metric tons",
    "metric tons": "metric tons",
    "liter": "liters",
    "liters": "liters",
    "litre": "liters",
    "litres": "liters",
    "package": "packages",
    "packages": "packages",
}
_MONTHS = {
    name.casefold(): index
    for index, name in enumerate(calendar.month_name)
    if name
}
_MONTHS.update(
    {
        name.casefold(): index
        for index, name in enumerate(calendar.month_abbr)
        if name
    }
)


def _clean(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _add_issue(
    issues: list[str],
    message: str,
) -> None:
    if message not in issues:
        issues.append(message)


def _parse_decimal_text(value: str | None) -> Decimal | None:
    if value is None:
        return None
    text = value.strip().replace(",", "").replace("%", "").replace("−", "-")
    if text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1]
    if not re.fullmatch(r"[-+]?\d+(?:\.\d+)?", text):
        return None
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def _numeric_values_in_text(text: str) -> set[Decimal]:
    values: set[Decimal] = set()
    for match in _NUMBER_PATTERN.finditer(text):
        value = _parse_decimal_text(match.group(0))
        if value is not None:
            values.add(value)
    return values


def _currency_in_evidence(evidence: str) -> tuple[str | None, str | None]:
    text = unicodedata.normalize("NFKC", evidence)
    found: set[str] = set()

    for code in _CURRENCY_CODES:
        if re.search(rf"(?<![A-Za-z]){code}(?![A-Za-z])", text):
            found.add(code)

    normalized = _clean(text)
    for alias, code in _CURRENCY_WORDS.items():
        if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", normalized):
            found.add(code)

    if "₹" in text:
        found.add("INR")
    if "€" in text:
        found.add("EUR")
    if "£" in text:
        found.add("GBP")
    for symbol, code in (
        ("US$", "USD"),
        ("US $", "USD"),
        ("C$", "CAD"),
        ("A$", "AUD"),
        ("NZ$", "NZD"),
        ("HK$", "HKD"),
        ("S$", "SGD"),
        ("R$", "BRL"),
    ):
        if symbol in text:
            found.add(code)
    dollar_text = text
    for symbol in ("US$", "US $", "C$", "A$", "NZ$", "HK$", "S$", "R$"):
        dollar_text = dollar_text.replace(symbol, " ")
    dollar_currencies = {"USD", "CAD", "AUD", "NZD", "HKD", "SGD", "BRL"}
    if "$" in dollar_text and not (dollar_currencies & found):
        return None, "The dollar symbol is ambiguous without an explicit currency code."
    if "¥" in text and not ({"JPY", "CNY"} & found):
        return None, "The yen/yuan symbol is ambiguous without an explicit currency code."
    if len(found) > 1:
        return None, "The evidence contains multiple currencies."
    return (next(iter(found)), None) if found else (None, None)


def _currency_field_code(value: str) -> tuple[str | None, str | None]:
    text = unicodedata.normalize("NFKC", value).strip()
    normalized = _clean(text)
    if normalized in _CURRENCY_WORDS:
        return _CURRENCY_WORDS[normalized], None
    if text.upper() in _CURRENCY_CODES:
        return text.upper(), None
    if text in {"₹", "€", "£"}:
        return {"₹": "INR", "€": "EUR", "£": "GBP"}[text], None
    symbol_codes = {
        "US$": "USD",
        "US $": "USD",
        "C$": "CAD",
        "A$": "AUD",
        "NZ$": "NZD",
        "HK$": "HKD",
        "S$": "SGD",
        "R$": "BRL",
    }
    if text in symbol_codes:
        return symbol_codes[text], None
    if text in {"$", "¥"}:
        return None, f"Currency symbol '{text}' is ambiguous."
    return None, f"Currency '{value}' is not a supported explicit currency code."


def _scale_in_text(text: str) -> tuple[Decimal, str | None, str | None]:
    normalized = _clean(text)
    matches: list[tuple[str, Decimal]] = []
    for name, factor, aliases in _SCALE_ALIASES:
        for alias in aliases:
            if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", normalized):
                matches.append((name, factor))
                break
    distinct = {factor for _, factor in matches}
    if len(distinct) > 1:
        return Decimal(1), None, "The unit contains conflicting scale words."
    if not matches:
        return Decimal(1), None, None
    return matches[0][1], matches[0][0], None


def _remove_scale_words(text: str) -> str:
    result = _clean(text)
    for _, _, aliases in _SCALE_ALIASES:
        for alias in aliases:
            result = re.sub(
                rf"(?<!\w){re.escape(alias)}(?!\w)",
                " ",
                result,
            )
    return " ".join(result.split())


def _remove_currency_words(text: str) -> str:
    result = _clean(text)
    for alias in sorted(_CURRENCY_WORDS, key=len, reverse=True):
        result = re.sub(rf"(?<!\w){re.escape(alias)}(?!\w)", " ", result)
    for code in _CURRENCY_CODES:
        result = re.sub(rf"(?<!\w){code.casefold()}(?!\w)", " ", result)
    return result.replace("₹", " ").replace("€", " ").replace("£", " ").replace("$", " ")


def _scale_is_evidenced(scale_name: str | None, evidence: str) -> bool:
    if scale_name is None:
        return True
    aliases = next(
        aliases for name, _, aliases in _SCALE_ALIASES if name == scale_name
    )
    normalized = _clean(evidence)
    return any(
        re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", normalized)
        for alias in aliases
    )


def _normalize_unit(
    observation: FinancialObservation,
    evidence_currency: str | None,
    currency_issue: str | None,
) -> tuple[Decimal | None, str | None, str, Decimal, list[str], str]:
    issues: list[str] = []
    evidence = observation.evidence
    raw_unit = observation.unit
    unit_text = _clean(raw_unit or "")
    evidence_text = _clean(evidence)
    scale_text = unit_text if unit_text else evidence_text
    factor, scale_name, scale_issue = _scale_in_text(scale_text)
    if scale_issue:
        _add_issue(issues, scale_issue)
        return None, None, "unknown", Decimal(1), issues, "unresolved"
    if scale_name and not _scale_is_evidenced(scale_name, evidence):
        _add_issue(issues, f"Scale '{scale_name}' is not present in the evidence.")
        return None, None, "unknown", Decimal(1), issues, "unresolved"

    if currency_issue:
        _add_issue(issues, currency_issue)
    if not raw_unit and not evidence.strip():
        _add_issue(issues, "No evidence is available to identify the unit.")
        return None, None, "unknown", Decimal(1), issues, "unresolved"

    unit_source = unit_text or evidence_text
    basis_point = bool(
        re.search(r"\b(?:basis points?|bps)\b", unit_source)
    )
    percentage_point = bool(
        re.search(r"\bpercentage points?\b", unit_source)
    )
    percentage = bool(
        "%" in unit_source
        or (
            re.search(r"\b(?:percent|percentage)\b", unit_source)
            and not percentage_point
        )
    )
    if basis_point:
        if not re.search(r"\b(?:basis points?|bps)\b", evidence_text):
            _add_issue(issues, "Basis-point unit is not present in the evidence.")
            return None, None, "percentage_point", Decimal(1), issues, "unresolved"
        if percentage_point or percentage:
            _add_issue(issues, "Percentage and basis-point units are mixed.")
            return None, None, "unknown", Decimal(1), issues, "unresolved"
        factor = Decimal("0.01")
        kind = "percentage_point"
        unit = "percentage_point"
    elif percentage_point:
        if not re.search(r"\bpercentage points?\b", evidence_text):
            _add_issue(issues, "Percentage-point unit is not present in the evidence.")
            return None, None, "percentage_point", Decimal(1), issues, "unresolved"
        if percentage:
            _add_issue(issues, "Percentage and percentage-point units are mixed.")
            return None, None, "unknown", Decimal(1), issues, "unresolved"
        kind = "percentage_point"
        unit = "percentage_point"
    elif percentage:
        if not ("%" in evidence_text or re.search(r"\b(?:percent|percentage)\b", evidence_text)):
            _add_issue(issues, "Percentage unit is not present in the evidence.")
            return None, None, "percentage", Decimal(1), issues, "unresolved"
        if factor != 1:
            _add_issue(issues, "A scaled percentage unit is ambiguous.")
            return None, None, "unknown", Decimal(1), issues, "unresolved"
        kind = "percentage"
        unit = "percent"
    else:
        has_per_share = bool(
            re.search(r"\bper\s+(?:equity\s+)?share\b", unit_source)
        )
        without_scale = _remove_scale_words(unit_source)
        without_currency = _remove_currency_words(without_scale)
        remainder = re.sub(r"\b(?:in|of|amount|value|per)\b", " ", without_currency)
        remainder = " ".join(re.sub(r"[^a-z0-9 ]", " ", remainder).split())

        if has_per_share:
            if not re.search(r"\bper\s+(?:equity\s+)?share\b", evidence_text):
                _add_issue(issues, "Per-share unit is not present in the evidence.")
                return None, None, "per_share", factor, issues, "unresolved"
            kind = "per_share"
            unit = "currency_per_share"
        elif not unit_text and (evidence_currency is not None or currency_issue):
            kind = "currency"
            unit = "currency_unit"
        elif not unit_text:
            known_quantity = next(
                (
                    canonical
                    for alias, canonical in _QUANTITY_ALIASES.items()
                    if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", evidence_text)
                ),
                None,
            )
            if known_quantity:
                kind = "shares" if known_quantity == "shares" else "quantity"
                unit = known_quantity
            else:
                _add_issue(issues, "The source unit is missing or unsupported.")
                return None, None, "unknown", factor, issues, "unresolved"
        elif remainder:
            canonical_unit = _QUANTITY_ALIASES.get(remainder, remainder)
            unit_aliases = [
                alias
                for alias, canonical in _QUANTITY_ALIASES.items()
                if canonical == canonical_unit
            ]
            unit_aliases.append(remainder)
            if not any(
                re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", evidence_text)
                for alias in unit_aliases
            ):
                _add_issue(
                    issues,
                    f"Unit '{raw_unit or remainder}' is not present in the evidence.",
                )
                return None, None, "quantity", factor, issues, "unresolved"
            kind = "shares" if canonical_unit == "shares" else "quantity"
            unit = canonical_unit
        elif evidence_currency is not None or (
            scale_name is not None and currency_issue is not None
        ):
            kind = "currency"
            unit = "currency_unit"
        else:
            _add_issue(issues, "The source unit is missing or unsupported.")
            return None, None, "unknown", factor, issues, "unresolved"

        if kind in {"currency", "per_share"} and evidence_currency is None:
            _add_issue(issues, "The monetary unit has no unambiguous currency in evidence.")
        if kind == "quantity" and factor != 1 and not remainder:
            _add_issue(issues, "Scaled quantity has no identifiable base unit.")

    if raw_unit is None:
        _add_issue(issues, "The original unit field was missing; unit was read from evidence.")
    if not observation.currency and evidence_currency:
        _add_issue(issues, "Currency was read from evidence; the original currency field was missing.")

    normalized_value = (
        observation.value * factor
        if isinstance(observation.value, Decimal) and observation.value.is_finite()
        else None
    )
    status = "warning" if issues else "valid"
    if (
        any("not present" in issue or "unsupported" in issue for issue in issues)
        or (kind in {"currency", "per_share"} and evidence_currency is None)
    ):
        status = "unresolved"
    if currency_issue:
        status = "unresolved"
    return normalized_value, unit, kind, factor, issues, status


def _date_matches(text: str) -> list[tuple[int, int, int]]:
    patterns = (
        r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b",
        r"\b(\d{1,2})\s+([A-Za-z]{3,9})\s+(\d{4})\b",
        r"\b([A-Za-z]{3,9})\s+(\d{1,2}),?\s+(\d{4})\b",
    )
    dates: list[tuple[int, int, int]] = []
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            groups = match.groups()
            try:
                if pattern == patterns[0]:
                    year, month, day = map(int, groups)
                elif pattern == patterns[1]:
                    day, month_name, year = groups
                    month = _MONTHS[month_name.casefold()]
                    day, year = int(day), int(year)
                else:
                    month_name, day, year = groups
                    month = _MONTHS[month_name.casefold()]
                    day, year = int(day), int(year)
                date(year, month, day)
            except (KeyError, ValueError):
                continue
            dates.append((year, month, day))
    return dates


def _normalize_period(value: str | None) -> NormalizedPeriod:
    if value is None or not value.strip():
        return NormalizedPeriod(
            original_text=value,
            period_type="unknown",
            status="unresolved",
            notes=("Reporting period is missing.",),
        )

    original = value.strip()
    text = _clean(original).replace("–", "-").replace("—", "-")
    cumulative = bool(re.search(r"\b(?:ytd|year to date|cumulative)\b", text))
    notes: list[str] = []

    range_dates = _date_matches(text)
    if len(range_dates) >= 2 and re.search(r"\b(?:to|through)\b|-", text):
        start = date(*range_dates[0])
        end = date(*range_dates[1])
        if start <= end:
            period_type = "date_range"
            if start.year == end.year and start.month == 1 and start.day == 1 and end.month == 12 and end.day == 31:
                period_type = "calendar_year"
            elif start.year == end.year and start.day == 1 and end.day == calendar.monthrange(end.year, end.month)[1] and start.month == end.month:
                period_type = "monthly"
            return NormalizedPeriod(
                original_text=original,
                period_type=period_type,
                basis="explicit",
                year=end.year,
                month=end.month if period_type == "monthly" else None,
                period_start=start,
                period_end=end,
                cumulative=cumulative,
                status="valid",
            )

    year_end = re.search(
        r"\b(?:year|period)\s+ended\s+(.+)$",
        text,
    )
    if year_end:
        dates = _date_matches(year_end.group(1))
        if dates:
            end = date(*dates[-1])
            return NormalizedPeriod(
                original_text=original,
                period_type="annual",
                basis="explicit",
                year=end.year,
                period_end=end,
                cumulative=False,
                status="warning",
                notes=("The period start date is not stated.",),
            )

    duration_end = re.search(
        r"\b(?:six months?|h[12]|nine months?|9m)\s+ended\s+(.+)$",
        text,
    )
    if duration_end:
        dates = _date_matches(duration_end.group(1))
        if dates:
            end = date(*dates[-1])
            duration_text = text[: duration_end.start()]
            is_nine_month = bool(
                re.search(r"\b(?:nine months?|9m)\b", duration_text)
            )
            period_type = "nine_month" if is_nine_month else "half_year"
            return NormalizedPeriod(
                original_text=original,
                period_type=period_type,
                basis="explicit",
                year=end.year,
                period_end=end,
                cumulative=is_nine_month,
                status="warning",
                notes=("The period start date is not stated.",),
            )

    quarter = re.search(r"\bq([1-4])\b", text)
    half = re.search(r"\bh([1-2])\b", text)
    nine_month = re.search(r"\b(?:9m|nine months?)\b", text)
    year_match = re.search(r"\b(?:fy|financial year)\s*['’]?(\d{4})\b", text)
    if year_match is None:
        year_match = re.search(r"\b(?:cy|calendar year)\s*['’]?(\d{4})\b", text)
    if year_match is None and (quarter or half or nine_month):
        year_match = re.search(r"\b(20\d{2})\b", text)
    basis = None
    year = int(year_match.group(1)) if year_match else None
    if re.search(r"\b(?:fy|financial year)\b", text):
        basis = "fiscal"
    elif re.search(r"\b(?:cy|calendar year)\b", text):
        basis = "calendar"
    elif year is not None:
        basis = "unknown"

    if quarter and year is not None:
        q = int(quarter.group(1))
        if re.search(r"\b(?:9m|nine months?)\b", text):
            return NormalizedPeriod(
                original_text=original,
                period_type="nine_month",
                basis=basis,
                year=year,
                cumulative=True,
                status="warning" if basis != "calendar" else "valid",
                notes=(
                    ("Fiscal period boundaries are unknown without the company's fiscal calendar.",)
                    if basis == "fiscal"
                    else ()
                ),
            )
        start = end = None
        if basis == "calendar":
            start_month = (q - 1) * 3 + 1
            end_month = start_month + 2
            start = date(year, start_month, 1)
            end = date(year, end_month, calendar.monthrange(year, end_month)[1])
        if basis == "fiscal":
            notes.append("Fiscal quarter dates require the company's fiscal calendar.")
        return NormalizedPeriod(
            original_text=original,
            period_type="quarterly",
            basis=basis,
            year=year,
            quarter=q,
            period_start=start,
            period_end=end,
            cumulative=cumulative,
            status="warning" if basis == "fiscal" else "valid",
            notes=tuple(notes),
        )

    if half and year is not None:
        if basis == "fiscal":
            notes.append("Fiscal half-year dates require the company's fiscal calendar.")
        return NormalizedPeriod(
            original_text=original,
            period_type="half_year",
            basis=basis,
            year=year,
            half=int(half.group(1)),
            cumulative=cumulative,
            status="warning" if basis == "fiscal" else "valid",
            notes=tuple(notes),
        )

    if nine_month and year is not None:
        if basis == "fiscal":
            notes.append("Fiscal period boundaries require the company's fiscal calendar.")
        return NormalizedPeriod(
            original_text=original,
            period_type="nine_month",
            basis=basis,
            year=year,
            cumulative=True,
            status="warning" if basis == "fiscal" else "valid",
            notes=tuple(notes),
        )

    month_year = re.search(
        r"\b([a-z]{3,9})\s+(\d{4})\b",
        text,
    )
    if month_year and month_year.group(1) in _MONTHS:
        month = _MONTHS[month_year.group(1)]
        year = int(month_year.group(2))
        return NormalizedPeriod(
            original_text=original,
            period_type="monthly",
            basis="calendar",
            year=year,
            month=month,
            period_start=date(year, month, 1),
            period_end=date(year, month, calendar.monthrange(year, month)[1]),
            cumulative=cumulative,
            status="valid",
        )

    fy_range = re.search(r"\bfy\s*(20\d{2})\s*[-/]\s*(\d{2,4})\b", text)
    if fy_range:
        start_year = int(fy_range.group(1))
        end_text = fy_range.group(2)
        end_year = (
            int(end_text)
            if len(end_text) == 4
            else (start_year // 100) * 100 + int(end_text)
        )
        if end_year < start_year:
            end_year += 100
        return NormalizedPeriod(
            original_text=original,
            period_type="annual",
            basis="fiscal",
            year=end_year,
            cumulative=False,
            status="warning",
            notes=("Fiscal-year dates are not stated.",),
        )

    fiscal_year = re.search(r"\b(?:fy|financial year)\s*['’]?(20\d{2})\b", text)
    if fiscal_year:
        year = int(fiscal_year.group(1))
        return NormalizedPeriod(
            original_text=original,
            period_type="annual",
            basis="fiscal",
            year=year,
            cumulative=False,
            status="warning",
            notes=("Fiscal-year dates are unknown; no April–March assumption was made.",),
        )

    calendar_year = re.search(r"\b(?:cy|calendar year)\s*['’]?(20\d{2})\b", text)
    if calendar_year:
        year = int(calendar_year.group(1))
        return NormalizedPeriod(
            original_text=original,
            period_type="calendar_year",
            basis="calendar",
            year=year,
            period_start=date(year, 1, 1),
            period_end=date(year, 12, 31),
            cumulative=False,
            status="valid",
        )

    year_only = re.fullmatch(r"(20\d{2})", text)
    if year_only:
        year = int(year_only.group(1))
        return NormalizedPeriod(
            original_text=original,
            period_type="unknown",
            basis="unknown",
            year=year,
            status="unresolved",
            notes=("A bare year does not identify a calendar or fiscal period.",),
        )

    return NormalizedPeriod(
        original_text=original,
        period_type="unknown",
        status="unresolved",
        notes=("Reporting period could not be normalized confidently.",),
    )


def _normalize_scope(
    observation: FinancialObservation,
) -> tuple[str, str | None, str | None]:
    pieces = [
        value.strip()
        for value in (observation.statement_type, observation.context)
        if value and value.strip()
    ]
    original_scope = " | ".join(pieces) or None
    text = _clean(" ".join(pieces))
    segment = observation.segment.strip() if observation.segment else None
    has_consolidated = "consolidated" in text
    has_standalone = "standalone" in text or "stand-alone" in text
    if has_consolidated and has_standalone:
        return "unknown", original_scope, original_scope

    if segment:
        if has_consolidated:
            return "segment", f"consolidated: {segment}", original_scope
        if has_standalone:
            return "segment", f"standalone: {segment}", original_scope
        return "segment", segment, original_scope
    if has_consolidated:
        return "consolidated", "consolidated", original_scope
    if has_standalone:
        return "standalone", "standalone", original_scope
    if re.search(r"\b(?:geographic|geographical|region|regional|country)\b", text):
        return "geographic", text, original_scope
    if re.search(r"\bsubsidiar(?:y|ies)\b", text):
        return "subsidiary", text, original_scope
    if re.search(r"\b(?:company-wide|company wide|total company|overall company)\b", text):
        return "company_wide", text, original_scope
    return "unknown", original_scope, original_scope


def _period_key(period: NormalizedPeriod) -> tuple[object, ...] | None:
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


def _severity(status: str) -> int:
    return {"valid": 0, "warning": 1, "unresolved": 2, "invalid": 3}.get(status, 2)


def _normalize_one(
    index: int,
    observation: FinancialObservation,
) -> tuple[NormalizedObservation, list[NormalizationIssue]]:
    source_document_id = observation.source_document_id or ""
    reference_id = f"obs:{index:05d}:{source_document_id[:12]}"
    issues: list[str] = []
    statuses: list[str] = []

    value = observation.value
    if value is None:
        _add_issue(issues, "Reported numeric value is missing.")
        statuses.append("unresolved")
    elif not isinstance(value, Decimal) or not value.is_finite():
        _add_issue(issues, "Reported numeric value is not a Decimal.")
        statuses.append("invalid")

    reported_value = _parse_decimal_text(observation.original_value)
    if value is not None and reported_value is None:
        _add_issue(issues, "Original numeric text is missing or malformed.")
        statuses.append("invalid")
    elif value is not None and reported_value != value:
        _add_issue(issues, "Original numeric text does not match the extracted Decimal.")
        statuses.append("invalid")

    evidence = observation.evidence or ""
    if not evidence.strip() or _clean(observation.original_label) not in _clean(evidence):
        _add_issue(issues, "Source evidence does not contain the original metric label.")
        statuses.append("unresolved")
    if (
        isinstance(value, Decimal)
        and value.is_finite()
        and value not in _numeric_values_in_text(evidence)
    ):
        _add_issue(issues, "Source evidence does not contain the reported numeric value.")
        statuses.append("invalid")
    if not observation.source_document_id or not observation.source_document_name:
        _add_issue(issues, "Source document identity is incomplete.")
        statuses.append("unresolved")
    if observation.source_location is None:
        _add_issue(issues, "Source location is missing.")
        statuses.append("unresolved")

    if observation.validation_status == "verified":
        pass
    elif observation.validation_status == "conflict":
        _add_issue(issues, "The extraction layer marked this observation as conflicting.")
        statuses.append("warning")
    elif observation.validation_status == "ambiguous":
        _add_issue(issues, "The extraction layer marked this observation as ambiguous.")
        statuses.append("unresolved")
    else:
        _add_issue(
            issues,
            f"Extraction status '{observation.validation_status}' is not calculation-ready.",
        )
        statuses.append("unresolved")

    evidence_currency, evidence_currency_issue = _currency_in_evidence(evidence)
    currency = evidence_currency
    if observation.currency:
        declared_currency, declared_issue = _currency_field_code(observation.currency)
        if declared_issue:
            symbol_is_disambiguated = (
                observation.currency.strip() == "$" and evidence_currency == "USD"
            ) or (
                observation.currency.strip() == "¥"
                and evidence_currency in {"JPY", "CNY"}
            )
            if not symbol_is_disambiguated:
                _add_issue(issues, declared_issue)
                statuses.append("unresolved")
        elif evidence_currency is None:
            if observation.currency.strip() == "$":
                _add_issue(issues, "The currency field uses an ambiguous dollar symbol.")
            else:
                _add_issue(issues, "Currency is not explicitly present in source evidence.")
            statuses.append("unresolved")
        elif declared_currency != evidence_currency:
            _add_issue(issues, "Currency field conflicts with the source evidence.")
            statuses.append("invalid")
    if evidence_currency_issue:
        _add_issue(issues, evidence_currency_issue)
        statuses.append("unresolved")

    (
        normalized_value,
        normalized_unit,
        unit_kind,
        conversion_factor,
        unit_issues,
        unit_status,
    ) = _normalize_unit(observation, currency, evidence_currency_issue)
    for issue in unit_issues:
        _add_issue(issues, issue)
    if unit_status != "valid":
        statuses.append(unit_status)

    period = _normalize_period(observation.reporting_period)
    if period.status != "valid":
        statuses.append(period.status)
        for note in period.notes:
            _add_issue(issues, note)

    scope_type, scope_label, original_scope = _normalize_scope(observation)
    if scope_type == "unknown":
        _add_issue(issues, "Reporting scope is unknown; no scope was inferred.")
        statuses.append("unresolved")

    status = max(statuses, key=_severity) if statuses else "valid"
    normalized = NormalizedObservation(
        reference_id=reference_id,
        original=observation,
        normalized_value=normalized_value,
        normalized_unit=normalized_unit,
        unit_kind=unit_kind,
        conversion_factor=conversion_factor,
        currency=currency,
        period=period,
        scope_type=scope_type,
        scope_label=scope_label,
        original_scope=original_scope,
        validation_status=status,
        issues=tuple(issues),
    )
    normalization_issues = [
        NormalizationIssue(reference_id, status, message)
        for message in issues
    ]
    return normalized, normalization_issues


def _duplicate_identity(
    observation: NormalizedObservation,
) -> tuple[object, ...]:
    return (
        _clean(observation.original.metric_name or observation.original.original_label),
        _period_key(observation.period) or _clean(observation.original.reporting_period or ""),
        observation.scope_type,
        _clean(observation.scope_label or ""),
        observation.normalized_unit,
        observation.currency,
    )


def _source_identity(observation: NormalizedObservation) -> tuple[object, ...]:
    source = observation.original
    location = source.source_location
    return (
        source.source_document_id,
        source.source_document_name,
        location,
        source.evidence,
    )


def _mark_duplicates(
    observations: tuple[NormalizedObservation, ...],
) -> tuple[tuple[NormalizedObservation, ...], tuple[NormalizationIssue, ...]]:
    groups: dict[tuple[object, ...], list[int]] = defaultdict(list)
    broad_groups: dict[tuple[object, ...], list[int]] = defaultdict(list)
    for index, observation in enumerate(observations):
        key = _duplicate_identity(observation)
        groups[key].append(index)
        broad_groups[key[:4]].append(index)

    statuses: dict[int, str] = {}
    issues: list[NormalizationIssue] = []
    for key, indexes in groups.items():
        if len(indexes) < 2:
            continue
        values = {observations[index].normalized_value for index in indexes}
        if len(values) > 1:
            duplicate_status = "conflict"
            message = "Conflicting values share metric, period, scope, unit, and currency."
        else:
            sources = {_source_identity(observations[index]) for index in indexes}
            duplicate_status = (
                "exact_duplicate" if len(sources) == 1 else "potential_duplicate"
            )
            message = (
                "Exact duplicate observation was retained."
                if duplicate_status == "exact_duplicate"
                else "Potential duplicate observation was retained; sources differ."
            )
        for index in indexes:
            statuses[index] = duplicate_status
            issues.append(
                NormalizationIssue(
                    observations[index].reference_id,
                    "warning",
                    message,
                )
            )

    for indexes in broad_groups.values():
        unit_currency_keys = {
            (observations[index].normalized_unit, observations[index].currency)
            for index in indexes
        }
        if len(unit_currency_keys) > 1:
            for index in indexes:
                if statuses.get(index) == "unique":
                    statuses[index] = "potential_duplicate"
                    issues.append(
                        NormalizationIssue(
                            observations[index].reference_id,
                            "warning",
                            "Same metric, period, and scope occur with differing units or currencies.",
                        )
                    )

    updated = tuple(
        replace(
            observation,
            duplicate_status=statuses.get(index, "unique"),
            validation_status=(
                "warning"
                if statuses.get(index) == "conflict"
                and observation.validation_status == "valid"
                else observation.validation_status
            ),
        )
        for index, observation in enumerate(observations)
    )
    return updated, tuple(issues)


def normalize_financial_observations(
    source: FinancialExtractionResult | list[FinancialObservation] | tuple[FinancialObservation, ...],
) -> FinancialNormalizationResult:
    """Create validated normalized views without modifying any reported observation."""
    source_observations = (
        source.observations
        if isinstance(source, FinancialExtractionResult)
        else source
    )
    normalized: list[NormalizedObservation] = []
    issues: list[NormalizationIssue] = []
    for index, observation in enumerate(source_observations, start=1):
        item, item_issues = _normalize_one(index, observation)
        normalized.append(item)
        issues.extend(item_issues)
    normalized_tuple, duplicate_issues = _mark_duplicates(tuple(normalized))
    issues.extend(duplicate_issues)
    if isinstance(source, FinancialExtractionResult):
        for message in source.errors:
            issues.append(
                NormalizationIssue(
                    "document",
                    "warning",
                    f"Ingestion error retained: {message}",
                )
            )
        for message in source.warnings:
            issues.append(
                NormalizationIssue(
                    "document",
                    "warning",
                    f"Ingestion or extraction warning retained: {message}",
                )
            )
    return FinancialNormalizationResult(
        observations=normalized_tuple,
        issues=tuple(issues),
    )
