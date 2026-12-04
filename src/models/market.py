"""Typed, provenance-preserving models for historical market analysis."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal


MarketExchange = Literal["NSE", "BSE"]
PriceBasis = Literal["adjusted", "unadjusted"]
MarketInterval = Literal["1d"]
EventTiming = Literal[
    "before_market",
    "during_market",
    "after_market",
    "unknown",
]
EventAlignment = Literal[
    "full_reaction_session",
    "partial_session",
    "uncertain",
]
MarketErrorCode = Literal[
    "invalid_instrument",
    "no_data",
    "provider_unavailable",
    "provider_failure",
    "invalid_date_range",
    "unsupported_interval",
    "incomplete_ohlcv",
    "invalid_data",
    "insufficient_observations",
    "benchmark_unavailable",
    "event_alignment_uncertain",
]


class MarketDataError(Exception):
    """A structured failure raised by market data providers or validation."""

    def __init__(self, code: MarketErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class MarketDataWarning:
    """A non-fatal provider or analysis limitation."""

    code: str
    message: str


@dataclass(frozen=True)
class MarketInstrument:
    """A company or index identifier kept separate from market observations."""

    ticker: str
    symbol: str
    exchange: MarketExchange
    company_identifier: str | None = None
    company_name: str | None = None
    currency: str | None = None
    currency_source: Literal["caller", "exchange", "provider"] | None = None
    instrument_type: Literal["equity", "index"] = "equity"


@dataclass(frozen=True)
class MarketBar:
    """One daily provider observation; unavailable values remain ``None``."""

    date: date
    open: float | None
    high: float | None
    low: float | None
    close: float | None
    adjusted_close: float | None
    volume: int | None
    dividends: float | None = None
    stock_splits: float | None = None


@dataclass(frozen=True)
class MarketDataProvenance:
    """Retrieval details needed to reproduce and qualify a data result."""

    provider: str
    ticker: str
    exchange: MarketExchange
    interval: MarketInterval
    currency: str | None
    requested_start_date: date
    requested_end_date: date
    actual_start_date: date
    actual_end_date: date
    retrieved_at: datetime
    price_basis: PriceBasis
    provider_warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class HistoricalMarketData:
    """Normalized observations from one instrument and retrieval request."""

    instrument: MarketInstrument
    bars: tuple[MarketBar, ...]
    provenance: MarketDataProvenance
    warnings: tuple[MarketDataWarning, ...] = ()


@dataclass(frozen=True)
class DailyReturn:
    """A daily close-to-close return; unresolved pairs have no numeric value."""

    observation_date: date
    previous_date: date
    value_percent: float | None
    price_basis: PriceBasis
    observations: int
    missing_observations: int
    sufficient: bool
    reason: str | None = None


@dataclass(frozen=True)
class MarketMetricResult:
    """A derived metric with its window and data-sufficiency evidence."""

    metric_name: str
    value: float | None
    unit: str
    start_date: date | None
    end_date: date | None
    observations: int
    missing_observations: int
    sufficient: bool
    price_basis: PriceBasis | None = None
    reason: str | None = None


@dataclass(frozen=True)
class EarningsEvent:
    """Caller-supplied announcement identity; reporting period is not event date."""

    company_identifier: str | None
    ticker: str
    event_date: date
    event_type: str
    source: str
    source_reference: str | None = None
    event_timestamp: datetime | None = None
    timezone: str | None = None
    reporting_period: str | None = None
    timing: EventTiming = "unknown"
    financial_observation_ids: tuple[str, ...] = ()
    qualitative_observation_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class EventWindowPerformance:
    """Stock and optional benchmark returns over the same close-date window."""

    sessions: int
    stock_return: MarketMetricResult
    benchmark_return: MarketMetricResult | None
    excess_return: MarketMetricResult | None


@dataclass(frozen=True)
class EventVolumeResult:
    """Reaction-session volume compared with a strictly pre-session baseline."""

    session_date: date | None
    session_volume: int | None
    baseline_average: float | None
    multiple: float | None
    baseline_start_date: date | None
    baseline_end_date: date | None
    baseline_lookback_sessions: int
    baseline_observations: int
    missing_observations: int
    sufficient: bool
    reason: str | None = None


@dataclass(frozen=True)
class VolatilityChangeResult:
    """Annualized sample volatility before and after the reaction session."""

    pre_event: MarketMetricResult
    post_event: MarketMetricResult
    change_percentage_points: float | None
    sufficient: bool
    reason: str | None = None


@dataclass(frozen=True)
class EarningsEventAnalysis:
    """Conservative event analysis with alignment and source provenance."""

    event: EarningsEvent
    alignment: EventAlignment
    reaction_session_date: date | None
    adjustment_note: str | None
    previous_session_return: MarketMetricResult
    pre_event_windows: tuple[EventWindowPerformance, ...]
    event_windows: tuple[EventWindowPerformance, ...]
    reaction_session_volume: EventVolumeResult
    volatility_change: VolatilityChangeResult
    post_event_max_drawdown: MarketMetricResult
    price_basis: PriceBasis
    stock_provenance: MarketDataProvenance
    benchmark_provenance: MarketDataProvenance | None
    warnings: tuple[MarketDataWarning, ...] = ()


def build_indian_instrument(
    ticker: str | None = None,
    *,
    symbol: str | None = None,
    exchange: MarketExchange | None = None,
    company_identifier: str | None = None,
    company_name: str | None = None,
    currency: str | None = None,
) -> MarketInstrument:
    """Build an NSE/BSE instrument without altering an existing suffix."""
    if (ticker is None) == (symbol is None):
        raise MarketDataError(
            "invalid_instrument",
            "Provide exactly one of ticker or symbol.",
        )

    value = (ticker if ticker is not None else symbol or "").strip().upper()
    if not value:
        raise MarketDataError("invalid_instrument", "Ticker or symbol is empty.")

    suffix_exchange: MarketExchange | None = None
    base_symbol = value
    if value.endswith(".NS"):
        suffix_exchange, base_symbol = "NSE", value[:-3]
    elif value.endswith(".BO"):
        suffix_exchange, base_symbol = "BSE", value[:-3]

    if suffix_exchange is not None and exchange is not None:
        if suffix_exchange != exchange:
            raise MarketDataError(
                "invalid_instrument",
                f"Ticker suffix selects {suffix_exchange}, not {exchange}.",
            )
    resolved_exchange = suffix_exchange or exchange
    if resolved_exchange not in {"NSE", "BSE"}:
        raise MarketDataError(
            "invalid_instrument",
            "An NSE/BSE exchange is required for an unsuffixed symbol.",
        )
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9&_-]{0,31}", base_symbol):
        raise MarketDataError(
            "invalid_instrument",
            f"Ticker symbol {value!r} contains unsupported characters.",
        )

    normalized_ticker = (
        value if suffix_exchange is not None
        else f"{base_symbol}.{'NS' if resolved_exchange == 'NSE' else 'BO'}"
    )
    selected_currency = currency.strip().upper() if currency else "INR"
    return MarketInstrument(
        ticker=normalized_ticker,
        symbol=base_symbol,
        exchange=resolved_exchange,
        company_identifier=company_identifier,
        company_name=company_name,
        currency=selected_currency,
        currency_source="caller" if currency else "exchange",
    )


NIFTY_50 = MarketInstrument(
    ticker="^NSEI",
    symbol="NIFTY 50",
    exchange="NSE",
    currency="INR",
    currency_source="provider",
    instrument_type="index",
)

NIFTY_BANK = MarketInstrument(
    ticker="^NSEBANK",
    symbol="NIFTY BANK",
    exchange="NSE",
    currency="INR",
    currency_source="provider",
    instrument_type="index",
)


def get_indian_benchmark(name: str) -> MarketInstrument:
    """Return one of the verified Yahoo Finance Indian benchmark instruments."""
    normalized = " ".join(name.casefold().replace("_", " ").split())
    if normalized in {"nifty 50", "nifty50"}:
        return NIFTY_50
    if normalized in {"nifty bank", "niftybank", "bank nifty"}:
        return NIFTY_BANK
    raise MarketDataError(
        "invalid_instrument",
        f"Unsupported Indian benchmark name: {name!r}.",
    )
