"""Daily historical-data adapter for Yahoo Finance through yfinance."""
from __future__ import annotations

import math
import re
import warnings
from dataclasses import replace
from datetime import date, datetime, timezone
from typing import Any, Callable

from models.market import (
    HistoricalMarketData,
    MarketBar,
    MarketDataError,
    MarketDataProvenance,
    MarketDataWarning,
    MarketInstrument,
    PriceBasis,
    build_indian_instrument,
)


_REQUIRED_FIELDS = ("open", "high", "low", "close", "volume")
_PROVIDER_FIELDS = (
    "open",
    "high",
    "low",
    "close",
    "adj close",
    "volume",
    "dividends",
    "stock splits",
)


class YFinanceProvider:
    """Fetch and normalize daily Yahoo Finance history.

    The provider imports yfinance only when first used. Requested end dates
    are exclusive, matching ``Ticker.history`` and the public provider contract.
    """

    provider_name = "yfinance"

    def __init__(
        self,
        client_factory: Callable[[str], Any] | None = None,
        clock: Callable[[], datetime] | None = None,
        *,
        timeout_seconds: float = 10.0,
    ) -> None:
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive.")
        self._client_factory = client_factory
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._timeout_seconds = timeout_seconds

    def fetch_daily_history(
        self,
        instrument: MarketInstrument,
        start_date: date,
        end_date: date,
        *,
        price_basis: PriceBasis = "adjusted",
        interval: str = "1d",
    ) -> HistoricalMarketData:
        """Fetch, sort, validate, and normalize one instrument's daily bars."""
        self._validate_request(
            instrument,
            start_date,
            end_date,
            interval,
            price_basis,
        )
        if not instrument.currency:
            instrument = replace(
                instrument,
                currency="INR",
                currency_source="exchange",
            )
        client_factory = self._client_factory or self._load_client_factory()

        provider_warnings: list[str] = []
        try:
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                frame = client_factory(instrument.ticker).history(
                    start=start_date.isoformat(),
                    end=end_date.isoformat(),
                    interval=interval,
                    auto_adjust=False,
                    actions=True,
                    timeout=self._timeout_seconds,
                )
            provider_warnings.extend(str(item.message) for item in captured)
        except Exception as exc:
            raise MarketDataError(
                "provider_failure",
                f"Yahoo Finance history request failed: {type(exc).__name__}: {exc}",
            ) from exc

        if frame is None:
            raise MarketDataError(
                "invalid_data",
                "Yahoo Finance returned no tabular response.",
            )
        try:
            if frame.empty:
                raise MarketDataError(
                    "no_data",
                    f"No daily history returned for {instrument.ticker}.",
                )
            columns = tuple(frame.columns)
            rows = frame.iterrows()
        except MarketDataError:
            raise
        except Exception as exc:
            raise MarketDataError(
                "invalid_data",
                f"Yahoo Finance returned an invalid history response: {exc}",
            ) from exc

        column_map = {
            field_name: self._find_column(columns, field_name)
            for field_name in _PROVIDER_FIELDS
        }
        missing_columns = [
            field_name
            for field_name in _REQUIRED_FIELDS
            if column_map[field_name] is None
        ]
        if (
            column_map["close"] is None
            and column_map["adj close"] is None
        ):
            raise MarketDataError(
                "incomplete_ohlcv",
                "Yahoo Finance response did not contain Close or Adj Close prices.",
            )

        normalized_bars: list[MarketBar] = []
        warnings_found: list[MarketDataWarning] = []
        if missing_columns:
            warnings_found.append(
                MarketDataWarning(
                    "incomplete_ohlcv",
                    "Provider response omitted OHLCV columns: "
                    + ", ".join(missing_columns)
                    + ".",
                )
            )
        if column_map["adj close"] is None:
            warnings_found.append(
                MarketDataWarning(
                    "adjusted_close_unavailable",
                    "Provider response did not include adjusted close values.",
                )
            )
        if (
            column_map["dividends"] is None
            and column_map["stock splits"] is None
        ):
            warnings_found.append(
                MarketDataWarning(
                    "corporate_actions_unavailable",
                    "Provider response did not include dividend or split columns.",
                )
            )

        try:
            for index_value, row in rows:
                observation_date = self._normalize_date(index_value)
                normalized_bars.append(
                    MarketBar(
                        date=observation_date,
                        open=self._number(row, column_map["open"]),
                        high=self._number(row, column_map["high"]),
                        low=self._number(row, column_map["low"]),
                        close=self._number(row, column_map["close"]),
                        adjusted_close=self._number(row, column_map["adj close"]),
                        volume=self._volume(row, column_map["volume"]),
                        dividends=self._number(row, column_map["dividends"]),
                        stock_splits=self._number(row, column_map["stock splits"]),
                    )
                )
        except MarketDataError:
            raise
        except Exception as exc:
            raise MarketDataError(
                "invalid_data",
                f"Yahoo Finance response could not be normalized: {exc}",
            ) from exc

        if not normalized_bars:
            raise MarketDataError(
                "no_data",
                f"No daily history returned for {instrument.ticker}.",
            )
        outside_range = [
            bar
            for bar in normalized_bars
            if not start_date <= bar.date < end_date
        ]
        if outside_range:
            warnings_found.append(
                MarketDataWarning(
                    "provider_date_range_mismatch",
                    f"{len(outside_range)} provider observation(s) fell outside "
                    "the requested date range and were excluded.",
                )
            )
            normalized_bars = [
                bar for bar in normalized_bars if start_date <= bar.date < end_date
            ]
        if not normalized_bars:
            raise MarketDataError(
                "no_data",
                f"No daily history within the requested range for {instrument.ticker}.",
            )
        if not any(
            bar.close is not None or bar.adjusted_close is not None
            for bar in normalized_bars
        ):
            raise MarketDataError(
                "incomplete_ohlcv",
                "Yahoo Finance response contained no usable close or adjusted close prices.",
            )

        original_dates = [bar.date for bar in normalized_bars]
        if original_dates != sorted(original_dates):
            warnings_found.append(
                MarketDataWarning(
                    "observations_sorted",
                    "Provider observations were not date-ordered and were sorted.",
                )
            )
        normalized_bars.sort(key=lambda bar: bar.date)

        unique_bars: list[MarketBar] = []
        for bar in normalized_bars:
            if unique_bars and unique_bars[-1].date == bar.date:
                if unique_bars[-1] != bar:
                    raise MarketDataError(
                        "invalid_data",
                        f"Conflicting duplicate observations for {bar.date}.",
                    )
                warnings_found.append(
                    MarketDataWarning(
                        "duplicate_observation_removed",
                        f"An identical duplicate observation for {bar.date} was removed.",
                    )
                )
                continue
            unique_bars.append(bar)

        incomplete_rows = sum(
            1
            for bar in unique_bars
            if any(
                value is None
                for value in (bar.open, bar.high, bar.low, bar.close, bar.volume)
            )
        )
        if incomplete_rows and not missing_columns:
            warnings_found.append(
                MarketDataWarning(
                    "incomplete_ohlcv",
                    f"{incomplete_rows} daily observation(s) have missing OHLCV values; "
                    "those values were not filled.",
                )
            )
        for provider_warning in provider_warnings:
            warnings_found.append(
                MarketDataWarning("provider_warning", provider_warning)
            )

        retrieved_at = self._clock()
        if retrieved_at.tzinfo is None:
            raise MarketDataError(
                "invalid_data",
                "The provider clock must return a timezone-aware timestamp.",
            )
        provenance = MarketDataProvenance(
            provider=self.provider_name,
            ticker=instrument.ticker,
            exchange=instrument.exchange,
            interval="1d",
            currency=instrument.currency,
            requested_start_date=start_date,
            requested_end_date=end_date,
            actual_start_date=unique_bars[0].date,
            actual_end_date=unique_bars[-1].date,
            retrieved_at=retrieved_at,
            price_basis=price_basis,
            provider_warnings=tuple(provider_warnings),
        )
        return HistoricalMarketData(
            instrument=instrument,
            bars=tuple(unique_bars),
            provenance=provenance,
            warnings=tuple(warnings_found),
        )

    @staticmethod
    def _validate_request(
        instrument: MarketInstrument,
        start_date: date,
        end_date: date,
        interval: str,
        price_basis: PriceBasis,
    ) -> None:
        if interval != "1d":
            raise MarketDataError(
                "unsupported_interval",
                "Only daily (1d) market data is supported.",
            )
        if start_date >= end_date:
            raise MarketDataError(
                "invalid_date_range",
                "Start date must be earlier than the exclusive end date.",
            )
        if price_basis not in {"adjusted", "unadjusted"}:
            raise MarketDataError(
                "invalid_data",
                f"Unsupported price basis: {price_basis!r}.",
            )
        if (
            not instrument.ticker
            or not instrument.symbol
            or instrument.exchange not in {"NSE", "BSE"}
        ):
            raise MarketDataError(
                "invalid_instrument",
                "Instrument ticker, symbol, or exchange is invalid.",
            )
        if instrument.instrument_type == "equity":
            normalized = build_indian_instrument(
                ticker=instrument.ticker,
                exchange=instrument.exchange,
            )
            if (
                normalized.ticker != instrument.ticker
                or normalized.symbol != instrument.symbol
            ):
                raise MarketDataError(
                    "invalid_instrument",
                    "Equity ticker is not normalized for the selected exchange.",
                )
        elif (
            instrument.instrument_type != "index"
            or not re.fullmatch(r"\^[A-Z0-9]+$", instrument.ticker)
        ):
            raise MarketDataError(
                "invalid_instrument",
                "Index ticker must use a supported Yahoo Finance index identifier.",
            )

    @staticmethod
    def _load_client_factory() -> Callable[[str], Any]:
        try:
            import yfinance
        except ImportError as exc:
            raise MarketDataError(
                "provider_unavailable",
                "Install the declared yfinance dependency to retrieve live market data.",
            ) from exc
        return yfinance.Ticker

    @staticmethod
    def _find_column(columns: tuple[Any, ...], field_name: str) -> Any | None:
        normalized_field = " ".join(field_name.casefold().split())
        for column in columns:
            parts = column if isinstance(column, tuple) else (column,)
            if any(
                " ".join(str(part).casefold().split()) == normalized_field
                for part in parts
            ):
                return column
        return None

    @staticmethod
    def _normalize_date(value: Any) -> date:
        if isinstance(value, datetime):
            return value.date()
        if isinstance(value, date):
            return value
        if hasattr(value, "to_pydatetime"):
            converted = value.to_pydatetime()
            if isinstance(converted, datetime):
                return converted.date()
        text = str(value).strip()
        try:
            return date.fromisoformat(text[:10])
        except ValueError as exc:
            raise MarketDataError(
                "invalid_data",
                f"Provider returned an unrecognized daily date: {text!r}.",
            ) from exc

    @classmethod
    def _number(cls, row: Any, column: Any | None) -> float | None:
        if column is None:
            return None
        value = row[column]
        if value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return number if math.isfinite(number) else None

    @classmethod
    def _volume(cls, row: Any, column: Any | None) -> int | None:
        number = cls._number(row, column)
        if number is None or number < 0 or not number.is_integer():
            return None
        return int(number)


__all__ = ["YFinanceProvider"]
