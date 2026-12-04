from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from dataclasses import replace
from typing import Any

import pandas as pd
import pytest

from agents.market_analysis import (
    analyze_earnings_event,
    analyze_earnings_event_with_provider,
    calculate_cumulative_return,
    calculate_daily_returns,
    calculate_max_drawdown,
    calculate_volatility,
)
from agents.yfinance_provider import YFinanceProvider
from models.market import (
    EarningsEvent,
    HistoricalMarketData,
    MarketBar,
    MarketDataError,
    MarketDataProvenance,
    MarketDataWarning,
    MarketInstrument,
    build_indian_instrument,
    get_indian_benchmark,
)


_RETRIEVED = datetime(2024, 2, 1, tzinfo=timezone.utc)


def _data(
    prices: list[float | None],
    *,
    dates: list[date] | None = None,
    adjusted: list[float | None] | None = None,
    volumes: list[int | None] | None = None,
    instrument: MarketInstrument | None = None,
) -> HistoricalMarketData:
    instrument = instrument or build_indian_instrument(symbol="TEST", exchange="NSE")
    dates = dates or [date(2024, 1, 1) + timedelta(days=index) for index in range(len(prices))]
    adjusted = adjusted if adjusted is not None else prices
    volumes = volumes if volumes is not None else [100] * len(prices)
    bars = tuple(
        MarketBar(
            date=day,
            open=value,
            high=value,
            low=value,
            close=value,
            adjusted_close=adjusted[index],
            volume=volumes[index],
        )
        for index, (day, value) in enumerate(zip(dates, prices))
    )
    return HistoricalMarketData(
        instrument=instrument,
        bars=bars,
        provenance=MarketDataProvenance(
            provider="fixture",
            ticker=instrument.ticker,
            exchange=instrument.exchange,
            interval="1d",
            currency=instrument.currency,
            requested_start_date=dates[0],
            requested_end_date=dates[-1] + timedelta(days=1),
            actual_start_date=dates[0],
            actual_end_date=dates[-1],
            retrieved_at=_RETRIEVED,
            price_basis="adjusted",
        ),
    )


def _event(
    day: date,
    *,
    ticker: str = "TEST.NS",
    timing: str = "unknown",
    timestamp: datetime | None = None,
    timezone_name: str | None = None,
) -> EarningsEvent:
    return EarningsEvent(
        company_identifier="company-1",
        ticker=ticker,
        event_date=day,
        event_type="quarterly_results",
        source="exchange filing",
        source_reference="filing-123",
        event_timestamp=timestamp,
        timezone=timezone_name,
        reporting_period="Q3 FY2024",
        timing=timing,  # type: ignore[arg-type]
        financial_observation_ids=("financial-1",),
        qualitative_observation_ids=("qualitative-1",),
    )


class _FakeFrame:
    def __init__(
        self,
        rows: list[tuple[date, dict[str, Any]]],
        columns: list[str] | None = None,
    ) -> None:
        self._rows = rows
        self.columns = columns or [
            "Open", "High", "Low", "Close", "Adj Close", "Volume",
            "Dividends", "Stock Splits",
        ]

    @property
    def empty(self) -> bool:
        return not self._rows

    def iterrows(self):
        return iter(self._rows)


def _row(
    close: float | None,
    *,
    volume: int | None = 100,
    adjusted: float | None = None,
) -> dict[str, Any]:
    return {
        "Open": close,
        "High": close,
        "Low": close,
        "Close": close,
        "Adj Close": close if adjusted is None else adjusted,
        "Volume": volume,
        "Dividends": 0.0,
        "Stock Splits": 0.0,
    }


class _FakeTicker:
    def __init__(self, frame: Any, calls: list[dict[str, Any]]) -> None:
        self.frame = frame
        self.calls = calls

    def history(self, **kwargs: Any) -> _FakeFrame:
        self.calls.append(kwargs)
        return self.frame


def _client_factory(frame: Any, calls: list[dict[str, Any]]):
    def create(ticker: str) -> _FakeTicker:
        if not ticker:
            raise AssertionError("Provider must supply a ticker.")
        return _FakeTicker(frame, calls)

    return create


def test_indian_ticker_construction_and_existing_suffixes():
    assert build_indian_instrument(symbol="hdfcbank", exchange="NSE").ticker == "HDFCBANK.NS"
    assert build_indian_instrument(symbol="TCS", exchange="BSE").ticker == "TCS.BO"
    assert build_indian_instrument(ticker="RELIANCE.NS").exchange == "NSE"
    assert build_indian_instrument(ticker="INFY.BO").ticker == "INFY.BO"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ticker": "TCS.NS", "exchange": "BSE"},
        {"symbol": "BAD SYMBOL", "exchange": "NSE"},
        {"symbol": "TCS"},
        {"ticker": "TCS.NS", "symbol": "TCS"},
    ],
)
def test_invalid_or_ambiguous_indian_tickers_are_rejected(kwargs):
    with pytest.raises(MarketDataError) as error:
        build_indian_instrument(**kwargs)
    assert error.value.code == "invalid_instrument"


def test_indian_benchmark_tickers_are_explicit():
    assert get_indian_benchmark("NIFTY 50").ticker == "^NSEI"
    assert get_indian_benchmark("NIFTY_BANK").ticker == "^NSEBANK"


def test_yfinance_provider_normalizes_provenance_and_corporate_actions():
    day_1, day_2 = date(2024, 1, 2), date(2024, 1, 3)
    frame = _FakeFrame([
        (day_2, {**_row(110, adjusted=108), "Dividends": 1.5, "Stock Splits": 2.0}),
        (day_1, _row(100, adjusted=99)),
        (day_1, _row(100, adjusted=99)),
    ])
    calls: list[dict[str, Any]] = []
    provider = YFinanceProvider(
        client_factory=_client_factory(frame, calls),
        clock=lambda: _RETRIEVED,
    )

    result = provider.fetch_daily_history(
        build_indian_instrument(symbol="TEST", exchange="NSE"),
        day_1,
        day_2 + timedelta(days=1),
    )

    assert [bar.date for bar in result.bars] == [day_1, day_2]
    assert result.bars[-1].adjusted_close == 108
    assert result.bars[-1].dividends == 1.5
    assert result.bars[-1].stock_splits == 2.0
    assert result.provenance.retrieved_at == _RETRIEVED
    assert result.provenance.actual_start_date == day_1
    assert result.provenance.actual_end_date == day_2
    assert result.provenance.price_basis == "adjusted"
    assert calls[0]["end"] == "2024-01-04"
    assert calls[0]["auto_adjust"] is False
    assert calls[0]["actions"] is True
    assert calls[0]["timeout"] == 10.0
    assert any(item.code == "observations_sorted" for item in result.warnings)
    assert any(item.code == "duplicate_observation_removed" for item in result.warnings)


def test_yfinance_timeout_can_be_configured_and_must_be_positive():
    day = date(2024, 1, 2)
    calls: list[dict[str, Any]] = []
    provider = YFinanceProvider(
        client_factory=_client_factory(
            _FakeFrame([(day, _row(100))]),
            calls,
        ),
        timeout_seconds=2.5,
    )
    provider.fetch_daily_history(
        build_indian_instrument(symbol="TEST", exchange="NSE"),
        day,
        day + timedelta(days=1),
    )
    assert calls[0]["timeout"] == 2.5
    with pytest.raises(ValueError, match="finite and positive"):
        YFinanceProvider(timeout_seconds=0)


def test_yfinance_provider_preserves_incomplete_ohlcv_values():
    frame = _FakeFrame([
        (date(2024, 1, 2), _row(100, volume=None)),
        (date(2024, 1, 3), {**_row(110), "Open": None}),
    ])
    provider = YFinanceProvider(
        client_factory=_client_factory(frame, []),
        clock=lambda: _RETRIEVED,
    )

    result = provider.fetch_daily_history(
        build_indian_instrument(symbol="TEST", exchange="NSE"),
        date(2024, 1, 1),
        date(2024, 1, 4),
    )

    assert result.bars[0].volume is None
    assert result.bars[1].open is None
    assert any(item.code == "incomplete_ohlcv" for item in result.warnings)


def test_yfinance_provider_accepts_pandas_history_without_network():
    index = pd.DatetimeIndex(
        [
            datetime(2024, 1, 2, tzinfo=timezone(timedelta(hours=5, minutes=30))),
            datetime(2024, 1, 3, tzinfo=timezone(timedelta(hours=5, minutes=30))),
        ],
        name="Date",
    )
    frame = pd.DataFrame(
        {
            "Open": [100.0, 101.0],
            "High": [102.0, 103.0],
            "Low": [99.0, 100.0],
            "Close": [101.0, 102.0],
            "Adj Close": [100.5, 101.5],
            "Volume": [1000, 1200],
            "Dividends": [0.0, 0.0],
            "Stock Splits": [0.0, 0.0],
        },
        index=index,
    )
    provider = YFinanceProvider(
        client_factory=_client_factory(frame, []),
        clock=lambda: _RETRIEVED,
    )

    result = provider.fetch_daily_history(
        build_indian_instrument(symbol="TEST", exchange="NSE"),
        date(2024, 1, 1),
        date(2024, 1, 4),
    )

    assert [bar.date for bar in result.bars] == [date(2024, 1, 2), date(2024, 1, 3)]
    assert result.bars[1].volume == 1200
    assert result.bars[1].adjusted_close == pytest.approx(101.5)


def test_yfinance_provider_reports_empty_and_conflicting_duplicate_data():
    instrument = build_indian_instrument(symbol="TEST", exchange="NSE")
    provider = YFinanceProvider(
        client_factory=_client_factory(_FakeFrame([]), []),
        clock=lambda: _RETRIEVED,
    )
    with pytest.raises(MarketDataError) as error:
        provider.fetch_daily_history(instrument, date(2024, 1, 1), date(2024, 2, 1))
    assert error.value.code == "no_data"

    day = date(2024, 1, 2)
    conflicting = _FakeFrame([(day, _row(100)), (day, _row(101))])
    provider = YFinanceProvider(
        client_factory=_client_factory(conflicting, []),
        clock=lambda: _RETRIEVED,
    )
    with pytest.raises(MarketDataError) as error:
        provider.fetch_daily_history(instrument, day, day + timedelta(days=1))
    assert error.value.code == "invalid_data"


def test_yfinance_provider_maps_network_and_request_errors():
    class BrokenTicker:
        def history(self, **kwargs: Any) -> None:
            if kwargs.get("interval") != "1d":
                raise AssertionError("Provider must request daily history.")
            raise TimeoutError("offline")

    def broken_factory(ticker: str) -> BrokenTicker:
        if not ticker:
            raise AssertionError("Provider must supply a ticker.")
        return BrokenTicker()

    provider = YFinanceProvider(
        client_factory=broken_factory,
        clock=lambda: _RETRIEVED,
    )
    instrument = build_indian_instrument(symbol="TEST", exchange="NSE")
    with pytest.raises(MarketDataError) as error:
        provider.fetch_daily_history(instrument, date(2024, 1, 1), date(2024, 2, 1))
    assert error.value.code == "provider_failure"

    with pytest.raises(MarketDataError) as error:
        provider.fetch_daily_history(
            instrument,
            date(2024, 1, 1),
            date(2024, 2, 1),
            interval="1h",
        )
    assert error.value.code == "unsupported_interval"


def test_yfinance_provider_rejects_missing_price_fields_and_invalid_date_ranges():
    instrument = build_indian_instrument(symbol="TEST", exchange="NSE")
    adjusted_only = _FakeFrame(
        [(date(2024, 1, 2), _row(100, adjusted=98))],
        columns=["Open", "High", "Low", "Adj Close", "Volume"],
    )
    provider = YFinanceProvider(
        client_factory=_client_factory(adjusted_only, []),
        clock=lambda: _RETRIEVED,
    )
    result = provider.fetch_daily_history(
        instrument,
        date(2024, 1, 1),
        date(2024, 1, 4),
    )
    assert result.bars[0].close is None
    assert result.bars[0].adjusted_close == 98
    assert any(item.code == "incomplete_ohlcv" for item in result.warnings)

    missing_prices = _FakeFrame(
        [(date(2024, 1, 2), _row(100))],
        columns=["Open", "High", "Low", "Volume"],
    )
    provider = YFinanceProvider(
        client_factory=_client_factory(missing_prices, []),
        clock=lambda: _RETRIEVED,
    )
    with pytest.raises(MarketDataError) as error:
        provider.fetch_daily_history(
            instrument,
            date(2024, 1, 1),
            date(2024, 1, 4),
        )
    assert error.value.code == "incomplete_ohlcv"

    with pytest.raises(MarketDataError) as error:
        provider.fetch_daily_history(
            instrument,
            date(2024, 1, 4),
            date(2024, 1, 4),
        )
    assert error.value.code == "invalid_date_range"


def test_daily_returns_and_cumulative_returns_use_explicit_price_basis():
    data = _data(
        [100, 110, 121],
        adjusted=[100, 115, 130],
    )
    raw_returns = calculate_daily_returns(data, "unadjusted")
    adjusted_returns = calculate_daily_returns(data, "adjusted")
    assert raw_returns[0].value_percent == pytest.approx(10.0)
    assert raw_returns[0].observations == 2
    assert raw_returns[0].missing_observations == 0
    assert adjusted_returns[0].value_percent == pytest.approx(15.0)
    assert calculate_cumulative_return(
        data, data.bars[0].date, data.bars[-1].date, "unadjusted"
    ).value == pytest.approx(21.0)
    assert calculate_cumulative_return(
        data, data.bars[0].date, data.bars[-1].date, "adjusted"
    ).value == pytest.approx(30.0)


def test_analysis_defaults_to_the_price_basis_recorded_in_provenance():
    data = _data([100, 110], adjusted=[50, 60])
    data = replace(
        data,
        provenance=replace(data.provenance, price_basis="unadjusted"),
    )
    returns = calculate_daily_returns(data)
    assert returns[0].value_percent == pytest.approx(10.0)
    assert returns[0].price_basis == "unadjusted"

    result = analyze_earnings_event(
        data,
        _event(data.bars[1].date, timing="before_market"),
        windows=(1,),
        volume_lookback_sessions=1,
        volatility_lookback_sessions=2,
        drawdown_sessions=1,
    )
    assert result.price_basis == "unadjusted"
    assert result.stock_provenance.price_basis == "unadjusted"
    assert result.event_windows[0].stock_return.price_basis == "unadjusted"


def test_missing_prices_are_unresolved_not_filled():
    data = _data([100, None, 120])
    returns = calculate_daily_returns(data)
    assert returns[0].value_percent is None
    assert returns[0].missing_observations == 1
    assert returns[1].value_percent is None
    metric = calculate_cumulative_return(data, data.bars[0].date, data.bars[-1].date)
    assert metric.value is None
    assert not metric.sufficient
    assert metric.missing_observations == 1


def test_maximum_drawdown_uses_peak_to_trough_price_moves():
    data = _data([100, 120, 90, 110])
    result = calculate_max_drawdown(data, data.bars[0].date, data.bars[-1].date)
    assert result.value == pytest.approx(-25.0)
    assert result.unit == "percent"


def test_volatility_is_unresolved_below_minimum_observation_count():
    data = _data([100, 101, 100, 102, 101])
    result = calculate_volatility(
        data,
        data.bars[0].date,
        data.bars[-1].date,
        min_observations=20,
    )
    assert result.value is None
    assert not result.sufficient
    assert result.observations == 4


def test_event_windows_benchmark_excess_and_pre_event_volume_baseline():
    day_0 = date(2024, 1, 1)
    dates = [day_0 + timedelta(days=index) for index in range(5)]
    stock = _data(
        [100, 105, 110, 100, 120],
        dates=dates,
        volumes=[10, 20, 45, 80, 90],
    )
    benchmark = _data(
        [100, 100, 100, 100, 100],
        dates=dates,
        instrument=MarketInstrument(
            ticker="^NSEI",
            symbol="NIFTY 50",
            exchange="NSE",
            currency="INR",
            instrument_type="index",
        ),
    )
    result = analyze_earnings_event(
        stock,
        _event(dates[2], timing="before_market"),
        benchmark,
        windows=(1, 3),
        volume_lookback_sessions=2,
        volatility_lookback_sessions=2,
        drawdown_sessions=3,
    )

    first, third = result.event_windows
    pre_first = result.pre_event_windows[0]
    assert result.reaction_session_date == dates[2]
    assert pre_first.stock_return.value == pytest.approx((105 / 100 - 1) * 100)
    assert pre_first.benchmark_return is not None
    assert pre_first.benchmark_return.value == pytest.approx(0.0)
    assert pre_first.excess_return is not None
    assert pre_first.excess_return.value == pytest.approx(5.0)
    assert result.pre_event_windows[1].stock_return.value is None
    assert not result.pre_event_windows[1].stock_return.sufficient
    assert first.stock_return.value == pytest.approx((110 / 105 - 1) * 100)
    assert first.benchmark_return is not None
    assert first.benchmark_return.value == pytest.approx(0.0)
    assert first.excess_return is not None
    assert first.excess_return.unit == "percentage_points"
    assert first.excess_return.value == pytest.approx((110 / 105 - 1) * 100)
    assert third.stock_return.value == pytest.approx((120 / 105 - 1) * 100)
    assert third.excess_return is not None
    assert third.excess_return.value == pytest.approx((120 / 105 - 1) * 100)
    assert result.reaction_session_volume.baseline_average == 15
    assert result.reaction_session_volume.multiple == 3
    assert result.reaction_session_volume.baseline_end_date == dates[1]
    assert result.post_event_max_drawdown.value == pytest.approx((100 / 110 - 1) * 100)


@pytest.mark.parametrize(
    ("timing", "expected_alignment", "expected_reaction_offset"),
    [
        ("before_market", "full_reaction_session", 0),
        ("after_market", "full_reaction_session", 1),
        ("during_market", "partial_session", 0),
        ("unknown", "uncertain", 0),
    ],
)
def test_event_timing_controls_reaction_session_alignment(
    timing, expected_alignment, expected_reaction_offset
):
    day_0 = date(2024, 1, 1)
    dates = [day_0 + timedelta(days=index) for index in range(4)]
    result = analyze_earnings_event(
        _data([100, 101, 102, 103], dates=dates),
        _event(dates[1], timing=timing),
        windows=(1,),
        volume_lookback_sessions=1,
        volatility_lookback_sessions=2,
        drawdown_sessions=1,
    )
    assert result.alignment == expected_alignment
    assert result.reaction_session_date == dates[1 + expected_reaction_offset]
    if timing == "during_market":
        assert any(item.code == "partial_session_exposure" for item in result.warnings)
    if timing == "unknown":
        assert any(item.code == "event_alignment_uncertain" for item in result.warnings)


def test_timestamp_timing_is_classified_only_with_timezone_context():
    day = date(2024, 1, 3)
    data = _data([100, 101, 102, 103], dates=[
        date(2024, 1, 1), date(2024, 1, 2), day, date(2024, 1, 4)
    ])
    event = _event(
        day,
        timestamp=datetime(2024, 1, 3, 10, 0),
        timezone_name="Asia/Kolkata",
    )
    result = analyze_earnings_event(
        data,
        event,
        windows=(1,),
        volume_lookback_sessions=1,
        volatility_lookback_sessions=2,
        drawdown_sessions=1,
    )
    assert result.alignment == "partial_session"

    naive_event = _event(day, timestamp=datetime(2024, 1, 3, 10, 0))
    uncertain = analyze_earnings_event(
        data,
        naive_event,
        windows=(1,),
        volume_lookback_sessions=1,
        volatility_lookback_sessions=2,
        drawdown_sessions=1,
    )
    assert uncertain.alignment == "uncertain"


def test_non_trading_event_date_records_alignment_adjustment():
    dates = [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 4)]
    result = analyze_earnings_event(
        _data([100, 101, 102], dates=dates),
        _event(date(2024, 1, 3), timing="before_market"),
        windows=(1,),
        volume_lookback_sessions=1,
        volatility_lookback_sessions=2,
        drawdown_sessions=1,
    )
    assert result.reaction_session_date == date(2024, 1, 4)
    assert result.adjustment_note is not None
    assert "2024-01-04" in result.adjustment_note


def test_after_market_event_excludes_same_date_session_and_uses_it_as_previous():
    dates = [date(2024, 1, 1) + timedelta(days=index) for index in range(4)]
    result = analyze_earnings_event(
        _data([100, 110, 121, 130], dates=dates),
        _event(dates[2], timing="after_market"),
        windows=(1,),
        volume_lookback_sessions=1,
        volatility_lookback_sessions=2,
        drawdown_sessions=1,
    )
    assert result.reaction_session_date == dates[3]
    assert result.previous_session_return.value == pytest.approx(10.0)
    assert result.pre_event_windows[0].stock_return.value == pytest.approx(10.0)
    assert "event-date session was excluded" in result.adjustment_note


def test_missing_benchmark_does_not_remove_stock_analysis():
    dates = [date(2024, 1, 1) + timedelta(days=index) for index in range(4)]
    result = analyze_earnings_event(
        _data([100, 101, 102, 103], dates=dates),
        _event(dates[1], timing="before_market"),
        windows=(1,),
        volume_lookback_sessions=1,
        volatility_lookback_sessions=2,
        drawdown_sessions=1,
        additional_warnings=(
            MarketDataWarning("benchmark_unavailable", "benchmark timeout"),
        ),
    )
    assert result.event_windows[0].stock_return.sufficient
    assert result.event_windows[0].benchmark_return is None
    assert result.event_windows[0].excess_return is None
    assert any(item.code == "benchmark_unavailable" for item in result.warnings)


def test_benchmark_window_requires_the_same_observation_dates():
    stock_dates = [date(2024, 1, 1) + timedelta(days=index) for index in range(4)]
    benchmark_dates = [stock_dates[0], stock_dates[1], stock_dates[3]]
    benchmark = _data(
        [100, 101, 103],
        dates=benchmark_dates,
        instrument=get_indian_benchmark("nifty50"),
    )
    result = analyze_earnings_event(
        _data([100, 101, 102, 103], dates=stock_dates),
        _event(stock_dates[2], timing="before_market"),
        benchmark,
        windows=(1,),
        volume_lookback_sessions=1,
        volatility_lookback_sessions=2,
        drawdown_sessions=1,
    )
    assert result.event_windows[0].stock_return.sufficient
    assert result.event_windows[0].benchmark_return is not None
    assert not result.event_windows[0].benchmark_return.sufficient
    assert result.event_windows[0].excess_return is not None
    assert result.event_windows[0].excess_return.value is None


def test_provider_benchmark_failure_preserves_stock_result_and_warns():
    dates = [date(2024, 1, 1) + timedelta(days=index) for index in range(4)]
    stock = _data([100, 101, 102, 103], dates=dates)

    class Provider:
        provider_name = "mock"

        def __init__(self):
            self.calls = 0

        def fetch_daily_history(
            self,
            instrument: MarketInstrument,
            start_date: date,
            end_date: date,
            *,
            price_basis="adjusted",
            interval="1d",
        ):
            self.calls += 1
            if (
                self.calls == 1
                and instrument.ticker == stock.instrument.ticker
                and start_date <= end_date
                and price_basis == "adjusted"
                and interval == "1d"
            ):
                return stock
            raise MarketDataError("provider_failure", "benchmark offline")

    result = analyze_earnings_event_with_provider(
        Provider(),
        stock.instrument,
        _event(dates[1], timing="before_market"),
        dates[0],
        dates[-1] + timedelta(days=1),
        benchmark=get_indian_benchmark("nifty50"),
        windows=(1,),
        volume_lookback_sessions=1,
        volatility_lookback_sessions=2,
        drawdown_sessions=1,
    )
    assert result.event_windows[0].stock_return.sufficient
    assert result.benchmark_provenance is None
    assert any(item.code == "benchmark_unavailable" for item in result.warnings)


def test_short_event_windows_remain_unresolved_instead_of_filling_values():
    dates = [date(2024, 1, 1) + timedelta(days=index) for index in range(4)]
    result = analyze_earnings_event(
        _data([100, 101, 102, 103], dates=dates),
        _event(dates[2], timing="before_market"),
        windows=(1, 3, 5, 10, 30),
        volume_lookback_sessions=1,
        volatility_lookback_sessions=2,
        drawdown_sessions=30,
    )
    assert result.event_windows[0].stock_return.value is not None
    for window in result.event_windows[1:]:
        assert window.stock_return.value is None
        assert not window.stock_return.sufficient
        assert window.stock_return.missing_observations > 0


def test_event_ticker_must_match_historical_instrument():
    with pytest.raises(MarketDataError) as error:
        analyze_earnings_event(
            _data([100, 101]),
            _event(date(2024, 1, 1), ticker="OTHER.NS"),
            windows=(1,),
        )
    assert error.value.code == "invalid_instrument"

