"""Provider-independent deterministic market and earnings-event analysis."""
from __future__ import annotations

import math
import statistics
from dataclasses import replace
from datetime import date, time, timedelta, timezone
from typing import Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from agents.market_provider import MarketDataProvider
from models.market import (
    DailyReturn,
    EarningsEvent,
    EarningsEventAnalysis,
    EventAlignment,
    EventTiming,
    EventVolumeResult,
    EventWindowPerformance,
    HistoricalMarketData,
    MarketBar,
    MarketDataError,
    MarketDataWarning,
    MarketMetricResult,
    MarketInstrument,
    PriceBasis,
    VolatilityChangeResult,
    build_indian_instrument,
)


_DEFAULT_EVENT_WINDOWS = (1, 3, 5, 10, 30)
_MIN_VOLATILITY_OBSERVATIONS = 20
_TRADING_DAYS_PER_YEAR = 252
_NSE_OPEN = time(9, 15)
_NSE_CLOSE = time(15, 30)


def calculate_daily_returns(
    data: HistoricalMarketData,
    price_basis: PriceBasis | None = None,
) -> tuple[DailyReturn, ...]:
    """Calculate close-to-close returns without filling missing prices."""
    basis = _resolve_price_basis(data, price_basis)
    return _daily_returns_for_bars(_ordered_bars(data.bars), basis)


def _daily_returns_for_bars(
    bars: Sequence[MarketBar],
    price_basis: PriceBasis,
) -> tuple[DailyReturn, ...]:
    returns: list[DailyReturn] = []
    for previous, current in zip(bars, bars[1:]):
        previous_price = _price(previous, price_basis)
        current_price = _price(current, price_basis)
        if previous_price is None or current_price is None or previous_price <= 0:
            observed_prices = sum(
                price is not None for price in (previous_price, current_price)
            )
            returns.append(
                DailyReturn(
                    observation_date=current.date,
                    previous_date=previous.date,
                    value_percent=None,
                    price_basis=price_basis,
                    observations=observed_prices,
                    missing_observations=2 - observed_prices,
                    sufficient=False,
                    reason="A positive price is missing for this close-to-close pair.",
                )
            )
            continue
        returns.append(
            DailyReturn(
                observation_date=current.date,
                previous_date=previous.date,
                value_percent=(current_price / previous_price - 1.0) * 100.0,
                price_basis=price_basis,
                observations=2,
                missing_observations=0,
                sufficient=True,
            )
        )
    return tuple(returns)


def calculate_cumulative_return(
    data: HistoricalMarketData,
    start_date: date,
    end_date: date,
    price_basis: PriceBasis | None = None,
) -> MarketMetricResult:
    """Calculate return between exact daily close dates, inclusive as a window."""
    basis = _resolve_price_basis(data, price_basis)
    bars = _ordered_bars(data.bars)
    start_index = next(
        (index for index, bar in enumerate(bars) if bar.date == start_date),
        None,
    )
    end_index = next(
        (index for index, bar in enumerate(bars) if bar.date == end_date),
        None,
    )
    if start_index is None or end_index is None:
        return MarketMetricResult(
            metric_name="cumulative_return",
            value=None,
            unit="percent",
            start_date=start_date,
            end_date=end_date,
            observations=0,
            missing_observations=int(start_index is None) + int(end_index is None),
            sufficient=False,
            price_basis=basis,
            reason="Both window endpoints must be available trading-session dates.",
        )
    if start_index >= end_index:
        return MarketMetricResult(
            metric_name="cumulative_return",
            value=None,
            unit="percent",
            start_date=start_date,
            end_date=end_date,
            observations=0,
            missing_observations=0,
            sufficient=False,
            price_basis=basis,
            reason="Start date must precede end date.",
        )

    window = bars[start_index : end_index + 1]
    prices = [_price(bar, basis) for bar in window]
    missing = sum(price is None or price <= 0 for price in prices)
    sufficient = missing == 0 and len(prices) >= 2
    valid_pairs = sum(
        1
        for previous, current in zip(prices, prices[1:])
        if previous is not None and current is not None
    )
    return MarketMetricResult(
        metric_name="cumulative_return",
        value=(
            (prices[-1] / prices[0] - 1.0) * 100.0
            if sufficient
            else None
        ),
        unit="percent",
        start_date=start_date,
        end_date=end_date,
        observations=valid_pairs,
        missing_observations=missing,
        sufficient=sufficient,
        price_basis=basis,
        reason=None if sufficient else "Window contains missing or invalid prices.",
    )


def calculate_max_drawdown(
    data: HistoricalMarketData,
    start_date: date,
    end_date: date,
    price_basis: PriceBasis | None = None,
) -> MarketMetricResult:
    """Calculate peak-to-trough drawdown within an inclusive close-price window."""
    basis = _resolve_price_basis(data, price_basis)
    bars = _ordered_bars(data.bars)
    window = [
        bar for bar in bars if start_date <= bar.date <= end_date
    ]
    prices = [_price(bar, basis) for bar in window]
    missing = sum(price is None for price in prices)
    sufficient = len(prices) >= 2 and missing == 0
    valid_pairs = sum(
        1
        for previous, current in zip(prices, prices[1:])
        if previous is not None and current is not None
    )
    drawdown: float | None = None
    if sufficient:
        numeric_prices = [price for price in prices if price is not None]
        peak = numeric_prices[0]
        drawdowns: list[float] = []
        for current in numeric_prices[1:]:
            peak = max(peak, current)
            drawdowns.append((current / peak - 1.0) * 100.0)
        drawdown = min(drawdowns)
    return MarketMetricResult(
        metric_name="maximum_drawdown",
        value=drawdown,
        unit="percent",
        start_date=window[0].date if window else start_date,
        end_date=window[-1].date if window else end_date,
        observations=valid_pairs,
        missing_observations=missing + max(2 - len(window), 0),
        sufficient=sufficient,
        price_basis=basis,
        reason=(
            None
            if sufficient
            else "At least two complete positive prices are required in the window."
        ),
    )


def calculate_volatility(
    data: HistoricalMarketData,
    start_date: date,
    end_date: date,
    price_basis: PriceBasis | None = None,
    min_observations: int = _MIN_VOLATILITY_OBSERVATIONS,
) -> MarketMetricResult:
    """Return annualized sample standard deviation of daily percentage returns.

    Volatility is annualized with ``sqrt(252)`` and requires at least
    ``min_observations`` complete daily returns in the inclusive date window.
    """
    if (
        not isinstance(min_observations, int)
        or isinstance(min_observations, bool)
        or min_observations < 2
    ):
        raise MarketDataError(
            "insufficient_observations",
            "At least two daily returns are required to estimate volatility.",
        )
    basis = _resolve_price_basis(data, price_basis)
    selected = [
        item
        for item in calculate_daily_returns(data, basis)
        if start_date <= item.observation_date <= end_date
    ]
    values = [
        item.value_percent
        for item in selected
        if item.sufficient and item.value_percent is not None
    ]
    missing = len(selected) - len(values)
    sufficient = len(values) >= min_observations and missing == 0
    reason = None
    if missing:
        reason = "The volatility window contains missing daily returns."
    elif len(values) < min_observations:
        reason = (
            f"At least {min_observations} complete daily returns are required; "
            f"{len(values)} were available."
        )
    return MarketMetricResult(
        metric_name="annualized_volatility",
        value=(
            statistics.stdev(values) * math.sqrt(_TRADING_DAYS_PER_YEAR)
            if sufficient
            else None
        ),
        unit="percent_annualized",
        start_date=selected[0].observation_date if selected else start_date,
        end_date=selected[-1].observation_date if selected else end_date,
        observations=len(values),
        missing_observations=missing,
        sufficient=sufficient,
        price_basis=basis,
        reason=reason,
    )


def analyze_earnings_event(
    stock_data: HistoricalMarketData,
    event: EarningsEvent,
    benchmark_data: HistoricalMarketData | None = None,
    *,
    price_basis: PriceBasis | None = None,
    windows: Sequence[int] = _DEFAULT_EVENT_WINDOWS,
    volume_lookback_sessions: int = 20,
    volatility_lookback_sessions: int = 20,
    drawdown_sessions: int = 30,
    additional_warnings: Sequence[MarketDataWarning] = (),
) -> EarningsEventAnalysis:
    """Analyze observed market behaviour around an explicitly supplied event."""
    stock_bars = _ordered_bars(stock_data.bars)
    basis = _resolve_price_basis(stock_data, price_basis)
    if not stock_bars:
        raise MarketDataError("no_data", "Stock history contains no observations.")
    if (
        not isinstance(volume_lookback_sessions, int)
        or isinstance(volume_lookback_sessions, bool)
        or volume_lookback_sessions < 1
    ):
        raise MarketDataError(
            "insufficient_observations",
            "Volume lookback must contain at least one session.",
        )
    if (
        not isinstance(volatility_lookback_sessions, int)
        or isinstance(volatility_lookback_sessions, bool)
        or volatility_lookback_sessions < 2
    ):
        raise MarketDataError(
            "insufficient_observations",
            "Volatility lookback must contain at least two sessions.",
        )
    if (
        not isinstance(drawdown_sessions, int)
        or isinstance(drawdown_sessions, bool)
        or drawdown_sessions < 1
    ):
        raise MarketDataError(
            "insufficient_observations",
            "Drawdown window must contain at least one session.",
        )
    if not windows or any(
        not isinstance(session_count, int)
        or isinstance(session_count, bool)
        or session_count < 1
        for session_count in windows
    ):
        raise MarketDataError(
            "insufficient_observations",
            "Event return windows must contain positive session counts.",
        )
    _validate_event_instrument(event, stock_data.instrument)

    warnings_found = list(stock_data.warnings)
    warnings_found.extend(additional_warnings)
    if benchmark_data is not None:
        warnings_found.extend(benchmark_data.warnings)

    timing, timing_warning = _resolve_event_timing(event)
    if timing_warning:
        warnings_found.append(timing_warning)
    alignment: EventAlignment
    if timing in {"before_market", "after_market"}:
        alignment = "full_reaction_session"
    elif timing == "during_market":
        alignment = "partial_session"
        warnings_found.append(
            MarketDataWarning(
                "partial_session_exposure",
                "The announcement occurred during market hours; the first "
                "close-to-close return includes potential pre-announcement trading.",
            )
        )
    else:
        alignment = "uncertain"
        warnings_found.append(
            MarketDataWarning(
                "event_alignment_uncertain",
                "Announcement time is unknown; event-date analysis is calendar-aligned "
                "and may include pre-announcement trading.",
            )
        )

    reaction_index = _reaction_session_index(stock_bars, event.event_date, timing)
    reaction_date = (
        stock_bars[reaction_index].date if reaction_index is not None else None
    )
    adjustment_note = _event_adjustment_note(
        event.event_date,
        reaction_date,
        timing,
    )
    if adjustment_note:
        warnings_found.append(
            MarketDataWarning("event_date_adjusted", adjustment_note)
        )

    previous_session_index = _previous_session_index(
        stock_bars,
        event.event_date,
        timing,
    )
    previous_return = _previous_session_return(
        stock_bars,
        previous_session_index,
        basis,
    )
    benchmark_bars = (
        _ordered_bars(benchmark_data.bars)
        if benchmark_data is not None
        else None
    )
    pre_event_windows = tuple(
        _build_window_performance(
            stock_bars,
            (
                previous_session_index - session_count + 1
                if previous_session_index is not None
                else None
            ),
            session_count,
            basis,
            benchmark_bars,
            "pre_event_return",
        )
        for session_count in windows
    )
    window_results = tuple(
        _build_window_performance(
            stock_bars,
            reaction_index,
            session_count,
            basis,
            benchmark_bars,
            "event_window_return",
        )
        for session_count in windows
    )

    volume_result = (
        _reaction_volume(stock_bars, reaction_index, volume_lookback_sessions)
        if reaction_index is not None
        else _unresolved_volume(
            volume_lookback_sessions,
            "No reaction session is available in the fetched stock history.",
        )
    )
    volatility_result = _event_volatility_change(
        stock_bars,
        reaction_index,
        basis,
        volatility_lookback_sessions,
    )
    drawdown_result = (
        _maximum_drawdown(
            stock_bars,
            reaction_index,
            drawdown_sessions,
            basis,
        )
        if reaction_index is not None
        else _unresolved_metric(
            "maximum_drawdown",
            "percent",
            drawdown_sessions,
            "No reaction session is available in the fetched stock history.",
            price_basis=basis,
        )
    )
    return EarningsEventAnalysis(
        event=event,
        alignment=alignment,
        reaction_session_date=reaction_date,
        adjustment_note=adjustment_note,
        previous_session_return=previous_return,
        pre_event_windows=pre_event_windows,
        event_windows=window_results,
        reaction_session_volume=volume_result,
        volatility_change=volatility_result,
        post_event_max_drawdown=drawdown_result,
        price_basis=basis,
        stock_provenance=replace(stock_data.provenance, price_basis=basis),
        benchmark_provenance=(
            replace(benchmark_data.provenance, price_basis=basis)
            if benchmark_data is not None
            else None
        ),
        warnings=tuple(_unique_warnings(warnings_found)),
    )


def analyze_earnings_event_with_provider(
    provider: MarketDataProvider,
    instrument: MarketInstrument,
    event: EarningsEvent,
    start_date: date,
    end_date: date,
    *,
    benchmark: MarketInstrument | None = None,
    price_basis: PriceBasis = "adjusted",
    windows: Sequence[int] = _DEFAULT_EVENT_WINDOWS,
    volume_lookback_sessions: int = 20,
    volatility_lookback_sessions: int = 20,
    drawdown_sessions: int = 30,
) -> EarningsEventAnalysis:
    """Fetch stock/optional benchmark data and analyze, isolating benchmark failure."""
    stock_data = provider.fetch_daily_history(
        instrument,
        start_date,
        end_date,
        price_basis=price_basis,
    )
    benchmark_data: HistoricalMarketData | None = None
    extra_warnings: list[MarketDataWarning] = []
    if benchmark is not None:
        try:
            benchmark_data = provider.fetch_daily_history(
                benchmark,
                start_date,
                end_date,
                price_basis=price_basis,
            )
        except MarketDataError as exc:
            extra_warnings.append(
                MarketDataWarning(
                    "benchmark_unavailable",
                    f"Benchmark {benchmark.ticker} could not be retrieved "
                    f"({exc.code}): {exc.message}",
                )
            )
    return analyze_earnings_event(
        stock_data,
        event,
        benchmark_data,
        price_basis=price_basis,
        windows=windows,
        volume_lookback_sessions=volume_lookback_sessions,
        volatility_lookback_sessions=volatility_lookback_sessions,
        drawdown_sessions=drawdown_sessions,
        additional_warnings=extra_warnings,
    )


def _ordered_bars(bars: Sequence[MarketBar]) -> list[MarketBar]:
    ordered = sorted(bars, key=lambda item: item.date)
    unique: list[MarketBar] = []
    for bar in ordered:
        if unique and unique[-1].date == bar.date:
            if unique[-1] != bar:
                raise MarketDataError(
                    "invalid_data",
                    f"Conflicting duplicate observations for {bar.date}.",
                )
            continue
        unique.append(bar)
    return unique


def _price(bar: MarketBar, basis: PriceBasis) -> float | None:
    _validate_price_basis(basis)
    value = bar.adjusted_close if basis == "adjusted" else bar.close
    if value is None or not math.isfinite(value) or value <= 0:
        return None
    return value


def _return_over_sessions(
    bars: Sequence[MarketBar],
    first_session_index: int | None,
    sessions: int,
    basis: PriceBasis,
    metric_name: str,
) -> MarketMetricResult:
    if first_session_index is None:
        return _unresolved_metric(
            metric_name,
            "percent",
            sessions,
            "No reaction session is available.",
            price_basis=basis,
        )
    base_index = first_session_index - 1
    last_expected_index = first_session_index + sessions - 1
    left = max(0, base_index)
    right = min(len(bars) - 1, last_expected_index)
    selected = bars[left : right + 1] if left <= right else []
    prices = [_price(bar, basis) for bar in selected]
    missing = max(sessions + 1 - len(selected), 0) + sum(
        price is None for price in prices
    )
    valid_pairs = sum(
        1
        for previous, current in zip(prices, prices[1:])
        if previous is not None and current is not None
    )
    sufficient = (
        base_index >= 0
        and last_expected_index < len(bars)
        and missing == 0
        and len(prices) == sessions + 1
    )
    value = (
        (prices[-1] / prices[0] - 1.0) * 100.0
        if sufficient and prices[0] is not None and prices[-1] is not None
        else None
    )
    reason = None
    if not sufficient:
        reason = (
            "The requested trading-session window contains missing prices or "
            "does not have enough observations."
        )
    start = bars[base_index].date if base_index >= 0 else None
    end = (
        bars[min(last_expected_index, len(bars) - 1)].date
        if bars
        else None
    )
    return MarketMetricResult(
        metric_name=metric_name,
        value=value,
        unit="percent",
        start_date=start,
        end_date=end,
        observations=valid_pairs,
        missing_observations=missing,
        sufficient=sufficient,
        price_basis=basis,
        reason=reason,
    )


def _build_window_performance(
    stock_bars: Sequence[MarketBar],
    first_session_index: int | None,
    sessions: int,
    basis: PriceBasis,
    benchmark_bars: Sequence[MarketBar] | None,
    metric_name: str,
) -> EventWindowPerformance:
    stock_metric = _return_over_sessions(
        stock_bars,
        first_session_index,
        sessions,
        basis,
        metric_name,
    )
    benchmark_metric: MarketMetricResult | None = None
    excess_metric: MarketMetricResult | None = None
    if benchmark_bars is not None:
        benchmark_metric = _benchmark_return(
            benchmark_bars,
            stock_metric,
            sessions,
            basis,
            _stock_window_dates(stock_bars, first_session_index, sessions),
        )
        if stock_metric.sufficient and benchmark_metric.sufficient:
            if stock_metric.value is not None and benchmark_metric.value is not None:
                excess_metric = MarketMetricResult(
                    metric_name="excess_return",
                    value=stock_metric.value - benchmark_metric.value,
                    unit="percentage_points",
                    start_date=stock_metric.start_date,
                    end_date=stock_metric.end_date,
                    observations=min(
                        stock_metric.observations,
                        benchmark_metric.observations,
                    ),
                    missing_observations=0,
                    sufficient=True,
                    price_basis=basis,
                )
        else:
            excess_metric = _unresolved_metric(
                "excess_return",
                "percentage_points",
                sessions,
                "Stock and benchmark returns are not both reliable over the same dates.",
                start_date=stock_metric.start_date,
                end_date=stock_metric.end_date,
                price_basis=basis,
            )
    return EventWindowPerformance(
        sessions=sessions,
        stock_return=stock_metric,
        benchmark_return=benchmark_metric,
        excess_return=excess_metric,
    )


def _benchmark_return(
    bars: Sequence[MarketBar],
    stock_metric: MarketMetricResult,
    sessions: int,
    basis: PriceBasis,
    expected_dates: Sequence[date] | None,
) -> MarketMetricResult:
    if not stock_metric.sufficient:
        return _unresolved_metric(
            "benchmark_return",
            "percent",
            sessions,
            "Stock window is insufficient, so an effective benchmark window "
            "cannot be established.",
            start_date=stock_metric.start_date,
            end_date=stock_metric.end_date,
            price_basis=basis,
        )
    if expected_dates is None or len(expected_dates) != sessions + 1:
        return _unresolved_metric(
            "benchmark_return",
            "percent",
            sessions,
            "Stock window does not expose all exact comparison dates.",
            price_basis=basis,
        )
    date_indices = {bar.date: index for index, bar in enumerate(bars)}
    matched_indices = [date_indices.get(day) for day in expected_dates]
    if any(index is None for index in matched_indices):
        return _unresolved_metric(
            "benchmark_return",
            "percent",
            sessions,
            "Benchmark does not have matching observations for the stock's "
            "effective date window.",
            start_date=expected_dates[0],
            end_date=expected_dates[-1],
            price_basis=basis,
        )
    indices = [index for index in matched_indices if index is not None]
    if indices != list(range(indices[0], indices[0] + sessions + 1)):
        return _unresolved_metric(
            "benchmark_return",
            "percent",
            sessions,
            "Benchmark does not have a matching starting close.",
            start_date=expected_dates[0],
            end_date=expected_dates[-1],
            price_basis=basis,
        )
    base_index = indices[0]
    return _return_over_sessions(
        bars,
        base_index + 1,
        sessions,
        basis,
        "benchmark_return",
    )


def _stock_window_dates(
    bars: Sequence[MarketBar],
    first_session_index: int | None,
    sessions: int,
) -> tuple[date, ...] | None:
    if (
        first_session_index is None
        or first_session_index < 1
        or first_session_index + sessions > len(bars)
    ):
        return None
    return tuple(
        bars[index].date
        for index in range(first_session_index - 1, first_session_index + sessions)
    )


def _reaction_volume(
    bars: Sequence[MarketBar],
    reaction_index: int,
    lookback_sessions: int,
) -> EventVolumeResult:
    event_bar = bars[reaction_index]
    baseline = bars[max(0, reaction_index - lookback_sessions) : reaction_index]
    volumes = [bar.volume for bar in baseline]
    valid_volumes = [value for value in volumes if value is not None]
    missing = lookback_sessions - len(valid_volumes)
    sufficient = (
        len(baseline) == lookback_sessions
        and missing == 0
        and event_bar.volume is not None
    )
    average = (
        sum(valid_volumes) / len(valid_volumes)
        if len(valid_volumes) == lookback_sessions
        else None
    )
    multiple = (
        event_bar.volume / average
        if sufficient and average is not None and average > 0
        else None
    )
    reason = None
    if event_bar.volume is None:
        reason = "Reaction-session volume is unavailable."
    elif len(baseline) < lookback_sessions:
        reason = (
            f"Requested {lookback_sessions} pre-session observations; "
            f"{len(baseline)} were available."
        )
    elif missing:
        reason = "Pre-session baseline contains missing volume observations."
    elif average == 0:
        reason = "Pre-session average volume is zero; a multiple is undefined."
    return EventVolumeResult(
        session_date=event_bar.date,
        session_volume=event_bar.volume,
        baseline_average=average,
        multiple=multiple,
        baseline_start_date=baseline[0].date if baseline else None,
        baseline_end_date=baseline[-1].date if baseline else None,
        baseline_lookback_sessions=lookback_sessions,
        baseline_observations=len(valid_volumes),
        missing_observations=missing,
        sufficient=sufficient and average is not None and average > 0,
        reason=reason,
    )


def _event_volatility_change(
    bars: Sequence[MarketBar],
    reaction_index: int | None,
    basis: PriceBasis,
    lookback_sessions: int,
) -> VolatilityChangeResult:
    if reaction_index is None:
        reason = "No reaction session is available."
        unresolved = _unresolved_metric(
            "annualized_volatility",
            "percent_annualized",
            lookback_sessions,
            reason,
            price_basis=basis,
        )
        return VolatilityChangeResult(unresolved, unresolved, None, False, reason)

    returns = _daily_returns_for_bars(bars, basis)
    reaction_date = bars[reaction_index].date
    pre = [item for item in returns if item.observation_date < reaction_date]
    post = [item for item in returns if item.observation_date >= reaction_date]
    pre_metric = _volatility_from_returns(
        pre[-lookback_sessions:],
        lookback_sessions,
        basis,
    )
    post_metric = _volatility_from_returns(
        post[:lookback_sessions],
        lookback_sessions,
        basis,
    )
    sufficient = pre_metric.sufficient and post_metric.sufficient
    change = (
        post_metric.value - pre_metric.value
        if sufficient
        and post_metric.value is not None
        and pre_metric.value is not None
        else None
    )
    reason = None if sufficient else (
        "Both pre-event and post-event windows require "
        f"{lookback_sessions} complete daily returns."
    )
    return VolatilityChangeResult(
        pre_event=pre_metric,
        post_event=post_metric,
        change_percentage_points=change,
        sufficient=sufficient,
        reason=reason,
    )


def _volatility_from_returns(
    returns: Sequence[DailyReturn],
    expected: int,
    basis: PriceBasis,
) -> MarketMetricResult:
    values = [
        item.value_percent
        for item in returns
        if item.sufficient and item.value_percent is not None
    ]
    missing = max(expected - len(returns), 0) + len(returns) - len(values)
    sufficient = len(returns) == expected and missing == 0 and len(values) >= 2
    return MarketMetricResult(
        metric_name="annualized_volatility",
        value=(
            statistics.stdev(values) * math.sqrt(_TRADING_DAYS_PER_YEAR)
            if sufficient
            else None
        ),
        unit="percent_annualized",
        start_date=returns[0].previous_date if returns else None,
        end_date=returns[-1].observation_date if returns else None,
        observations=len(values),
        missing_observations=missing,
        sufficient=sufficient,
        price_basis=basis,
        reason=None if sufficient else "Insufficient or incomplete daily returns.",
    )


def _maximum_drawdown(
    bars: Sequence[MarketBar],
    reaction_index: int,
    sessions: int,
    basis: PriceBasis,
) -> MarketMetricResult:
    """Measure drawdown from the prior close through requested reaction sessions."""
    result = _return_window_prices(bars, reaction_index, sessions, basis)
    prices, start_date, end_date, missing = result
    sufficient = len(prices) == sessions + 1 and missing == 0 and len(prices) >= 2
    max_drawdown: float | None = None
    if sufficient:
        peak = prices[0]
        drawdowns: list[float] = []
        for current in prices[1:]:
            peak = max(peak, current)
            drawdowns.append((current / peak - 1.0) * 100.0)
        max_drawdown = min(drawdowns)
    return MarketMetricResult(
        metric_name="maximum_drawdown",
        value=max_drawdown,
        unit="percent",
        start_date=start_date,
        end_date=end_date,
        observations=max(len(prices) - 1, 0),
        missing_observations=missing,
        sufficient=sufficient,
        price_basis=basis,
        reason=None if sufficient else "Drawdown window contains missing or insufficient prices.",
    )


def _return_window_prices(
    bars: Sequence[MarketBar],
    first_session_index: int,
    sessions: int,
    basis: PriceBasis,
) -> tuple[list[float], date | None, date | None, int]:
    base_index = first_session_index - 1
    last_expected_index = first_session_index + sessions - 1
    left = max(0, base_index)
    right = min(len(bars) - 1, last_expected_index)
    selected = bars[left : right + 1] if left <= right else []
    prices = [
        value
        for bar in selected
        if (value := _price(bar, basis)) is not None
    ]
    missing = max(sessions + 1 - len(selected), 0) + (
        len(selected) - len(prices)
    )
    start_date = bars[base_index].date if base_index >= 0 else None
    end_date = bars[min(last_expected_index, len(bars) - 1)].date if bars else None
    return prices, start_date, end_date, missing


def _previous_session_index(
    bars: Sequence[MarketBar],
    event_date: date,
    timing: EventTiming,
) -> int | None:
    previous_indices = [
        index
        for index, bar in enumerate(bars)
        if bar.date < event_date or (timing == "after_market" and bar.date == event_date)
    ]
    return previous_indices[-1] if previous_indices else None


def _previous_session_return(
    bars: Sequence[MarketBar],
    previous_index: int | None,
    basis: PriceBasis,
) -> MarketMetricResult:
    if previous_index is None:
        return _unresolved_metric(
            "previous_session_return",
            "percent",
            1,
            "No trading session before the announcement is present.",
            price_basis=basis,
        )
    if previous_index == 0:
        return _unresolved_metric(
            "previous_session_return",
            "percent",
            1,
            "The prior session return requires an earlier close.",
            end_date=bars[previous_index].date,
            price_basis=basis,
        )
    result = _return_over_sessions(
        bars,
        previous_index,
        1,
        basis,
        "previous_session_return",
    )
    return result


def _reaction_session_index(
    bars: Sequence[MarketBar],
    event_date: date,
    timing: EventTiming,
) -> int | None:
    for index, bar in enumerate(bars):
        if timing == "after_market":
            if bar.date > event_date:
                return index
        elif bar.date >= event_date:
            return index
    return None


def _event_adjustment_note(
    event_date: date,
    reaction_date: date | None,
    timing: EventTiming,
) -> str | None:
    if reaction_date is None:
        return "No applicable reaction session exists in the retrieved date range."
    if timing == "after_market":
        return (
            f"After-market announcement aligned to the first applicable session, "
            f"{reaction_date.isoformat()}; the event-date session was excluded."
        )
    if reaction_date != event_date:
        return (
            f"Event date {event_date.isoformat()} aligned to the first applicable "
            f"trading session, {reaction_date.isoformat()}."
        )
    return None


def _resolve_event_timing(
    event: EarningsEvent,
) -> tuple[EventTiming, MarketDataWarning | None]:
    if event.timing not in {
        "before_market",
        "during_market",
        "after_market",
        "unknown",
    }:
        raise MarketDataError(
            "event_alignment_uncertain",
            f"Unsupported announcement timing: {event.timing!r}.",
        )
    if event.timing != "unknown":
        return event.timing, None
    timestamp = event.event_timestamp
    if timestamp is None:
        return "unknown", None

    try:
        if event.timezone:
            if event.timezone in {"Asia/Kolkata", "Asia/Calcutta"}:
                zone = timezone(timedelta(hours=5, minutes=30))
            else:
                zone = ZoneInfo(event.timezone)
            local_timestamp = (
                timestamp.replace(tzinfo=zone)
                if timestamp.tzinfo is None
                else timestamp.astimezone(zone)
            )
        elif timestamp.tzinfo is not None:
            local_timestamp = timestamp
        else:
            return (
                "unknown",
                MarketDataWarning(
                    "event_alignment_uncertain",
                    "Event timestamp has no timezone; timing was not inferred.",
                ),
            )
    except (ZoneInfoNotFoundError, ValueError):
        return (
            "unknown",
            MarketDataWarning(
                "event_alignment_uncertain",
                f"Event timezone {event.timezone!r} is invalid; timing was not inferred.",
            ),
        )

    if local_timestamp.date() != event.event_date:
        date_warning = MarketDataWarning(
            "event_timestamp_date_mismatch",
            "The supplied timestamp's local date differs from event_date; "
            "the explicit event_date remains the alignment date.",
        )
    else:
        date_warning = None

    local_time = local_timestamp.timetz().replace(tzinfo=None)
    if local_time < _NSE_OPEN:
        return "before_market", date_warning
    if local_time < _NSE_CLOSE:
        return "during_market", date_warning
    return "after_market", date_warning


def _validate_event_instrument(
    event: EarningsEvent,
    instrument: MarketInstrument,
) -> None:
    if not event.ticker:
        raise MarketDataError(
            "invalid_instrument",
            "Earnings event must identify the analyzed ticker.",
        )
    if instrument.instrument_type == "index":
        matches = event.ticker.casefold() == instrument.ticker.casefold()
    else:
        try:
            event_instrument = build_indian_instrument(
                ticker=event.ticker,
                exchange=instrument.exchange,
            )
        except MarketDataError as exc:
            raise MarketDataError(
                "invalid_instrument",
                f"Invalid earnings-event ticker: {exc.message}",
            ) from exc
        matches = event_instrument.ticker == instrument.ticker
    if not matches:
        raise MarketDataError(
            "invalid_instrument",
            f"Event ticker {event.ticker!r} does not match analyzed "
            f"instrument {instrument.ticker!r}.",
        )


def _unresolved_metric(
    metric_name: str,
    unit: str,
    expected_observations: int,
    reason: str,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    price_basis: PriceBasis | None = None,
) -> MarketMetricResult:
    return MarketMetricResult(
        metric_name=metric_name,
        value=None,
        unit=unit,
        start_date=start_date,
        end_date=end_date,
        observations=0,
        missing_observations=expected_observations,
        sufficient=False,
        price_basis=price_basis,
        reason=reason,
    )


def _resolve_price_basis(
    data: HistoricalMarketData,
    requested: PriceBasis | None,
) -> PriceBasis:
    basis = (
        data.provenance.price_basis
        if requested is None
        else requested
    )
    _validate_price_basis(basis)
    return basis


def _validate_price_basis(basis: PriceBasis) -> None:
    if basis not in {"adjusted", "unadjusted"}:
        raise MarketDataError(
            "invalid_data",
            f"Unsupported price basis: {basis!r}.",
        )


def _unresolved_volume(
    lookback_sessions: int,
    reason: str,
) -> EventVolumeResult:
    return EventVolumeResult(
        session_date=None,
        session_volume=None,
        baseline_average=None,
        multiple=None,
        baseline_start_date=None,
        baseline_end_date=None,
        baseline_lookback_sessions=lookback_sessions,
        baseline_observations=0,
        missing_observations=lookback_sessions,
        sufficient=False,
        reason=reason,
    )


def _unique_warnings(
    warnings_found: Sequence[MarketDataWarning],
) -> list[MarketDataWarning]:
    unique: list[MarketDataWarning] = []
    seen: set[tuple[str, str]] = set()
    for warning in warnings_found:
        key = (warning.code, warning.message)
        if key not in seen:
            seen.add(key)
            unique.append(warning)
    return unique
