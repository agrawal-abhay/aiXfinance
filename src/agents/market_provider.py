"""Provider contract for local, replaceable historical market-data sources."""
from __future__ import annotations

from datetime import date
from typing import Protocol

from models.market import (
    HistoricalMarketData,
    MarketDataError,
    MarketInstrument,
    PriceBasis,
)


class MarketDataProvider(Protocol):
    """Fetch daily history without coupling analysis to a vendor SDK."""

    provider_name: str

    def fetch_daily_history(
        self,
        instrument: MarketInstrument,
        start_date: date,
        end_date: date,
        *,
        price_basis: PriceBasis = "adjusted",
        interval: str = "1d",
    ) -> HistoricalMarketData:
        """Fetch ``[start_date, end_date)``; end date is exclusive."""
        ...


__all__ = ["MarketDataError", "MarketDataProvider"]
