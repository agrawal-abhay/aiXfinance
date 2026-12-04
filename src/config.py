"""Secret-free configuration for the local intelligence workflow."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from agents.finnhub_provider import FinnhubConfig
from agents.gnews_provider import GNewsConfig
from models.investment_outlook import OutlookScoringConfig
from models.market import PriceBasis
from models.news import NewsCategory


NewsProviderName = Literal["gnews", "finnhub"]


@dataclass(frozen=True)
class WorkflowModules:
    """Stages that a caller intentionally enables for a workflow run."""

    ingestion: bool = True
    financial: bool = True
    qualitative: bool = True
    market: bool = True
    news: bool = True
    synthesis: bool = True
    investment_outlook: bool = True


@dataclass(frozen=True)
class WorkflowConfig:
    """Workflow options contain credential references, never credential values."""

    modules: WorkflowModules = field(default_factory=WorkflowModules)
    local_llm_enabled: bool = True
    news_providers: tuple[NewsProviderName, ...] = ("gnews", "finnhub")
    news_categories: tuple[NewsCategory, ...] = (
        "company",
        "industry",
        "macroeconomic",
    )
    gnews: GNewsConfig = field(default_factory=GNewsConfig)
    finnhub: FinnhubConfig = field(default_factory=FinnhubConfig)
    news_lookback_days: int = 30
    news_limit: int = 10
    news_language: str | None = "en"
    news_analysis_max_articles: int = 20
    market_data_timeout_seconds: float = 10.0
    market_price_basis: PriceBasis = "adjusted"
    market_volatility_min_observations: int = 20
    synthesis_market_news_max_days: int = 5
    outlook_scoring: OutlookScoringConfig = field(
        default_factory=OutlookScoringConfig
    )

    def __post_init__(self) -> None:
        if len(set(self.news_providers)) != len(self.news_providers):
            raise ValueError("news_providers must not contain duplicates.")
        if not self.news_categories:
            raise ValueError("At least one news category must be enabled.")
        if len(set(self.news_categories)) != len(self.news_categories):
            raise ValueError("news_categories must not contain duplicates.")
        if not set(self.news_categories) <= {
            "company",
            "industry",
            "macroeconomic",
        }:
            raise ValueError("news_categories contains an unsupported category.")
        if self.news_lookback_days < 1:
            raise ValueError("news_lookback_days must be positive.")
        if not 1 <= self.news_limit <= 100:
            raise ValueError("news_limit must be between 1 and 100.")
        if self.news_language is not None and (
            len(self.news_language) != 2 or not self.news_language.isalpha()
        ):
            raise ValueError("news_language must be a two-letter code or None.")
        if self.news_analysis_max_articles < 1:
            raise ValueError("news_analysis_max_articles must be positive.")
        if (
            not math.isfinite(self.market_data_timeout_seconds)
            or self.market_data_timeout_seconds <= 0
        ):
            raise ValueError("market_data_timeout_seconds must be finite and positive.")
        if self.market_volatility_min_observations < 2:
            raise ValueError("market_volatility_min_observations must be at least two.")
        if self.synthesis_market_news_max_days < 0:
            raise ValueError("synthesis_market_news_max_days must not be negative.")
