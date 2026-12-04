"""Validated, UI-independent construction and execution of workflow runs."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Sequence

from config import NewsProviderName, WorkflowConfig, WorkflowModules
from graph import WorkflowServices, run_workflow
from ingestion.document import IngestedDocument
from ingestion.report_io import SUPPORTED_TEXT_TYPES
from models.investment_outlook import OutlookScoringConfig
from models.market import PriceBasis
from models.news import NewsCategory
from state import WorkflowInput, WorkflowResult


MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_TOTAL_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_UPLOAD_COUNT = 10
DOCUMENT_TYPES = (
    "annual_report",
    "quarterly_report",
    "investor_presentation",
    "earnings_call_transcript",
)


@dataclass(frozen=True)
class UploadedReport:
    """One user-provided document and optional metadata; no parser is duplicated."""

    filename: str
    content: bytes
    document_type: Literal[
        "annual_report",
        "quarterly_report",
        "investor_presentation",
        "earnings_call_transcript",
    ] | None = None
    reporting_period: str | None = None
    financial_year: str | None = None
    description: str | None = None

    def __post_init__(self) -> None:
        filename = _safe_filename(self.filename)
        if not filename:
            raise ValueError("Uploaded document must have a filename.")
        if Path(filename).suffix.casefold() not in SUPPORTED_TEXT_TYPES:
            raise ValueError(
                f"Unsupported file format for '{filename}'. "
                "Upload PDF, TXT, Markdown, XLSX, CSV, DOCX, or HTML."
            )
        if not isinstance(self.content, bytes):
            raise ValueError("Uploaded document content must be bytes.")
        if len(self.content) > MAX_UPLOAD_BYTES:
            raise ValueError(
                f"'{filename}' exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit."
            )
        if self.document_type not in (None, *DOCUMENT_TYPES):
            raise ValueError("Unsupported document type.")
        object.__setattr__(self, "filename", filename)
        for field_name in ("reporting_period", "financial_year", "description"):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(self, field_name, value.strip() or None)


@dataclass(frozen=True)
class AnalysisRequest:
    """Complete input to one isolated workflow execution."""

    company_name: str
    reports: tuple[UploadedReport, ...] = ()
    aliases: tuple[str, ...] = ()
    ticker: str | None = None
    exchange: str | None = None
    country: str | None = None
    country_code: str | None = None
    industry: str | None = None
    competitors: tuple[str, ...] = ()
    modules: WorkflowModules = field(
        default_factory=lambda: WorkflowModules(
            ingestion=False,
            financial=False,
            qualitative=False,
            market=False,
            news=False,
            synthesis=True,
            investment_outlook=True,
        )
    )
    local_llm_enabled: bool = True
    news_providers: tuple[NewsProviderName, ...] = ("gnews", "finnhub")
    news_categories: tuple[NewsCategory, ...] = (
        "company",
        "industry",
        "macroeconomic",
    )
    news_start_date: date | None = None
    news_end_date: date | None = None
    market_start_date: date | None = None
    market_end_date: date | None = None
    market_benchmark: str | None = None
    market_price_basis: PriceBasis = "adjusted"
    market_event_date: date | None = None
    market_event_type: str | None = None
    market_event_source: str | None = None
    market_event_source_reference: str | None = None
    news_limit: int = 10
    news_analysis_max_articles: int = 20
    market_data_timeout_seconds: float = 10.0
    analysis_date: date = field(default_factory=date.today)

    def validate(self) -> None:
        if not self.company_name.strip():
            raise ValueError("Enter a company name.")
        if len(self.reports) > MAX_UPLOAD_COUNT:
            raise ValueError(f"Upload no more than {MAX_UPLOAD_COUNT} documents.")
        total_size = sum(len(report.content) for report in self.reports)
        if total_size > MAX_TOTAL_UPLOAD_BYTES:
            raise ValueError(
                f"Combined upload size exceeds "
                f"{MAX_TOTAL_UPLOAD_BYTES // (1024 * 1024)} MB."
            )
        if (self.modules.ingestion or self.modules.financial or self.modules.qualitative) and not self.reports:
            raise ValueError("Upload at least one report for document analysis.")
        if self.modules.market:
            if not self.ticker:
                raise ValueError("A ticker is required when market analysis is enabled.")
            if self.market_start_date is None or self.market_end_date is None:
                raise ValueError("Choose both market date-range boundaries.")
            if self.market_start_date > self.market_end_date:
                raise ValueError("Market end date must be on or after start date.")
            if (
                self.exchange not in {"NSE", "BSE"}
                and not self.ticker.upper().endswith((".NS", ".BO"))
            ):
                raise ValueError("Select NSE or BSE for an unsuffixed ticker.")
            if self.market_event_date and (
                not self.market_event_type or not self.market_event_source
            ):
                raise ValueError(
                    "Provide an event type and source for event-window analysis."
                )
        if self.modules.news:
            if not self.news_providers:
                raise ValueError("Select at least one news provider.")
            if not self.news_categories:
                raise ValueError("Select at least one news category.")
            if (
                self.news_start_date is not None
                and self.news_end_date is not None
                and self.news_start_date > self.news_end_date
            ):
                raise ValueError("News end date must be on or after start date.")
        if self.modules.investment_outlook and not self.modules.synthesis:
            raise ValueError("Investment outlook requires cross-source synthesis.")
        if not self.reports and not self.ticker and not (
            self.modules.news and self.news_providers
        ):
            raise ValueError("Provide documents, a ticker, or enabled news providers.")


def build_workflow_input(
    request: AnalysisRequest,
    report_paths: Sequence[Path],
) -> WorkflowInput:
    """Map UI-independent request values to the existing workflow input model."""
    request.validate()
    report_periods = {
        report.reporting_period
        for report in request.reports
        if report.reporting_period
    }
    reporting_period = (
        next(iter(report_periods))
        if len(report_periods) == 1
        else None
    )
    news_start = (
        datetime.combine(request.news_start_date, time.min, timezone.utc)
        if request.news_start_date
        else None
    )
    news_end = (
        datetime.combine(request.news_end_date, time.max, timezone.utc)
        if request.news_end_date
        else None
    )
    workflow_config = WorkflowConfig(
        modules=request.modules,
        local_llm_enabled=request.local_llm_enabled,
        news_providers=request.news_providers,
        news_categories=request.news_categories,
        news_limit=request.news_limit,
        news_analysis_max_articles=request.news_analysis_max_articles,
        market_data_timeout_seconds=request.market_data_timeout_seconds,
        market_price_basis=request.market_price_basis,
        outlook_scoring=OutlookScoringConfig(),
    )
    return WorkflowInput(
        company_name=request.company_name.strip(),
        aliases=request.aliases,
        ticker=request.ticker,
        exchange=request.exchange,
        country=request.country,
        country_code=request.country_code,
        market=request.country,
        industry=request.industry,
        report_paths=tuple(report_paths),
        reporting_period=reporting_period,
        analysis_date=request.analysis_date,
        market_start_date=(
            request.market_start_date if request.modules.market else None
        ),
        market_end_date=(
            request.market_end_date + timedelta(days=1)
            if request.modules.market and request.market_end_date
            else None
        ),
        market_benchmark=(
            request.market_benchmark if request.modules.market else None
        ),
        market_event_date=(
            request.market_event_date if request.modules.market else None
        ),
        market_event_type=(
            request.market_event_type if request.modules.market else None
        ),
        market_event_source=(
            request.market_event_source if request.modules.market else None
        ),
        market_event_source_reference=(
            request.market_event_source_reference
            if request.modules.market
            else None
        ),
        news_published_from=news_start,
        news_published_to=news_end,
        competitors=request.competitors,
        config=workflow_config,
    )


def run_analysis(
    request: AnalysisRequest,
    *,
    services: WorkflowServices | None = None,
) -> WorkflowResult:
    """Materialize uploads temporarily and call the existing workflow once."""
    request.validate()
    runtime = services or WorkflowServices()
    with TemporaryDirectory(prefix="aixfinance-") as directory:
        temporary_root = Path(directory)
        report_paths: list[Path] = []
        metadata_by_path: dict[Path, UploadedReport] = {}
        for index, report in enumerate(request.reports):
            path = temporary_root / f"{index:02d}-{report.filename}"
            path.write_bytes(report.content)
            report_paths.append(path)
            metadata_by_path[path.resolve()] = report

        workflow_input = build_workflow_input(request, report_paths)
        if metadata_by_path:
            base_ingest = runtime.ingest_document

            def ingest_with_metadata(path: str | Path) -> IngestedDocument:
                document = base_ingest(path)
                metadata = metadata_by_path[Path(path).resolve()]
                return replace(
                    document,
                    original_filename=metadata.filename,
                    document_type=metadata.document_type or document.document_type,
                    reporting_period=(
                        metadata.reporting_period or document.reporting_period
                    ),
                    financial_year=metadata.financial_year,
                    description=metadata.description,
                )

            runtime = replace(runtime, ingest_document=ingest_with_metadata)
        return run_workflow(workflow_input, runtime)


def _safe_filename(filename: str) -> str:
    normalized = filename.replace("\\", "/").split("/")[-1].strip()
    return normalized if normalized not in {"", ".", ".."} else ""
