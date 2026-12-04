"""Streamlit pages; workflow and report logic live in separate modules."""
from __future__ import annotations

from datetime import date, timedelta
import hashlib
import re
from typing import Sequence

import pandas as pd
import streamlit as st

from models.news import NewsArticle
from reports.report_generator import generate_json_export, generate_pdf_report
from state import WorkflowResult
from ui.integration import (
    AnalysisRequest,
    MAX_UPLOAD_BYTES,
    MAX_TOTAL_UPLOAD_BYTES,
    MAX_UPLOAD_COUNT,
    UploadedReport,
    run_analysis,
)
from ui.presentation import (
    benchmark_comparison_rows,
    calculated_metric_rows,
    financial_chart_series,
    financial_observation_rows,
    market_price_rows,
    market_return_rows,
    normalized_observation_rows,
    outlook_dimension_rows,
    stage_rows,
)
from config import NewsProviderName, WorkflowModules


_NEWS_CATEGORY_LABELS = {
    "company": "Company",
    "industry": "Industry",
    "macroeconomic": "Macroeconomic",
}
_RELEVANCE_VALUES = ("high", "medium", "low", "uncertain")
_DOCUMENT_TYPE_LABELS = {
    "Auto-detect": None,
    "Annual report": "annual_report",
    "Quarterly report": "quarterly_report",
    "Investor presentation": "investor_presentation",
    "Earnings call transcript": "earnings_call_transcript",
}
_DIMENSION_LABELS = {
    "financial_health": "Financial health",
    "growth": "Growth",
    "profitability": "Profitability",
    "management": "Management and business outlook",
    "market_performance": "Market performance",
    "external_environment": "External environment and news risk",
}


def render_dashboard() -> None:
    st.title("Investment Dashboard")
    result = _selected_result()
    if result is None:
        st.info("No analysis is available in this session. Start from Run Analysis.")
        return

    _render_run_status(result)
    outlook = result.investment_outlook
    st.subheader(result.company.name)
    if outlook is None:
        st.warning(
            "The workflow did not produce an investment outlook. "
            "Review stage status and partial results below."
        )
    else:
        score = (
            f"{outlook.overall_score:.2f} / 100"
            if outlook.overall_score is not None
            else "Unavailable"
        )
        metrics = st.columns(4)
        metrics[0].metric("Overall outlook", outlook.classification.replace("_", " ").title())
        metrics[1].metric("Evidence score", score)
        metrics[2].metric("Confidence", f"{outlook.confidence:.0%}")
        metrics[3].metric("Evidence coverage", f"{outlook.coverage:.0%}")
        st.caption(
            f"Analysis date: {outlook.analysis_date.isoformat()} · "
            f"Reporting period: {result.reporting_period or 'Not specified'} · "
            f"Run: {result.run_id}"
        )
        st.write(outlook.summary)
        st.caption(
            "The score is an evidence assessment, not a return probability, "
            "forecast, valuation, or investment recommendation."
        )
        _render_dimensions(result)
        _render_outlook_arguments(outlook)
        _render_key_findings(result)
        _render_missing_information(result)

    st.subheader("Workflow stages")
    _render_stages(result)


def render_run_analysis() -> None:
    st.title("Run Analysis")
    st.write(
        "Upload reports and select the intelligence modules to execute. "
        "Analysis runs locally through the existing workflow."
    )
    st.info(
        "News providers read credentials from GNEWS_API_KEY and FINNHUB_API_KEY "
        "in the process environment. The application does not collect or store keys."
    )

    files = st.file_uploader(
        "Reports and supporting documents",
        type=["pdf", "txt", "md", "markdown", "xlsx", "csv", "docx", "html", "htm"],
        accept_multiple_files=True,
        help="PDF, TXT, Markdown, Excel, CSV, Word, or HTML; maximum 25 MB per file.",
    )
    report_metadata: list[dict[str, str | None]] = []
    for index, file in enumerate(files or ()):
        file_key = hashlib.sha256(f"{index}:{file.name}".encode("utf-8")).hexdigest()[:12]
        with st.expander(f"{file.name} · {file.size / (1024 * 1024):.1f} MB"):
            type_label = st.selectbox(
                "Document type",
                tuple(_DOCUMENT_TYPE_LABELS),
                key=f"doc_type_{file_key}",
            )
            reporting_period = st.text_input(
                "Reporting period",
                key=f"doc_period_{file_key}",
                placeholder="e.g. Q2 FY2026",
            )
            financial_year = st.text_input(
                "Financial year",
                key=f"doc_year_{file_key}",
                placeholder="e.g. FY2026",
            )
            description = st.text_input(
                "Document description",
                key=f"doc_description_{file_key}",
                placeholder="Optional context",
            )
        report_metadata.append(
            {
                "document_type": _DOCUMENT_TYPE_LABELS[type_label],
                "reporting_period": reporting_period.strip() or None,
                "financial_year": financial_year.strip() or None,
                "description": description.strip() or None,
            }
        )

    with st.expander("Company information", expanded=True):
        company_name = st.text_input("Company name", key="analysis_company")
        aliases = _comma_values(
            st.text_input("Company aliases", key="analysis_aliases")
        )
        ticker = st.text_input("Ticker / symbol", key="analysis_ticker").strip() or None
        exchange_label = st.selectbox(
            "Exchange",
            ("Auto from ticker suffix", "NSE", "BSE"),
            key="analysis_exchange",
        )
        exchange = None if exchange_label.startswith("Auto") else exchange_label
        country = st.text_input("Country / market", value="India", key="analysis_country")
        country_code = st.text_input("Country code", value="IN", key="analysis_country_code")
        industry = st.text_input("Industry", key="analysis_industry").strip() or None
        competitors = _comma_values(
            st.text_input("Competitors (optional)", key="analysis_competitors")
        )

    has_reports = bool(files)
    st.subheader("Intelligence modules")
    module_cols = st.columns(3)
    ingestion_enabled = module_cols[0].checkbox(
        "Ingest documents",
        value=has_reports,
        disabled=not has_reports,
        key="module_ingestion",
    )
    financial_enabled = module_cols[1].checkbox(
        "Financial extraction and analysis",
        value=has_reports,
        disabled=not has_reports,
        key="module_financial",
    )
    qualitative_enabled = module_cols[2].checkbox(
        "Qualitative analysis",
        value=has_reports,
        disabled=not has_reports,
        key="module_qualitative",
    )
    market_enabled = module_cols[0].checkbox(
        "Market intelligence",
        value=False,
        key="module_market",
    )
    news_enabled = module_cols[1].checkbox(
        "News intelligence",
        value=False,
        key="module_news",
    )
    synthesis_enabled = module_cols[2].checkbox(
        "Cross-source synthesis",
        value=True,
        key="module_synthesis",
    )
    outlook_enabled = module_cols[0].checkbox(
        "Investment outlook",
        value=True,
        key="module_outlook",
    )
    local_llm_enabled = module_cols[1].checkbox(
        "Use local Ollama analysis",
        value=True,
        key="module_local_llm",
    )

    market_start = market_end = None
    market_benchmark = None
    market_price_basis = "adjusted"
    market_event_date = None
    market_event_type = market_event_source = market_event_reference = None
    if market_enabled:
        with st.expander("Market configuration", expanded=True):
            ticker = st.text_input(
                "Market ticker",
                value=ticker or "",
                key="market_ticker",
            ).strip() or None
            market_start, market_end = st.date_input(
                "Historical market date range (inclusive)",
                value=(date.today() - timedelta(days=365), date.today()),
                key="market_date_range",
            )
            market_benchmark = st.selectbox(
                "Benchmark",
                ("None", "NIFTY 50", "NIFTY BANK"),
                key="market_benchmark",
            )
            if market_benchmark == "None":
                market_benchmark = None
            market_price_basis = st.selectbox(
                "Price basis",
                ("adjusted", "unadjusted"),
                key="market_price_basis",
            )
            include_event = st.checkbox(
                "Analyze a supplied event date",
                value=False,
                key="market_event_enabled",
                help="Event windows are temporal associations, not proof of causation.",
            )
            if include_event:
                market_event_date = st.date_input(
                    "Event date",
                    value=date.today(),
                    key="market_event_date",
                )
                market_event_type = st.selectbox(
                    "Event type",
                    ("quarterly_results", "annual_results", "other"),
                    key="market_event_type",
                )
                market_event_source = st.text_input(
                    "Event source / filing name",
                    key="market_event_source",
                ).strip() or None
                market_event_reference = st.text_input(
                    "Event source URL or reference (optional)",
                    key="market_event_reference",
                ).strip() or None

    news_start = news_end = None
    news_providers: tuple[NewsProviderName, ...] = ("gnews", "finnhub")
    news_categories = ("company", "industry", "macroeconomic")
    news_limit = 10
    news_analysis_max_articles = 20
    if news_enabled:
        with st.expander("News configuration", expanded=True):
            news_start, news_end = st.date_input(
                "News publication date range",
                value=(date.today() - timedelta(days=30), date.today()),
                key="news_date_range",
            )
            news_providers = tuple(
                st.multiselect(
                    "Providers",
                    options=("gnews", "finnhub"),
                    default=("gnews", "finnhub"),
                    key="news_providers",
                )
            )
            news_categories = tuple(
                st.multiselect(
                    "Categories to search",
                    options=("company", "industry", "macroeconomic"),
                    default=("company", "industry", "macroeconomic"),
                    format_func=lambda value: _NEWS_CATEGORY_LABELS[value],
                    key="news_categories",
                )
            )
            news_limit = st.slider(
                "Maximum results per provider query",
                min_value=1,
                max_value=100,
                value=10,
                key="news_limit",
            )
            news_analysis_max_articles = st.slider(
                "Maximum articles for local analysis",
                min_value=1,
                max_value=100,
                value=20,
                key="news_analysis_limit",
            )

    if st.button("Run analysis", type="primary", key="run_analysis"):
        if st.session_state.get("_workflow_running", False):
            st.warning("An analysis is already running in this session.")
            return
        try:
            uploaded_files = tuple(files or ())
            if len(uploaded_files) > MAX_UPLOAD_COUNT:
                raise ValueError(
                    f"Upload no more than {MAX_UPLOAD_COUNT} documents."
                )
            if any(file.size > MAX_UPLOAD_BYTES for file in uploaded_files):
                raise ValueError(
                    f"A document exceeds the "
                    f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit."
                )
            if sum(file.size for file in uploaded_files) > MAX_TOTAL_UPLOAD_BYTES:
                raise ValueError(
                    f"Combined upload size exceeds "
                    f"{MAX_TOTAL_UPLOAD_BYTES // (1024 * 1024)} MB."
                )
            reports = tuple(
                UploadedReport(
                    filename=file.name,
                    content=file.getvalue(),
                    **report_metadata[index],
                )
                for index, file in enumerate(uploaded_files)
            )
            request = AnalysisRequest(
                company_name=company_name,
                reports=reports,
                aliases=aliases,
                ticker=ticker,
                exchange=exchange,
                country=country.strip() or None,
                country_code=country_code.strip() or None,
                industry=industry,
                competitors=competitors,
                modules=WorkflowModules(
                    ingestion=ingestion_enabled,
                    financial=financial_enabled,
                    qualitative=qualitative_enabled,
                    market=market_enabled,
                    news=news_enabled,
                    synthesis=synthesis_enabled,
                    investment_outlook=outlook_enabled,
                ),
                local_llm_enabled=local_llm_enabled,
                news_providers=news_providers,
                news_categories=news_categories,
                news_limit=news_limit,
                news_analysis_max_articles=news_analysis_max_articles,
                news_start_date=news_start,
                news_end_date=news_end,
                market_start_date=market_start,
                market_end_date=market_end,
                market_benchmark=market_benchmark,
                market_price_basis=market_price_basis,
                market_event_date=market_event_date,
                market_event_type=market_event_type,
                market_event_source=market_event_source,
                market_event_source_reference=market_event_reference,
            )
            request.validate()
        except (ValueError, TypeError) as exc:
            st.error(str(exc))
            return

        st.session_state["_workflow_running"] = True
        try:
            with st.spinner(
                "Running the configured workflow. Local model and provider stages "
                "may take several minutes; stage progress is shown when the run returns."
            ):
                result = run_analysis(request)
            _store_result(result)
            st.success(
                f"Run {result.run_id[:8]} finished with status "
                f"{result.status.replace('_', ' ')}."
            )
            _render_stages(result)
        except Exception as exc:
            st.error("Analysis could not be completed. Review inputs and local configuration.")
            with st.expander("Technical diagnostic"):
                st.code(type(exc).__name__)
        finally:
            st.session_state["_workflow_running"] = False


def render_financial_analysis() -> None:
    st.title("Financial Analysis")
    result = _selected_result()
    if result is None:
        _no_result()
        return

    for heading, rows in (
        ("Extracted observations", financial_observation_rows(result)),
        ("Normalized observations", normalized_observation_rows(result)),
        ("Calculated metrics", calculated_metric_rows(result)),
    ):
        st.subheader(heading)
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        else:
            st.info(f"No {heading.lower()} are available in this run.")

    metrics = sorted(
        {
            item.original.metric_name
            for analysis in result.financial_normalizations
            for item in analysis.observations
            if item.normalized_value is not None
        }
    )
    st.subheader("Period trends")
    choices = [
        (metric, series)
        for metric in metrics
        for series in financial_chart_series(result, metric)
    ]
    if not choices:
        st.info(
            "No metric has at least two valid, comparable periods with matching "
            "unit, currency, scope, and period basis."
        )
    else:
        selection = st.selectbox(
            "Comparable metric series",
            range(len(choices)),
            format_func=lambda index: (
                f"{choices[index][0]} · {choices[index][1].label}"
            ),
        )
        chart_rows = choices[selection][1].rows
        chart = pd.DataFrame(chart_rows).set_index("Period")
        st.line_chart(chart, y="Value")
        st.caption("Trend values come from validated normalized observations; no missing periods are interpolated.")

    normalization_issues = [
        {
            "Reference": issue.reference_id,
            "Status": issue.status,
            "Issue": issue.message,
        }
        for normalization in result.financial_normalizations
        for issue in normalization.issues
    ]
    if normalization_issues:
        st.subheader("Validation and conflict warnings")
        st.dataframe(pd.DataFrame(normalization_issues), hide_index=True, use_container_width=True)


def render_market_intelligence() -> None:
    st.title("Market Intelligence")
    result = _selected_result()
    if result is None:
        _no_result()
        return
    if not result.market_data:
        st.info("This run contains no stock-market price history.")
    for data in result.market_data:
        st.subheader(
            f"{data.instrument.company_name or result.company.name} "
            f"({data.instrument.ticker})"
        )
        rows = market_price_rows(data)
        valid = [item for item in rows if item["Price"] is not None]
        if len(valid) >= 2:
            price_frame = pd.DataFrame(valid).set_index("Date")
            st.line_chart(price_frame, y="Price")
        elif valid:
            st.info("Only one valid price observation is available; no trend chart is shown.")
        else:
            st.warning("No valid price observations are available for this series.")
        st.caption(
            f"Price basis: {data.provenance.price_basis} · "
            f"Provider: {data.provenance.provider} · "
            f"Currency: {data.provenance.currency or 'Not supplied'}"
        )

        returns = market_return_rows(data)
        if returns:
            st.subheader("Daily returns")
            st.dataframe(pd.DataFrame(returns), hide_index=True, use_container_width=True)

        volumes = [
            {"Date": item["Date"], "Volume": item["Volume"]}
            for item in rows
            if item["Volume"] is not None
        ]
        if len(volumes) >= 2:
            st.subheader("Observed volume")
            st.bar_chart(pd.DataFrame(volumes).set_index("Date"), y="Volume")

    if result.benchmark_data is not None and result.market_data:
        st.subheader("Benchmark comparison")
        comparison = benchmark_comparison_rows(
            result.market_data[0],
            result.benchmark_data,
        )
        if len(comparison) >= 2:
            st.line_chart(pd.DataFrame(comparison).set_index("Date"))
            st.caption(
                "Both instruments are indexed to 100 at their first common valid date. "
                "This is a relative price comparison, not currency normalization."
            )
        else:
            st.warning("No overlapping valid dates are available for this comparison.")
    elif result.market_data:
        st.info("No benchmark was selected for this run.")

    if result.market_metrics:
        st.subheader("Market metrics")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Instrument": item.instrument.ticker,
                        "Metric": item.metric.metric_name,
                        "Value": item.metric.value,
                        "Unit": item.metric.unit,
                        "Window": (
                            f"{item.metric.start_date or 'Unavailable'} to "
                            f"{item.metric.end_date or 'Unavailable'}"
                        ),
                        "Sufficient": item.metric.sufficient,
                        "Reason": item.metric.reason,
                        "Price basis": item.metric.price_basis,
                    }
                    for item in result.market_metrics
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("No market metrics were available.")

    st.subheader("Event-window analysis")
    if result.market_event_analyses:
        for analysis in result.market_event_analyses:
            st.markdown(
                f"**{analysis.event.event_type.replace('_', ' ').title()}** · "
                f"{analysis.event.event_date.isoformat()} · "
                f"Alignment: {analysis.alignment.replace('_', ' ')}"
            )
            st.caption(
                "Temporal association only; this analysis does not establish that "
                "an event or news article caused a price movement."
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Window": window.sessions,
                            "Stock return (%)": window.stock_return.value,
                            "Benchmark": (
                                window.benchmark_return.value
                                if window.benchmark_return
                                else None
                            ),
                            "Excess return (%)": (
                                window.excess_return.value
                                if window.excess_return
                                else None
                            ),
                            "Sufficient": window.stock_return.sufficient,
                        }
                        for window in analysis.event_windows
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )
            st.write(
                {
                    "Reaction session": analysis.reaction_session_date,
                    "Volume multiple": analysis.reaction_session_volume.multiple,
                    "Volatility change (percentage points)": (
                        analysis.volatility_change.change_percentage_points
                    ),
                    "Post-event max drawdown (%)": (
                        analysis.post_event_max_drawdown.value
                    ),
                }
            )
            _render_strings("Event analysis warnings", [item.message for item in analysis.warnings])
    else:
        st.info("No explicitly supplied event date was analyzed.")


def render_news_intelligence() -> None:
    st.title("News Intelligence")
    result = _selected_result()
    if result is None:
        _no_result()
        return
    search = result.news_search_result
    if search is None:
        st.info("News collection was not run.")
        return
    categories = st.multiselect(
        "Category",
        options=("company", "industry", "macroeconomic"),
        default=("company", "industry", "macroeconomic"),
        format_func=lambda value: _NEWS_CATEGORY_LABELS[value],
        key="news_display_categories",
    )
    relevance = st.multiselect(
        "Relevance",
        options=_RELEVANCE_VALUES,
        default=_RELEVANCE_VALUES,
        key="news_display_relevance",
    )
    assessments = (
        {
            item.article_id: item
            for item in result.news_analysis_result.assessments
        }
        if result.news_analysis_result
        else {}
    )
    articles = [
        article
        for article in search.articles
        if article.category in categories
        and (assessments.get(article.article_id).relevance if article.article_id in assessments else article.relevance) in relevance
    ]
    if not articles:
        st.info("No articles match the selected category and relevance filters.")
    else:
        for category in ("company", "industry", "macroeconomic"):
            selected = [article for article in articles if article.category == category]
            if not selected:
                continue
            st.subheader(_NEWS_CATEGORY_LABELS[category])
            for article in selected:
                _render_article(article, assessments.get(article.article_id))

    if search.duplicates:
        with st.expander("Duplicate assessments"):
            for item in search.duplicates:
                st.write(
                    f"{item.status.replace('_', ' ').title()}: "
                    f"{', '.join(item.article_ids)} — {item.rationale}"
                )
    associations = (
        result.synthesis_result.market_news_associations
        if result.synthesis_result
        else ()
    )
    if associations:
        article_by_id = {item.article_id: item for item in search.articles}
        st.subheader("Temporal associations with market events")
        st.caption(
            "These are entity/time associations only; matching dates do not "
            "establish that an article caused a market movement."
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Article": (
                            article_by_id[item.article_id].title
                            if item.article_id in article_by_id
                            else item.article_id
                        ),
                        "Ticker": item.event_ticker,
                        "Event date": item.event_date.isoformat(),
                        "Published": (
                            item.publication_date.isoformat()
                            if item.publication_date
                            else None
                        ),
                        "Day offset": item.day_offset,
                        "Match basis": ", ".join(item.match_basis),
                        "Causation established": item.causal_relationship_established,
                    }
                    for item in associations
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
    if search.errors:
        st.subheader("Provider failures")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Provider": item.provider,
                        "Category": item.category,
                        "Code": item.code,
                        "Message": item.message,
                    }
                    for item in search.errors
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
    _render_strings("News collection warnings", list(search.warnings))
    if result.news_analysis_result:
        _render_strings("News analysis warnings", list(result.news_analysis_result.warnings))


def render_research_evidence() -> None:
    st.title("Research & Evidence")
    result = _selected_result()
    if result is None:
        _no_result()
        return
    synthesis = result.synthesis_result
    if synthesis is None:
        st.info("Cross-source synthesis is unavailable for this run.")
        return

    tabs = st.tabs(
        ["Agreements", "Contradictions", "Complementary", "Unresolved / other"]
    )
    findings = (
        synthesis.agreements,
        synthesis.contradictions,
        synthesis.complementary_observations,
        tuple(
            item
            for item in synthesis.findings
            if item.relationship not in {"agreement", "contradiction", "complementary"}
        ),
    )
    for tab, selected in zip(tabs, findings):
        with tab:
            if not selected:
                st.info("No findings of this type were produced.")
            for finding in selected:
                _render_finding(finding, result)

    st.subheader("Investment outlook risks and opportunities")
    outlook = result.investment_outlook
    if outlook and outlook.risks_and_opportunities:
        references = {item.reference_id: item for item in result.source_references}
        for item in outlook.risks_and_opportunities:
            label = "Model interpretation" if item.is_interpretation else (
                item.claim_type or "Reported item"
            )
            with st.expander(f"{item.kind.title()} · {label} · {item.category}"):
                st.write(item.description)
                st.caption(
                    f"Materiality: {item.materiality} · "
                    f"Validation: {item.validation_status} · "
                    f"Confidence: {_percent(item.confidence)}"
                )
                if item.uncertainty:
                    st.warning(item.uncertainty)
                _render_reference_citations(
                    tuple(
                        (reference_id, "supporting", None)
                        for citation in item.citations
                        for reference_id in (citation.reference_id,)
                    ),
                    references,
                )
    else:
        st.info("No cited risks or opportunities are available.")

    st.subheader("Source evidence")
    if result.source_references:
        for reference in result.source_references:
            location = _source_location(reference.source_location)
            label = " · ".join(
                item
                for item in (
                    reference.reference_id,
                    reference.engine.title(),
                    reference.source_document_name or reference.publisher or reference.provider,
                    location,
                )
                if item
            )
            with st.expander(label):
                st.write(reference.description)
                st.markdown(f"> {reference.evidence_text}")
                st.caption(
                    f"Validation: {reference.validation_status} · "
                    f"Period: {reference.period or 'Not supplied'} · "
                    f"Scope: {reference.scope or 'Not supplied'}"
                )
                if _safe_external_url(reference.url):
                    st.link_button("Open source", reference.url)
    else:
        st.info("No synthesis evidence references are available.")

    st.subheader("Original qualitative claims")
    qualitative = [
        item
        for analysis in result.qualitative_analyses
        for item in analysis.observations
    ]
    if qualitative:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Claim": item.claim,
                        "Type": item.claim_type,
                        "Evidence quote": item.evidence_quote,
                        "Document": item.document_id,
                        "Location": _source_location(item.source_location),
                        "Validation": item.validation_status,
                    }
                    for item in qualitative
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("No qualitative claims are available.")


def render_reports() -> None:
    st.title("Reports and Exports")
    result = _selected_result()
    if result is None:
        _no_result()
        return
    st.caption(
        f"{result.company.name} · {result.analysis_date.isoformat()} · "
        f"Run {result.run_id}"
    )

    try:
        json_bytes = generate_json_export(result)
        st.download_button(
            "Download complete workflow JSON",
            data=json_bytes,
            file_name=f"{_safe_stem(result.company.name)}-{result.run_id[:8]}.json",
            mime="application/json",
            key=f"download_json_{result.run_id}",
        )
    except Exception as exc:
        st.error("JSON export could not be generated.")
        st.caption(f"Technical diagnostic: {type(exc).__name__}")

    if st.button("Generate PDF research report", key=f"generate_pdf_{result.run_id}"):
        try:
            st.session_state["pdf_export"] = (
                result.run_id,
                generate_pdf_report(result),
            )
        except Exception as exc:
            st.session_state.pop("pdf_export", None)
            st.error("PDF report generation failed.")
            st.caption(f"Technical diagnostic: {type(exc).__name__}")
    pdf_export = st.session_state.get("pdf_export")
    if pdf_export and pdf_export[0] == result.run_id:
        st.download_button(
            "Download PDF research report",
            data=pdf_export[1],
            file_name=f"{_safe_stem(result.company.name)}-{result.run_id[:8]}.pdf",
            mime="application/pdf",
            key=f"download_pdf_{result.run_id}",
        )
    st.info(
        "Exports use only the selected run. JSON includes stage outcomes, "
        "source evidence, provenance, uncertainties, and secret-redacted metadata."
    )


def _render_run_status(result: WorkflowResult) -> None:
    if result.status == "failed":
        st.error("Workflow failed to produce usable intelligence. Any partial outputs remain available.")
    elif result.status == "completed_with_warnings":
        st.warning("Workflow completed with warnings or failed/skipped stages; review the stage details.")
    else:
        st.success("All enabled workflow branches completed without reported warnings.")


def _render_dimensions(result: WorkflowResult) -> None:
    outlook = result.investment_outlook
    if outlook is None:
        return
    st.subheader("Investment dimensions")
    for row_index in range(0, len(outlook.dimensions), 3):
        columns = st.columns(3)
        for column, item in zip(columns, outlook.dimensions[row_index : row_index + 3]):
            label = _DIMENSION_LABELS.get(item.dimension, item.dimension)
            value = f"{item.score:.1f} / 100" if item.score is not None else "Unavailable"
            column.metric(label, value)
            column.caption(
                f"{item.classification.replace('_', ' ').title()} · "
                f"Confidence {item.confidence:.0%} · Coverage {item.coverage:.0%}"
            )
            if item.explanation:
                column.write(item.explanation)
            if item.score is None:
                column.info("No validated directional evidence is available for this dimension.")
    chart_rows = [
        {"Dimension": row["Dimension"], "Score": row["Score"]}
        for row in outlook_dimension_rows(result)
        if row["Score"] is not None
    ]
    if len(chart_rows) >= 2:
        st.bar_chart(pd.DataFrame(chart_rows).set_index("Dimension"), y="Score")


def _render_outlook_arguments(outlook) -> None:
    narrative = outlook.narrative
    if narrative is None:
        st.info("No optional narrative was generated; deterministic outlook results remain available.")
        return
    st.subheader("Evidence-backed arguments")
    columns = st.columns(2)
    for column, title, claims in (
        (columns[0], "Supporting", narrative.supporting_arguments),
        (columns[1], "Opposing", narrative.opposing_arguments),
    ):
        column.markdown(f"**{title}**")
        if not claims:
            column.caption("No cited arguments available.")
        for claim in claims:
            column.write(claim.statement)
            column.caption(
                "References: "
                + ", ".join(item.reference_id for item in claim.citations)
            )


def _render_key_findings(result: WorkflowResult) -> None:
    synthesis = result.synthesis_result
    if synthesis is None:
        return
    st.subheader("Key research findings")
    if not synthesis.findings:
        st.info("No cross-source findings were produced.")
        return
    for finding in synthesis.findings[:8]:
        with st.expander(
            f"{finding.relationship.title()} · {finding.title} · "
            f"{finding.materiality.title()} materiality"
        ):
            st.write(finding.description)
            st.caption(
                f"Confidence: {finding.confidence} · "
                f"Validation: {finding.validation_status}"
            )
            if finding.uncertainty:
                st.warning(finding.uncertainty)
            _render_finding_citations(finding, result)


def _render_missing_information(result: WorkflowResult) -> None:
    synthesis = result.synthesis_result
    if synthesis is None:
        return
    st.subheader("Missing information and limitations")
    if not synthesis.missing_information and not result.data_quality.limitations:
        st.info("No explicit data gaps or workflow limitations were recorded.")
        return
    for gap in synthesis.missing_information:
        st.write(
            f"**{gap.importance.title()} · {gap.title}** — {gap.description}"
        )
    _render_strings("Workflow limitations", list(result.data_quality.limitations))


def _render_stages(result: WorkflowResult) -> None:
    rows = stage_rows(result)
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    for stage in result.stages:
        if not stage.errors and not stage.warnings and not stage.skip_message:
            continue
        with st.expander(
            f"{stage.name.replace('_', ' ').title()} · "
            f"{stage.status.replace('_', ' ').title()}"
        ):
            if stage.skip_message:
                st.info(stage.skip_message)
            _render_strings("Warnings", list(stage.warnings))
            if stage.errors:
                st.error("\n".join(f"{item.code}: {item.message}" for item in stage.errors))


def _render_article(article: NewsArticle, assessment) -> None:
    st.markdown(f"**{article.title}**")
    if _safe_external_url(article.url):
        st.link_button("Open original article", article.url)
    st.caption(
        f"{article.publisher or 'Publisher not supplied'} · "
        f"Published: {article.published_at.isoformat() if article.published_at else 'Not supplied'} · "
        f"Retrieved: {article.retrieved_at.isoformat()}"
    )
    st.caption(
        f"Category: {article.category} · Relevance: "
        f"{assessment.relevance if assessment else article.relevance} · "
        f"Provider: {article.provider}"
    )
    st.caption(
        "Relevance basis: "
        + (
            assessment.relevance_reason
            if assessment
            else article.relevance_reason
        )
    )
    if article.description:
        st.write(article.description)
    if assessment is None:
        st.info("No article analysis is available; source article data is shown without interpretation.")
        return
    st.caption(
        f"Sentiment: {assessment.sentiment} · Materiality: {assessment.materiality} · "
        f"Confidence: {_percent(assessment.confidence)} · "
        f"Time sensitivity: {assessment.time_sensitivity} · "
        f"Validation: {assessment.validation_status}"
    )
    if assessment.main_topic:
        st.caption(f"Main topic: {assessment.main_topic}")
    if assessment.related_entities:
        st.caption("Related entities: " + ", ".join(assessment.related_entities))
    _render_strings("Supporting evidence", list(assessment.supporting_evidence))
    if assessment.potential_business_impact:
        st.write(f"Potential impact (interpretation): {assessment.potential_business_impact}")
        _render_strings("Supporting impact evidence", list(assessment.impact_evidence))
    if assessment.uncertainty:
        st.warning(assessment.uncertainty)
    if assessment.claims:
        with st.expander("Article claims and exact support"):
            for claim in assessment.claims:
                st.write(f"**{claim.claim_type.replace('_', ' ').title()}**: {claim.claim}")
                st.markdown(f"> {claim.evidence_quote}")
    if article.provider_attributions:
        st.caption(
            "Provider attributions: "
            + ", ".join(item.provider for item in article.provider_attributions)
        )


def _render_finding(finding, result: WorkflowResult) -> None:
    with st.expander(
        f"{finding.title} · {finding.materiality.title()} materiality"
    ):
        st.write(finding.description)
        st.caption(
            f"Relationship: {finding.relationship} · Confidence: {finding.confidence} · "
            f"Validation: {finding.validation_status}"
        )
        if finding.uncertainty:
            st.warning(finding.uncertainty)
        _render_finding_citations(finding, result)


def _render_finding_citations(finding, result: WorkflowResult) -> None:
    references = {
        item.reference_id: item for item in result.source_references
    }
    citations = (
        *((item.reference_id, "Supporting", item.quote) for item in finding.supporting_evidence),
        *((item.reference_id, "Contradicting", item.quote) for item in finding.contradicting_evidence),
        *((item.reference_id, "Contextual", item.quote) for item in finding.contextual_evidence),
    )
    _render_reference_citations(citations, references)


def _render_reference_citations(citations, references) -> None:
    if not citations:
        st.info("No linked citations are available.")
        return
    for reference_id, role, quote in citations:
        reference = references.get(reference_id)
        if reference is None:
            continue
        label = " · ".join(
            item
            for item in (
                role,
                reference.engine,
                reference.source_document_name or reference.publisher or reference.provider,
                _source_location(reference.source_location),
            )
            if item
        )
        st.markdown(f"**{label}**")
        if quote:
            st.markdown(f"> {quote}")
        else:
            st.markdown(f"> {reference.evidence_text}")
        if _safe_external_url(reference.url):
            st.link_button("Open source", reference.url)


def _render_strings(heading: str, values: Sequence[str]) -> None:
    if not values:
        return
    with st.expander(heading):
        for value in values:
            st.write(f"- {value}")


def _selected_result() -> WorkflowResult | None:
    runs = st.session_state.get("workflow_runs", {})
    if not runs:
        st.sidebar.caption("No workflow runs in this session.")
        return None
    run_ids = list(runs)
    current = st.session_state.get("current_workflow_run")
    default_index = run_ids.index(current) if current in runs else len(run_ids) - 1
    selected = st.sidebar.selectbox(
        "Current run",
        run_ids,
        index=default_index,
        format_func=lambda run_id: (
            f"{runs[run_id].company.name} · "
            f"{runs[run_id].analysis_date.isoformat()} · {run_id[:8]}"
        ),
        key="workflow_run_selector",
    )
    st.session_state["current_workflow_run"] = selected
    return runs[selected]


def _store_result(result: WorkflowResult) -> None:
    runs = dict(st.session_state.get("workflow_runs", {}))
    runs[result.run_id] = result
    while len(runs) > 5:
        runs.pop(next(iter(runs)))
    st.session_state["workflow_runs"] = runs
    st.session_state["current_workflow_run"] = result.run_id
    st.session_state["workflow_run_selector"] = result.run_id


def _no_result() -> None:
    st.info("Select a completed run or start an analysis from the Run Analysis page.")


def _comma_values(value: str) -> tuple[str, ...]:
    return tuple(
        item.strip()
        for item in value.split(",")
        if item.strip()
    )


def _safe_external_url(value: str | None) -> bool:
    return bool(value and re.match(r"^https?://", value, re.IGNORECASE))


def _source_location(location: object) -> str | None:
    if location is None:
        return None
    location_type = getattr(location, "location_type", None)
    location_value = getattr(location, "location_value", None)
    if location_type == "page":
        return f"Page {location_value}"
    if location_type == "cell":
        return str(getattr(location, "cell_reference", None) or location_value)
    worksheet = getattr(location, "worksheet", None)
    return f"{worksheet}: {location_value}" if worksheet else f"{location_type}: {location_value}"


def _percent(value: float | None) -> str:
    return f"{value:.0%}" if value is not None else "Unavailable"


def _safe_stem(value: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip()).strip("-._")
    return stem[:80] or "aixfinance-report"
