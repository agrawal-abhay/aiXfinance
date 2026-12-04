"""Streamlit pages for the independent Indian IPO research workflow."""
from __future__ import annotations

import json
import re
import tempfile
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Mapping

import pandas as pd
import streamlit as st

from ipo.models import (
    DcfAssumptions,
    IPOAmount,
    IPOCompany,
    IPODataProvenance,
    IPOFinancialSnapshot,
    IPOIssue,
    IPOPeer,
    IPOValuationConfig,
    IPOWorkflowConfig,
    IPOWorkflowInput,
    ValuationMethod,
)
from ipo.providers import (
    filter_ipo_provider_result,
    parse_official_subscription_csv,
    parse_ipo_snapshot,
    parse_subscription_snapshot,
)
from ipo.reporting import generate_ipo_json_export, generate_ipo_pdf
from ipo.workflow import run_ipo_workflow

_SESSION_RUNS = "ipo_workflow_runs"
_SELECTED_ISSUE = "ipo_selected_issue"
_METHODS: tuple[ValuationMethod, ...] = ("PE", "PB", "EV_EBITDA", "EV_SALES", "DCF")


def render_ipo_discovery() -> None:
    st.title("IPO Discovery")
    st.write(
        "Import an official exchange snapshot or review the provider status. "
        "Default NSE/BSE adapters are intentionally unavailable until a verified "
        "official feed is configured; this page does not scrape or fabricate listings."
    )
    st.warning(
        "No live exchange discovery endpoint is configured. Use an official "
        "normalized JSON snapshot or enter an issue manually under IPO Research."
    )
    exchange = st.selectbox("Snapshot exchange", ("NSE", "BSE"))
    snapshot_file = st.file_uploader(
        "Official normalized IPO snapshot (JSON)",
        type=["json"],
        key="ipo_discovery_snapshot",
    )
    source_reference = st.text_input(
        "Official snapshot source reference",
        placeholder="Exchange notice URL or source identifier",
    )
    statuses = st.multiselect(
        "IPO status",
        ("upcoming", "open", "closed", "allotment_pending", "listed", "withdrawn", "cancelled", "unknown"),
        default=("upcoming", "open", "closed", "allotment_pending"),
    )
    boards = st.multiselect("Board", ("mainboard", "sme"), default=("mainboard", "sme"))
    company_query = st.text_input("Company filter")
    if st.button("Load and filter snapshot", type="primary"):
        if snapshot_file is None:
            st.error("Choose an official snapshot JSON file first.")
        elif not source_reference.strip():
            st.error("Provide the original official source reference.")
        else:
            payload = snapshot_file.getvalue()
            try:
                root = json.loads(payload)
                if not isinstance(root, dict):
                    raise ValueError("Snapshot JSON root must be an object.")
                root["source_reference"] = source_reference.strip()
                parsed = parse_ipo_snapshot(
                    root,
                    provider="user-imported-official-snapshot",
                    exchange=exchange,  # type: ignore[arg-type]
                )
                filtered = filter_ipo_provider_result(
                    parsed,
                    _discovery_query(statuses, boards, exchange, company_query),
                )
                st.session_state["ipo_discovery_snapshot_result"] = filtered
            except (json.JSONDecodeError, ValueError, TypeError) as exc:
                st.error(f"Could not load snapshot: {exc}")

    result = st.session_state.get("ipo_discovery_snapshot_result")
    if result is None:
        return
    st.subheader("Imported records")
    st.caption(
        f"Provider: {result.provider} · Status: {result.status} · "
        f"Retrieved: {result.retrieved_at.isoformat() if result.retrieved_at else 'unknown'}"
    )
    if result.error:
        st.warning(result.error)
    if result.warnings:
        for warning in result.warnings:
            st.warning(warning)
    if not result.issues:
        st.info("No records matched the selected filters.")
        return
    rows = [
        {
            "Issue ID": item.ipo_id,
            "Company": item.company.name,
            "Exchange": item.exchange,
            "Board": item.board,
            "Status": item.status,
            "Open": item.open_date,
            "Close": item.close_date,
            "Price band": _display(item.price_band_lower, item.price_band_upper),
            "Validation": item.validation_status,
        }
        for item in result.issues
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    selected_id = st.selectbox(
        "Select an IPO to research",
        tuple(item.ipo_id for item in result.issues),
        format_func=lambda value: next(
            f"{item.company.name} — {value}"
            for item in result.issues
            if item.ipo_id == value
        ),
    )
    if st.button("Use selected IPO"):
        st.session_state[_SELECTED_ISSUE] = next(
            item for item in result.issues if item.ipo_id == selected_id
        )
        st.success("IPO selected. Open IPO Research from the sidebar to continue.")


def render_ipo_research() -> None:
    st.title("IPO Research")
    st.write(
        "Run the IPO pipeline separately from listed-company analysis. "
        "Documents are written to a temporary local directory for the run and "
        "removed afterward; no uploaded document bytes are serialized."
    )
    selected_issue = st.session_state.get(_SELECTED_ISSUE)
    if isinstance(selected_issue, IPOIssue):
        st.info(f"Discovery selection: {selected_issue.company.name} ({selected_issue.ipo_id})")

    with st.form("ipo_research_form"):
        st.subheader("Issue and company")
        company_name = st.text_input(
            "Company name",
            value=selected_issue.company.name if selected_issue else "",
        )
        company_identifier = st.text_input(
            "Company identifier (optional)",
            value=selected_issue.company.identifier or "" if selected_issue else "",
        )
        industry = st.text_input(
            "Industry (optional)",
            value=selected_issue.company.industry or "" if selected_issue else "",
        )
        business_model = st.text_input(
            "Business model / sector context (optional)",
            value=selected_issue.company.business_model or "" if selected_issue else "",
        )
        aliases_text = st.text_input(
            "Company aliases, comma-separated",
            value=", ".join(selected_issue.company.aliases) if selected_issue else "",
        )
        cols = st.columns(3)
        exchange = cols[0].selectbox(
            "Exchange",
            ("Unknown", "NSE", "BSE"),
            index=_index(("Unknown", "NSE", "BSE"), selected_issue.exchange if selected_issue else None),
        )
        board = cols[1].selectbox(
            "Board",
            ("Unknown", "mainboard", "sme"),
            index=_index(("Unknown", "mainboard", "sme"), selected_issue.board if selected_issue else None),
        )
        status = cols[2].selectbox(
            "Issue status",
            ("unknown", "upcoming", "open", "closed", "allotment_pending", "listed", "withdrawn", "cancelled"),
            index=_index(
                ("unknown", "upcoming", "open", "closed", "allotment_pending", "listed", "withdrawn", "cancelled"),
                selected_issue.status if selected_issue else "unknown",
            ),
        )
        issue_id = st.text_input(
            "Issue ID",
            value=selected_issue.ipo_id if selected_issue else "",
            help="Use the exchange identifier when known; otherwise provide a local research ID.",
        )
        issue_type = st.selectbox(
            "Issue type",
            ("unknown", "fresh_issue", "ofs", "combined"),
            index=_index(
                ("unknown", "fresh_issue", "ofs", "combined"),
                selected_issue.issue_type if selected_issue else "unknown",
            ),
        )
        price_cols = st.columns(4)
        lower = price_cols[0].text_input(
            "Price band lower",
            value=_decimal_text(selected_issue.price_band_lower if selected_issue else None),
        )
        upper = price_cols[1].text_input(
            "Price band upper",
            value=_decimal_text(selected_issue.price_band_upper if selected_issue else None),
        )
        final_price = price_cols[2].text_input(
            "Final issue price",
            value=_decimal_text(selected_issue.final_issue_price if selected_issue else None),
        )
        currency = price_cols[3].text_input(
            "Currency",
            value=selected_issue.currency or "INR" if selected_issue else "INR",
        )
        issue_dates = st.columns(4)
        open_date = _optional_date_input(issue_dates[0], "Open date", "ipo_open_date", selected_issue.open_date if selected_issue else None)
        close_date = _optional_date_input(issue_dates[1], "Close date", "ipo_close_date", selected_issue.close_date if selected_issue else None)
        allotment_date = _optional_date_input(issue_dates[2], "Allotment date", "ipo_allotment_date", selected_issue.allotment_date if selected_issue else None)
        listing_date = _optional_date_input(issue_dates[3], "Listing date", "ipo_listing_date", selected_issue.listing_date if selected_issue else None)
        shares_cols = st.columns(4)
        pre_shares = shares_cols[0].text_input("Pre-issue shares", value=_decimal_text(selected_issue.pre_issue_shares if selected_issue else None))
        fresh_shares = shares_cols[1].text_input("Fresh issue shares", value=_decimal_text(selected_issue.fresh_issue_shares if selected_issue else None))
        post_shares = shares_cols[2].text_input("Post-issue shares", value=_decimal_text(selected_issue.post_issue_shares if selected_issue else None))
        lot_size = shares_cols[3].text_input("Lot size", value=str(selected_issue.lot_size) if selected_issue and selected_issue.lot_size else "")
        holding_cols = st.columns(2)
        promoter_before = holding_cols[0].text_input("Promoter holding before (%)", value=_decimal_text(selected_issue.promoter_holding_before if selected_issue else None))
        promoter_after = holding_cols[1].text_input("Promoter holding after (%)", value=_decimal_text(selected_issue.promoter_holding_after if selected_issue else None))
        promoters_text = st.text_input("Promoters, comma-separated", value=", ".join(selected_issue.promoters) if selected_issue else "")
        managers_text = st.text_input("Lead managers, comma-separated", value=", ".join(selected_issue.lead_managers) if selected_issue else "")
        registrar = st.text_input("Registrar", value=selected_issue.registrar or "" if selected_issue else "")
        drhp_url = st.text_input("DRHP URL", value=selected_issue.drhp_url or "" if selected_issue else "")
        rhp_url = st.text_input("RHP URL", value=selected_issue.rhp_url or "" if selected_issue else "")
        amounts = st.columns(3)
        issue_size = amounts[0].text_input("Issue size amount", value=_amount_text(selected_issue.issue_size if selected_issue else None))
        fresh_amount = amounts[1].text_input("Fresh issue amount", value=_amount_text(selected_issue.fresh_issue if selected_issue else None))
        ofs_amount = amounts[2].text_input("OFS amount", value=_amount_text(selected_issue.ofs if selected_issue else None))
        amount_units = st.columns(3)
        issue_unit = amount_units[0].text_input(
            "Issue size unit",
            value=selected_issue.issue_size.unit or "" if selected_issue and selected_issue.issue_size else "",
            help="For example crore; leave blank when unknown.",
        )
        fresh_unit = amount_units[1].text_input(
            "Fresh issue unit",
            value=selected_issue.fresh_issue.unit or "" if selected_issue and selected_issue.fresh_issue else "",
            help="For example crore; leave blank when unknown.",
        )
        ofs_unit = amount_units[2].text_input(
            "OFS unit",
            value=selected_issue.ofs.unit or "" if selected_issue and selected_issue.ofs else "",
            help="For example crore; leave blank when unknown.",
        )
        amount_currencies = st.columns(3)
        issue_currency = amount_currencies[0].text_input(
            "Issue size currency",
            value=selected_issue.issue_size.currency or "" if selected_issue and selected_issue.issue_size else currency or "INR",
        )
        fresh_currency = amount_currencies[1].text_input(
            "Fresh issue currency",
            value=selected_issue.fresh_issue.currency or "" if selected_issue and selected_issue.fresh_issue else currency or "INR",
        )
        ofs_currency = amount_currencies[2].text_input(
            "OFS currency",
            value=selected_issue.ofs.currency or "" if selected_issue and selected_issue.ofs else currency or "INR",
        )

        st.subheader("Disclosure documents")
        uploads = st.file_uploader(
            "DRHP, RHP, prospectus or supporting documents",
            type=["pdf", "txt", "md", "markdown", "xlsx", "csv", "docx", "html", "htm"],
            accept_multiple_files=True,
            key="ipo_documents",
        )
        document_types: dict[str, str] = {}
        for index, uploaded in enumerate(uploads or ()):
            doc_type = st.selectbox(
                f"Document type — {uploaded.name}",
                ("Auto-detect", "DRHP", "RHP", "Prospectus", "Supporting"),
                key=f"ipo_doc_type_{index}_{uploaded.name}",
            )
            if doc_type != "Auto-detect":
                document_types[uploaded.name] = doc_type.casefold()

        st.subheader("Sourced peers and subscription data")
        peer_json = st.text_area(
            "Peer snapshot JSON",
            value="[]",
            help=(
                "Each peer must include a source_reference. Expected fields: "
                "name, ticker, exchange, industry, business_model, currency, "
                "financials, source_reference, and optional source_url."
            ),
        )
        subscription_json = st.text_area(
            "Official subscription snapshot JSON",
            value="",
            help=(
                "Provide source_reference and timestamped observations with category, "
                "subscription_multiple or shares_bid/shares_offered, and observed_at "
                "including a timezone. Leave blank when unavailable."
            ),
        )
        subscription_csv = st.file_uploader(
            "Or import an official subscription CSV",
            type=["csv"],
            key="ipo_subscription_csv",
        )
        subscription_source = st.text_input(
            "Official subscription source URL/reference",
            placeholder="Required for CSV imports",
        )
        subscription_exchange = st.selectbox(
            "Subscription exchange",
            ("Unknown", "NSE", "BSE"),
            index=_index(
                ("Unknown", "NSE", "BSE"),
                selected_issue.exchange if selected_issue else None,
            ),
        )

        st.subheader("Valuation configuration")
        methods = st.multiselect(
            "Valuation methods",
            _METHODS,
            default=("PE", "PB", "EV_EBITDA", "EV_SALES"),
        )
        dcf_json = st.text_area(
            "Optional DCF scenarios JSON",
            value="",
            help=(
                "Requires conservative, base and optimistic objects with explicit "
                "revenue_growth, ebit_margin, tax_rate, depreciation_pct_revenue, "
                "capex_pct_revenue, working_capital_pct_revenue_change, discount_rate, "
                "terminal_growth and optional forecast_years. Rates are decimals."
            ),
        )
        multiple_json = st.text_area(
            "Optional manual scenario multiples JSON",
            value="",
            help="Use method keys such as PE; each requires conservative, base and optimistic multiples.",
        )
        rationale_json = st.text_area(
            "Manual multiple rationales JSON",
            value="",
            help="Provide an evidence-based rationale string for each manual multiple method.",
        )

        st.subheader("Analysis options")
        option_cols = st.columns(4)
        use_local_llm = option_cols[0].checkbox("Use local Ollama", value=True)
        analyze_documents = option_cols[1].checkbox("Analyze documents", value=True)
        analyze_peers = option_cols[2].checkbox("Analyze peers", value=True)
        analyze_subscription = option_cols[3].checkbox("Analyze subscription", value=True)
        option_cols2 = st.columns(4)
        analyze_qualitative = option_cols2[0].checkbox("Qualitative analysis", value=True)
        analyze_financials = option_cols2[1].checkbox("Financial analysis", value=True)
        run_synthesis = option_cols2[2].checkbox("Cross-source synthesis", value=True)
        run_assessment = option_cols2[3].checkbox("Assessment", value=True)
        generate_report = st.checkbox("Generate PDF report", value=True)
        include_market = st.checkbox("Include NIFTY 50 market environment", value=False)
        market_dates = st.columns(2)
        market_start = market_dates[0].date_input("Market start date", value=date(date.today().year - 1, date.today().month, min(date.today().day, 28)), disabled=not include_market)
        market_end = market_dates[1].date_input("Market end date", value=date.today(), disabled=not include_market)
        submitted = st.form_submit_button("Run IPO analysis", type="primary")

    if not submitted:
        return
    try:
        issue = _build_issue(
            selected_issue,
            company_name,
            company_identifier,
            industry,
            business_model,
            aliases_text,
            exchange,
            board,
            status,
            issue_id,
            issue_type,
            lower,
            upper,
            final_price,
            currency,
            open_date,
            close_date,
            allotment_date,
            listing_date,
            pre_shares,
            fresh_shares,
            post_shares,
            lot_size,
            promoter_before,
            promoter_after,
            promoters_text,
            managers_text,
            registrar,
            drhp_url,
            rhp_url,
            issue_size,
            fresh_amount,
            ofs_amount,
            issue_currency,
            issue_unit,
            fresh_currency,
            fresh_unit,
            ofs_currency,
            ofs_unit,
        )
        peers = _parse_peers(peer_json)
        subscriptions = _parse_subscriptions(
            subscription_json,
            issue,
            subscription_exchange,
            subscription_csv.getvalue().decode("utf-8-sig")
            if subscription_csv
            else None,
            subscription_source,
        )
        valuation_config = IPOValuationConfig(
            methods=tuple(methods),
            dcf_scenarios=_parse_dcf(dcf_json),
            manual_scenario_multiples=_parse_manual_multiples(multiple_json),
            manual_multiple_rationales=_parse_rationales(rationale_json),
        )
        with tempfile.TemporaryDirectory(prefix="aixfinance-ipo-") as temp_dir:
            paths: list[Path] = []
            for index, uploaded in enumerate(uploads or ()):
                safe_name = _safe_filename(uploaded.name)
                path = Path(temp_dir) / f"{index}_{safe_name}"
                path.write_bytes(uploaded.getvalue())
                paths.append(path)
            metadata = {
                path.name: document_types.get(
                    upload.name,
                    "supporting",
                )
                for path, upload in zip(paths, uploads or ())
                if document_types.get(upload.name)
            }
            config = IPOWorkflowConfig(
                run_discovery=False,
                analyze_documents=analyze_documents,
                analyze_financials=analyze_financials,
                analyze_qualitative=analyze_qualitative,
                analyze_peers=analyze_peers,
                analyze_market_environment=include_market,
                analyze_subscription=analyze_subscription,
                run_synthesis=run_synthesis,
                run_assessment=run_assessment,
                generate_report=generate_report,
                local_llm_enabled=use_local_llm,
                valuation=valuation_config,
            )
            request = IPOWorkflowInput(
                issue=issue,
                document_paths=tuple(paths),
                document_metadata=metadata,
                selected_peers=peers,
                subscription_observations=subscriptions,
                market_start_date=market_start if include_market else None,
                market_end_date=market_end if include_market else None,
                config=config,
            )
            with st.spinner("Running the local IPO research workflow..."):
                result = run_ipo_workflow(request)
        runs = st.session_state.setdefault(_SESSION_RUNS, {})
        runs[result.run_id] = result
        st.session_state["ipo_current_run_id"] = result.run_id
        for old_run_id in list(runs)[:-5]:
            runs.pop(old_run_id, None)
        st.success(f"IPO analysis finished with status: {result.status}")
        st.info("Open IPO Results from the sidebar to review the saved run.")
    except (ValueError, InvalidOperation, json.JSONDecodeError) as exc:
        st.error(f"Could not start IPO analysis: {exc}")


def render_ipo_results() -> None:
    st.title("IPO Results")
    runs = st.session_state.get(_SESSION_RUNS, {})
    if not runs:
        st.info("No IPO workflow results are available. Start an analysis under IPO Research.")
        return
    run_ids = tuple(reversed(tuple(runs)))
    selected = st.selectbox(
        "Workflow run",
        run_ids,
        index=run_ids.index(st.session_state.get("ipo_current_run_id"))
        if st.session_state.get("ipo_current_run_id") in run_ids
        else 0,
    )
    result = runs[selected]
    st.subheader(result.issue.company.name if result.issue else "IPO research")
    st.caption(f"Run {result.run_id} · {result.status} · {result.started_at.isoformat()}")
    if result.status == "failed":
        st.error("The workflow could not complete its required stages.")
    elif result.status == "completed_with_warnings":
        st.warning("Some stages are unavailable, incomplete or require source review.")
    if result.assessment:
        cols = st.columns(4)
        cols[0].metric("Assessment", result.assessment.classification.replace("_", " ").title())
        cols[1].metric("Confidence", result.assessment.confidence)
        cols[2].metric("Evidence coverage", f"{result.assessment.evidence_coverage:.0%}")
        cols[3].metric("Unresolved conflicts", len(result.assessment.unresolved_conflicts))
        st.write(result.assessment.explanation)
        st.caption("The assessment is not an investment recommendation.")
    _render_ipo_stages(result)

    if result.valuation:
        st.subheader("Valuation methods")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Method": item.method,
                        "Status": item.status,
                        "Peer median": item.peer_median,
                        "Peer set": ", ".join(item.peer_names),
                        "Conservative": item.scenario_fair_values_per_share.get("conservative"),
                        "Base": item.scenario_fair_values_per_share.get("base"),
                        "Optimistic": item.scenario_fair_values_per_share.get("optimistic"),
                        "Confidence": item.confidence,
                        "Warnings": "; ".join(item.warnings),
                    }
                    for item in result.valuation.methods
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    if result.premium:
        st.subheader(result.premium.label)
        st.caption("This is an analytical estimate from modelled fair values, not actual grey-market GMP.")
        if result.premium.estimates:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Scenario": item.scenario,
                            "Price basis": item.price_basis,
                            "Fair value/share": item.fair_value_per_share,
                            "Issue price": item.issue_price,
                            "Estimated premium": item.premium_amount,
                            "Estimated premium (%)": item.premium_percentage,
                            "Currency": item.currency,
                        }
                        for item in result.premium.estimates
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Estimated premium unavailable: " + "; ".join(result.premium.warnings))
    if result.assessment:
        st.subheader("Assessment dimensions")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Dimension": item.dimension.replace("_", " ").title(),
                        "Rating": item.rating,
                        "Confidence": item.confidence,
                        "Rationale": item.rationale,
                        "Unresolved": "; ".join(item.unresolved),
                    }
                    for item in result.assessment.dimensions
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
        with st.expander("Risks, arguments and missing information"):
            for title, values in (
                ("Risks", tuple(item.description for item in result.assessment.risks)),
                ("Opportunities", tuple(item.description for item in result.assessment.opportunities)),
                ("Supporting arguments", result.assessment.supporting_arguments),
                ("Opposing arguments", result.assessment.opposing_arguments),
                ("Valuation concerns", result.assessment.valuation_concerns),
                ("Governance concerns", result.assessment.governance_concerns),
                ("Missing information", result.assessment.missing_information),
                ("Unresolved conflicts", result.assessment.unresolved_conflicts),
            ):
                st.markdown(f"**{title}**")
                st.write(list(values) if values else "None reported.")
    if result.ipo_synthesis:
        st.subheader("Cross-source synthesis")
        st.write(result.ipo_synthesis.summary)
        if result.ipo_synthesis.findings:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Topic": item.topic.replace("_", " ").title(),
                            "Statement": item.statement,
                            "Type": item.statement_type,
                            "Confidence": item.confidence,
                            "Evidence references": ", ".join(item.evidence_references),
                            "Uncertainty": item.uncertainty,
                        }
                        for item in result.ipo_synthesis.findings
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        if result.ipo_synthesis.unresolved_conflicts:
            st.warning("Unresolved conflicts: " + "; ".join(result.ipo_synthesis.unresolved_conflicts))
        if result.ipo_synthesis.uncovered_topics:
            st.caption("Unavailable topics: " + ", ".join(result.ipo_synthesis.uncovered_topics))
    with st.expander("Financial evidence"):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Metric": item.metric_name,
                        "Reported label": item.original_label,
                        "Reported value": item.original_value or item.reported_value,
                        "Period": item.reporting_period,
                        "Scope": item.reporting_scope,
                        "Source": item.source_document_name,
                        "Location": str(item.source_location) if item.source_location else None,
                        "Validation": item.validation_status,
                        "Evidence": item.evidence,
                    }
                    for item in result.financial_profile.observations
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    with st.expander("Source references"):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Reference": item.reference_id,
                        "Kind": item.source_kind,
                        "Title": item.title,
                        "Source": item.source_reference,
                        "URL": item.source_url,
                        "Evidence": item.evidence_text,
                        "Validation": item.validation_status,
                    }
                    for item in result.ipo_evidence_references
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    if result.warnings:
        with st.expander("Workflow warnings"):
            st.write(list(result.warnings))
    pdf = result.report_pdf or generate_ipo_pdf(result)
    st.download_button(
        "Download IPO research PDF",
        data=pdf,
        file_name=f"{_safe_filename(result.issue.company.name if result.issue else 'ipo-research')}.pdf",
        mime="application/pdf",
    )
    st.download_button(
        "Download IPO research JSON",
        data=generate_ipo_json_export(result),
        file_name=f"{_safe_filename(result.issue.company.name if result.issue else 'ipo-research')}.json",
        mime="application/json",
    )
    with st.expander("Complete structured result"):
        st.json(result.to_dict())


def _build_issue(
    selected: IPOIssue | None,
    name: str,
    identifier: str,
    industry: str,
    business_model: str,
    aliases: str,
    exchange: str,
    board: str,
    status: str,
    issue_id: str,
    issue_type: str,
    lower: str,
    upper: str,
    final_price: str,
    currency: str,
    open_date: date | None,
    close_date: date | None,
    allotment_date: date | None,
    listing_date: date | None,
    pre_shares: str,
    fresh_shares: str,
    post_shares: str,
    lot_size: str,
    promoter_before: str,
    promoter_after: str,
    promoters: str,
    managers: str,
    registrar: str,
    drhp_url: str,
    rhp_url: str,
    issue_size: str,
    fresh_amount: str,
    ofs_amount: str,
    issue_currency: str,
    issue_unit: str,
    fresh_currency: str,
    fresh_unit: str,
    ofs_currency: str,
    ofs_unit: str,
) -> IPOIssue:
    if not name.strip():
        raise ValueError("Company name is required.")
    retrieved = datetime.now(timezone.utc)
    provenance = (
        selected.provenance
        if selected
        else (
            IPODataProvenance(
                provider="manual_user_input",
                retrieved_at=retrieved,
                source_reference="User-supplied IPO issue metadata",
            ),
        )
    )
    return IPOIssue(
        ipo_id=issue_id.strip() or f"manual:{_safe_filename(name).casefold()}",
        company=IPOCompany(
            name=name.strip(),
            identifier=identifier.strip() or None,
            industry=industry.strip() or None,
            business_model=business_model.strip() or None,
            aliases=_split(aliases),
            provenance=provenance,
        ),
        exchange=None if exchange == "Unknown" else exchange,  # type: ignore[arg-type]
        board=None if board == "Unknown" else board,  # type: ignore[arg-type]
        status=status,  # type: ignore[arg-type]
        issue_type=issue_type,  # type: ignore[arg-type]
        open_date=open_date,
        close_date=close_date,
        allotment_date=allotment_date,
        listing_date=listing_date,
        price_band_lower=_decimal(lower),
        price_band_upper=_decimal(upper),
        final_issue_price=_decimal(final_price),
        currency=currency.strip() or None,
        lot_size=int(lot_size) if lot_size.strip() else None,
        issue_size=_make_amount(issue_size, issue_currency, issue_unit),
        fresh_issue=_make_amount(fresh_amount, fresh_currency, fresh_unit),
        ofs=_make_amount(ofs_amount, ofs_currency, ofs_unit),
        pre_issue_shares=_decimal(pre_shares),
        fresh_issue_shares=_decimal(fresh_shares),
        post_issue_shares=_decimal(post_shares),
        promoter_holding_before=_decimal(promoter_before),
        promoter_holding_after=_decimal(promoter_after),
        promoters=_split(promoters),
        lead_managers=_split(managers),
        registrar=registrar.strip() or None,
        drhp_url=drhp_url.strip() or None,
        rhp_url=rhp_url.strip() or None,
        official_references=tuple(
            item for item in (drhp_url.strip(), rhp_url.strip()) if item
        ),
        provenance=provenance,
        validation_status="partially_verified" if selected else "unverified",
    )


def _parse_peers(raw: str) -> tuple[IPOPeer, ...]:
    try:
        data = json.loads(raw or "[]")
    except json.JSONDecodeError as exc:
        raise ValueError("Peer snapshot is not valid JSON.") from exc
    if not isinstance(data, list):
        raise ValueError("Peer snapshot must be a JSON array.")
    peers: list[IPOPeer] = []
    now = datetime.now(timezone.utc)
    for row in data:
        if not isinstance(row, dict):
            raise ValueError("Each peer entry must be an object.")
        source_reference = str(row.get("source_reference") or "").strip()
        if not source_reference:
            raise ValueError(f"Peer {row.get('name', 'unnamed')} needs source_reference.")
        raw_financials = row.get("financials", {})
        if not isinstance(raw_financials, dict):
            raise ValueError("Peer financials must be an object.")
        fields = {
            key: _decimal_or_none(raw_financials.get(key))
            for key in (
                "revenue",
                "ebitda",
                "pat",
                "eps",
                "net_worth",
                "debt",
                "cash",
                "market_cap",
                "enterprise_value",
                "shares_outstanding",
            )
        }
        as_of = date.fromisoformat(raw_financials["as_of"]) if raw_financials.get("as_of") else None
        peer = IPOPeer(
            name=str(row.get("name") or "").strip(),
            ticker=_optional_string(row.get("ticker")),
            exchange=_optional_string(row.get("exchange")),
            industry=_optional_string(row.get("industry")),
            business_model=_optional_string(row.get("business_model")),
            currency=_optional_string(row.get("currency")),
            financials=IPOFinancialSnapshot(
                **fields,
                reporting_period=_optional_string(raw_financials.get("reporting_period")),
                as_of=as_of,
                unit=_optional_string(raw_financials.get("unit")),
            ),
            provenance=(
                IPODataProvenance(
                    provider="user_supplied_peer_snapshot",
                    retrieved_at=now,
                    source_url=_optional_string(row.get("source_url")),
                    source_reference=source_reference,
                ),
            ),
            selection_note=_optional_string(row.get("selection_note")),
            validation_status="partially_verified",
        )
        peers.append(peer)
    return tuple(peers)


def _parse_subscriptions(
    raw: str,
    issue: IPOIssue,
    exchange: str,
    csv_text: str | None,
    source_reference: str,
):
    if not raw.strip() and csv_text is None:
        return ()
    if raw.strip() and csv_text is not None:
        raise ValueError("Provide either subscription JSON or CSV, not both.")
    if exchange == "Unknown":
        raise ValueError("Select the source exchange for subscription data.")
    if csv_text is not None:
        result = parse_official_subscription_csv(
            csv_text,
            exchange=exchange,  # type: ignore[arg-type]
            source_url=source_reference,
            provider="user_imported_official_subscription_csv",
            issue_id=issue.ipo_id,
        )
    else:
        result = parse_subscription_snapshot(
            raw,
            provider="user_imported_official_subscription_snapshot",
            exchange=exchange,  # type: ignore[arg-type]
            issue_id=issue.ipo_id,
        )
    if result.status == "failed":
        raise ValueError(result.error or "Subscription snapshot could not be parsed.")
    if result.warnings:
        st.warning("Subscription snapshot notes: " + "; ".join(result.warnings))
    return result.observations


def _parse_dcf(raw: str) -> Mapping[str, DcfAssumptions]:
    if not raw.strip():
        return {}
    data = _load_object(raw, "DCF scenarios")
    result: dict[str, DcfAssumptions] = {}
    for name in ("conservative", "base", "optimistic"):
        scenario = data.get(name)
        if not isinstance(scenario, dict):
            raise ValueError(f"DCF scenarios must include a {name} object.")
        values = {
            key: _decimal_or_none(scenario.get(key))
            for key in (
                "revenue_growth",
                "ebit_margin",
                "tax_rate",
                "depreciation_pct_revenue",
                "capex_pct_revenue",
                "working_capital_pct_revenue_change",
                "discount_rate",
                "terminal_growth",
            )
        }
        result[name] = DcfAssumptions(
            **values,
            forecast_years=int(scenario.get("forecast_years", 5)),
        )
    return result


def _parse_manual_multiples(raw: str) -> Mapping[ValuationMethod, Mapping[str, Decimal]]:
    if not raw.strip():
        return {}
    data = _load_object(raw, "manual scenario multiples")
    result = {}
    for method, scenarios in data.items():
        if method not in ("PE", "PB", "EV_EBITDA", "EV_SALES") or not isinstance(scenarios, dict):
            raise ValueError(f"Unsupported manual multiple method: {method}.")
        result[method] = {
            name: _decimal(scenarios.get(name))
            for name in ("conservative", "base", "optimistic")
        }
    return result


def _parse_rationales(raw: str) -> Mapping[ValuationMethod, str]:
    if not raw.strip():
        return {}
    data = _load_object(raw, "manual multiple rationales")
    if any(method not in _METHODS or not isinstance(value, str) for method, value in data.items()):
        raise ValueError("Rationales must map a supported method to a string.")
    return data


def _discovery_query(statuses, boards, exchange, company_query):
    from ipo.models import IPODiscoveryQuery

    return IPODiscoveryQuery(
        statuses=tuple(statuses),
        boards=tuple(boards),
        exchanges=(exchange,),
        company_query=company_query.strip() or None,
    )


def _render_ipo_stages(result) -> None:
    st.subheader("Workflow stages")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Stage": item.name.replace("_", " ").title(),
                    "Status": item.status,
                    "Input": item.input_available,
                    "Output": item.output_available,
                    "Duration (s)": round(item.duration_seconds, 2)
                    if item.duration_seconds is not None
                    else None,
                    "Warnings": "; ".join(item.warnings),
                    "Errors": "; ".join(error.message for error in item.errors),
                }
                for item in result.stages
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )


def _optional_date_input(column, label: str, key: str, value: date | None):
    enabled = column.checkbox(f"Set {label.lower()}", value=value is not None, key=f"{key}_enabled")
    return column.date_input(
        label,
        value=value or date.today(),
        key=key,
        disabled=not enabled,
    ) if enabled else None


def _make_amount(value: str, currency: str, unit: str) -> IPOAmount | None:
    amount = _decimal(value)
    if amount is None:
        return None
    return IPOAmount(amount, currency.strip() or None, unit.strip() or None)


def _decimal(value: object) -> Decimal | None:
    if value is None or not str(value).strip():
        return None
    try:
        result = Decimal(str(value).strip().replace(",", ""))
    except InvalidOperation as exc:
        raise ValueError(f"Invalid decimal value: {value}") from exc
    if not result.is_finite():
        raise ValueError("Numeric values must be finite.")
    return result


def _decimal_or_none(value: object) -> Decimal | None:
    return _decimal(value)


def _load_object(raw: str, label: str) -> dict:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON.") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object.")
    return value


def _split(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _optional_string(value) -> str | None:
    return str(value).strip() if value is not None and str(value).strip() else None


def _safe_filename(value: str) -> str:
    stem = Path(value).name
    return re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip(".-") or "ipo-research"


def _amount_text(value: IPOAmount | None) -> str:
    return _decimal_text(value.amount) if value else ""


def _decimal_text(value: Decimal | None) -> str:
    return str(value) if value is not None else ""


def _index(options, selected) -> int:
    try:
        return options.index(selected)
    except ValueError:
        return 0


def _display(lower, upper) -> str:
    if lower is None and upper is None:
        return "Not supplied"
    return f"{lower if lower is not None else '?'} – {upper if upper is not None else '?'}"
