"""Streamlit navigation entry point."""
from __future__ import annotations

import streamlit as st

from ui.pages import (
    render_dashboard,
    render_financial_analysis,
    render_market_intelligence,
    render_news_intelligence,
    render_reports,
    render_research_evidence,
    render_run_analysis,
)
from ui.ipo_pages import (
    render_ipo_discovery,
    render_ipo_research,
    render_ipo_results,
)


def run_app() -> None:
    st.set_page_config(
        page_title="AIxFinance Research",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    pages = [
        st.Page(render_dashboard, title="Dashboard", icon=":material/dashboard:", default=True),
        st.Page(render_run_analysis, title="Run Analysis", icon=":material/analytics:"),
        st.Page(render_financial_analysis, title="Financial Analysis", icon=":material/account_balance:"),
        st.Page(render_market_intelligence, title="Market Intelligence", icon=":material/show_chart:"),
        st.Page(render_news_intelligence, title="News Intelligence", icon=":material/newspaper:"),
        st.Page(render_research_evidence, title="Research & Evidence", icon=":material/library_books:"),
        st.Page(render_reports, title="Reports", icon=":material/download:"),
        st.Page(render_ipo_discovery, title="IPO Discovery", icon=":material/search:"),
        st.Page(render_ipo_research, title="IPO Research", icon=":material/assignment:"),
        st.Page(render_ipo_results, title="IPO Results", icon=":material/assessment:"),
    ]
    st.navigation(pages, position="sidebar").run()
