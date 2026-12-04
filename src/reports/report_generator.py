"""Independent PDF and JSON exports for workflow results."""
from __future__ import annotations

from html import escape
from io import BytesIO
from typing import Iterable, Sequence

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from models.investment_outlook import InvestmentOutlookResult
from models.synthesis import SynthesisEvidenceReference, SynthesisFinding
from state import WorkflowResult
from ui.presentation import (
    calculated_metric_rows,
    financial_observation_rows,
    market_price_rows,
    normalized_observation_rows,
    news_article_rows,
)


DISCLAIMER = (
    "This report is research assistance, not personalized financial advice. "
    "Outlook scores summarize the evidence available to this workflow; they "
    "are not probabilities, return forecasts, valuations, or guarantees."
)


def generate_json_export(result: WorkflowResult) -> bytes:
    """Return the complete workflow serialization, including provenance."""
    return result.to_json(indent=2).encode("utf-8")


def generate_pdf_report(result: WorkflowResult) -> bytes:
    """Render a source-traceable research report without requiring Streamlit."""
    output = BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=17 * mm,
        leftMargin=17 * mm,
        topMargin=17 * mm,
        bottomMargin=17 * mm,
        title=f"AIxFinance Research Report - {result.company.name}",
        author="AIxFinance",
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="CoverTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            fontSize=22,
            leading=28,
            textColor=colors.HexColor("#17324D"),
            spaceAfter=12,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionTitle",
            parent=styles["Heading1"],
            textColor=colors.HexColor("#17324D"),
            spaceBefore=12,
            spaceAfter=7,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SmallText",
            parent=styles["BodyText"],
            fontSize=8,
            leading=10,
        )
    )
    body = styles["BodyText"]
    story: list[object] = [
        Spacer(1, 34 * mm),
        Paragraph("AIxFinance", styles["CoverTitle"]),
        Paragraph("Investment Research Report", styles["Heading2"]),
        Spacer(1, 8 * mm),
        Paragraph(_text(result.company.name), styles["Heading1"]),
        Paragraph(f"Analysis date: {_text(result.analysis_date.isoformat())}", body),
        Paragraph(
            f"Reporting period: {_text(result.reporting_period or 'Not specified')}",
            body,
        ),
        Paragraph(f"Run ID: {_text(result.run_id)}", styles["SmallText"]),
        Paragraph(
            f"Workflow status: {_text(result.status.replace('_', ' ').title())}",
            body,
        ),
        Spacer(1, 12 * mm),
        Paragraph(_text(DISCLAIMER), styles["SmallText"]),
        PageBreak(),
    ]

    outlook = result.investment_outlook
    story.append(Paragraph("Executive Summary", styles["SectionTitle"]))
    if outlook is None:
        story.append(
            Paragraph(
                "Investment outlook unavailable: synthesis or outlook did not "
                "produce a result for this run.",
                body,
            )
        )
    else:
        story.extend(
            [
                Paragraph(
                    f"Classification: {_text(outlook.classification.replace('_', ' ').title())}",
                    body,
                ),
                Paragraph(
                    f"Overall score: {_number(outlook.overall_score)} / 100",
                    body,
                ),
                Paragraph(
                    f"Confidence: {outlook.confidence:.0%} · "
                    f"Evidence coverage: {outlook.coverage:.0%}",
                    body,
                ),
                Paragraph(_text(outlook.summary), body),
                Paragraph(_text(outlook.methodology), styles["SmallText"]),
            ]
        )
        if outlook.narrative and outlook.narrative.summary:
            story.extend(
                [
                    Spacer(1, 3 * mm),
                    Paragraph("Evidence-checked interpretation", styles["Heading3"]),
                    Paragraph(
                        _claim_with_citations(
                            outlook.narrative.summary.statement,
                            outlook.narrative.summary.citations,
                        ),
                        body,
                    ),
                ]
            )

    _add_section(
        story,
        "Workflow Stage Outcomes",
        [
            {
                "Stage": stage.name.replace("_", " ").title(),
                "Status": stage.status.replace("_", " ").title(),
                "Output available": stage.output_available,
                "Warnings": " | ".join(stage.warnings),
                "Errors": " | ".join(
                    f"{error.code}: {error.message}" for error in stage.errors
                ),
            }
            for stage in result.stages
        ],
        ("Stage", "Status", "Output available", "Warnings", "Errors"),
        "No workflow stages were recorded.",
        styles,
    )
    _add_section(
        story,
        "Investment Dimensions",
        _dimension_rows(outlook),
        ("Dimension", "Score", "Classification", "Confidence", "Coverage", "Explanation"),
        "Dimension scores were unavailable.",
        styles,
    )
    _add_section(
        story,
        "Financial Analysis",
        financial_observation_rows(result),
        (
            "Metric",
            "Reported label",
            "Reported value",
            "Unit",
            "Currency",
            "Period",
            "Context",
            "Document",
            "Location",
        ),
        "No extracted financial observations were available.",
        styles,
        row_keys=(
            "Metric",
            "Reported label",
            "Reported value",
            "Unit",
            "Currency",
            "Period",
            "Context",
            "Document",
            "Location",
        ),
    )
    _add_section(
        story,
        "Normalized Financial Observations",
        normalized_observation_rows(result),
        ("Metric", "Reported value", "Normalized value", "Normalized unit", "Currency", "Period", "Scope", "Validation"),
        "No normalized financial observations were available.",
        styles,
        row_keys=(
            "Metric",
            "Reported value",
            "Normalized value",
            "Normalized unit",
            "Currency",
            "Period",
            "Scope",
            "Validation",
        ),
    )
    _add_section(
        story,
        "Calculated Financial Metrics",
        calculated_metric_rows(result),
        ("Metric", "Value", "Unit", "Currency", "Period", "Scope", "Status", "Explanation"),
        "No calculated financial metrics were available.",
        styles,
        row_keys=(
            "Metric",
            "Value",
            "Unit",
            "Currency",
            "Period",
            "Scope",
            "Status",
            "Explanation",
        ),
    )

    qualitative_rows = [
        {
            "Claim": item.claim,
            "Claim type": item.claim_type,
            "Evidence": item.evidence_quote,
            "Document": item.document_id,
            "Location": _location(item.source_location),
            "Validation": item.validation_status,
            "Sentiment": item.sentiment,
        }
        for analysis in result.qualitative_analyses
        for item in analysis.observations
    ]
    _add_section(
        story,
        "Qualitative Analysis",
        qualitative_rows,
        ("Claim", "Claim type", "Evidence", "Document", "Location", "Validation"),
        "No qualitative observations were available.",
        styles,
        row_keys=("Claim", "Claim type", "Evidence", "Document", "Location", "Validation"),
    )

    _add_section(
        story,
        "Market Price History",
        [
            {
                "Instrument": row["Instrument"],
                "Date": row["Date"],
                "Price": row["Price"],
                "Volume": row["Volume"],
                "Price basis": row["Price basis"],
            }
            for data in result.market_data
            for row in market_price_rows(data)
        ],
        ("Instrument", "Date", "Price", "Volume", "Price basis"),
        "No daily market price observations were available.",
        styles,
    )
    _add_section(
        story,
        "Market Intelligence",
        _market_rows(result),
        ("Metric", "Value", "Unit", "Window", "Observations", "Sufficiency"),
        "Market metrics were unavailable.",
        styles,
        row_keys=("Metric", "Value", "Unit", "Window", "Observations", "Sufficiency"),
    )
    _add_section(
        story,
        "Market Event-Window Analysis",
        _event_rows(result),
        (
            "Event",
            "Date",
            "Alignment",
            "Window",
            "Stock return (%)",
            "Benchmark return (%)",
            "Excess return (%)",
            "Volume multiple",
        ),
        "No user-supplied event date was analyzed.",
        styles,
    )
    _add_section(
        story,
        "News Intelligence",
        news_article_rows(result),
        ("Title", "Publisher", "Category", "Relevance", "Sentiment", "Materiality", "Publication time", "URL"),
        "No news articles were available.",
        styles,
        row_keys=(
            "Title",
            "Publisher",
            "Category",
            "Relevance",
            "Sentiment",
            "Materiality",
            "Publication time",
            "URL",
        ),
    )
    _add_findings(story, result, styles)
    _add_risks(story, outlook, styles)
    _add_limitations(story, result, styles)
    _add_evidence_references(story, result.source_references, styles)

    document.build(story, onFirstPage=_page_number, onLaterPages=_page_number)
    return output.getvalue()


def _dimension_rows(
    outlook: InvestmentOutlookResult | None,
) -> list[dict[str, object]]:
    if outlook is None:
        return []
    return [
        {
            "Dimension": item.dimension.replace("_", " ").title(),
            "Score": _number(item.score),
            "Classification": item.classification.replace("_", " ").title(),
            "Confidence": f"{item.confidence:.0%}",
            "Coverage": f"{item.coverage:.0%}",
            "Explanation": item.explanation or "No explanation supplied.",
        }
        for item in outlook.dimensions
    ]


def _market_rows(result: WorkflowResult) -> list[dict[str, object]]:
    rows = []
    for item in result.market_metrics:
        metric = item.metric
        rows.append(
            {
                "Metric": metric.metric_name.replace("_", " ").title(),
                "Value": _number(metric.value),
                "Unit": metric.unit,
                "Window": (
                    f"{metric.start_date or 'Unavailable'} to "
                    f"{metric.end_date or 'Unavailable'}"
                ),
                "Observations": metric.observations,
                "Sufficiency": (
                    "Sufficient" if metric.sufficient else metric.reason or "Insufficient"
                ),
            }
        )
    return rows


def _event_rows(result: WorkflowResult) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for analysis in result.market_event_analyses:
        for window in analysis.event_windows:
            rows.append(
                {
                    "Event": analysis.event.event_type.replace("_", " ").title(),
                    "Date": analysis.event.event_date.isoformat(),
                    "Alignment": analysis.alignment.replace("_", " ").title(),
                    "Window": window.sessions,
                    "Stock return (%)": _number(window.stock_return.value),
                    "Benchmark return (%)": (
                        _number(window.benchmark_return.value)
                        if window.benchmark_return
                        else "Unavailable"
                    ),
                    "Excess return (%)": (
                        _number(window.excess_return.value)
                        if window.excess_return
                        else "Unavailable"
                    ),
                    "Volume multiple": _number(
                        analysis.reaction_session_volume.multiple
                    ),
                }
            )
    return rows


def _add_findings(story: list[object], result: WorkflowResult, styles) -> None:
    synthesis = result.synthesis_result
    story.append(Paragraph("Cross-Source Research", styles["SectionTitle"]))
    if synthesis is None or not synthesis.findings:
        story.append(Paragraph("No cross-source findings were available.", styles["BodyText"]))
        return
    for finding in synthesis.findings:
        story.append(
            Paragraph(
                f"{_text(finding.relationship.title())}: {_text(finding.title)}",
                styles["Heading3"],
            )
        )
        story.append(Paragraph(_text(finding.description), styles["BodyText"]))
        story.append(
            Paragraph(
                f"Confidence: {_text(finding.confidence)} · "
                f"Materiality: {_text(finding.materiality)} · "
                f"Validation: {_text(finding.validation_status)}",
                styles["SmallText"],
            )
        )
        _add_citations(story, result, finding, styles)


def _add_citations(
    story: list[object],
    result: WorkflowResult,
    finding: SynthesisFinding,
    styles,
) -> None:
    references = {item.reference_id: item for item in result.source_references}
    for role, citations in (
        ("Supporting evidence", finding.supporting_evidence),
        ("Contradicting evidence", finding.contradicting_evidence),
        ("Contextual evidence", finding.contextual_evidence),
    ):
        for citation in citations:
            reference = references.get(citation.reference_id)
            if reference is None:
                continue
            story.append(
                Paragraph(
                    f"{_text(role)} · {_text(_reference_label(reference))}: "
                    f"{_text(citation.quote)}",
                    styles["SmallText"],
                )
            )


def _add_risks(
    story: list[object],
    outlook: InvestmentOutlookResult | None,
    styles,
) -> None:
    story.append(Paragraph("Risks and Opportunities", styles["SectionTitle"]))
    if outlook is None or not outlook.risks_and_opportunities:
        story.append(
            Paragraph("No cited risks or opportunities were available.", styles["BodyText"])
        )
        return
    for item in outlook.risks_and_opportunities:
        label = "Interpretation" if item.is_interpretation else (item.claim_type or "Reported item")
        story.append(
            Paragraph(
                f"{_text(item.kind.title())} · {_text(item.category)} · "
                f"{_text(label)}",
                styles["Heading3"],
            )
        )
        story.append(Paragraph(_text(item.description), styles["BodyText"]))
        if item.uncertainty:
            story.append(
                Paragraph(f"Uncertainty: {_text(item.uncertainty)}", styles["SmallText"])
            )
        story.append(
            Paragraph(
                "Evidence references: "
                + ", ".join(_text(citation.reference_id) for citation in item.citations),
                styles["SmallText"],
            )
        )


def _add_limitations(story: list[object], result: WorkflowResult, styles) -> None:
    story.append(Paragraph("Missing Information and Limitations", styles["SectionTitle"]))
    synthesis = result.synthesis_result
    missing = synthesis.missing_information if synthesis else ()
    if missing:
        for item in missing:
            story.append(
                Paragraph(
                    f"{_text(item.importance.title())}: {_text(item.title)} — "
                    f"{_text(item.description)}",
                    styles["BodyText"],
                )
            )
    else:
        story.append(Paragraph("No synthesis data-gap records were supplied.", styles["BodyText"]))

    if result.data_quality.limitations:
        story.append(Paragraph("Workflow limitations", styles["Heading3"]))
        story.extend(
            Paragraph(f"• {_text(item)}", styles["BodyText"])
            for item in result.data_quality.limitations
        )
    if result.warnings:
        story.append(Paragraph("Warnings", styles["Heading3"]))
        story.extend(
            Paragraph(f"• {_text(item)}", styles["SmallText"])
            for item in result.warnings
        )
    story.append(Paragraph(_text(DISCLAIMER), styles["SmallText"]))


def _add_evidence_references(
    story: list[object],
    references: Sequence[SynthesisEvidenceReference],
    styles,
) -> None:
    story.append(PageBreak())
    story.append(Paragraph("Evidence References", styles["SectionTitle"]))
    if not references:
        story.append(Paragraph("No synthesis evidence references were available.", styles["BodyText"]))
        return
    for reference in references:
        source = _reference_label(reference)
        story.append(
            Paragraph(
                f"{_text(reference.reference_id)} · {_text(reference.engine.title())} · "
                f"{_text(source)}",
                styles["Heading3"],
            )
        )
        story.append(Paragraph(_text(reference.description), styles["SmallText"]))
        if reference.period:
            story.append(Paragraph(f"Period: {_text(reference.period)}", styles["SmallText"]))
        if reference.scope:
            story.append(Paragraph(f"Scope: {_text(reference.scope)}", styles["SmallText"]))
        story.append(Paragraph(_text(reference.evidence_text), styles["BodyText"]))
        if reference.url:
            story.append(_link_paragraph(reference.url, styles["SmallText"]))


def _add_section(
    story: list[object],
    title: str,
    rows: Sequence[dict[str, object]],
    headers: Sequence[str],
    unavailable: str,
    styles,
    *,
    row_keys: Sequence[str] | None = None,
) -> None:
    story.append(Paragraph(_text(title), styles["SectionTitle"]))
    if not rows:
        story.append(Paragraph(_text(unavailable), styles["BodyText"]))
        return
    keys = row_keys or headers
    data = [[Paragraph(_text(header), styles["SmallText"]) for header in headers]]
    for row in rows:
        data.append(
            [
                Paragraph(_text(row.get(key)), styles["SmallText"])
                for key in keys
            ]
        )
    available_width = A4[0] - 34 * mm
    table = Table(
        data,
        colWidths=[available_width / len(headers)] * len(headers),
        repeatRows=1,
        hAlign="LEFT",
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF4")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#17324D")),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#C8D1DA")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.extend((table, Spacer(1, 3 * mm)))


def _claim_with_citations(statement: str, citations: Iterable[object]) -> str:
    refs = ", ".join(
        _text(getattr(citation, "reference_id", ""))
        for citation in citations
    )
    return f"{_text(statement)}<br/><font size='8'>References: {_text(refs)}</font>"


def _reference_label(reference: SynthesisEvidenceReference) -> str:
    parts = [
        reference.source_document_name or reference.publisher or reference.provider,
        _location(reference.source_location),
        reference.url,
    ]
    return " · ".join(item for item in parts if item) or reference.source_reference


def _location(location: object) -> str | None:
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


def _link_paragraph(url: str, style) -> Paragraph:
    if not url.casefold().startswith(("http://", "https://")):
        return Paragraph(_text(url), style)
    safe_url = escape(url, quote=True)
    label = escape(url)
    return Paragraph(f"<link href=\"{safe_url}\">{label}</link>", style)


def _number(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "Unavailable"


def _text(value: object) -> str:
    if value is None:
        text = "Not supplied"
    else:
        text = str(value)
    return escape(text).replace("\n", "<br/>")


def _page_number(canvas, document) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawRightString(A4[0] - 17 * mm, 10 * mm, str(document.page))
    canvas.restoreState()
