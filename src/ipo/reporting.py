"""Source-traceable PDF and JSON exports for IPO workflow results."""
from __future__ import annotations

from html import escape
from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from ipo.models import IPOWorkflowResult


_DISCLAIMER = (
    "Research assistance only; this report is not an investment recommendation "
    "or personalized financial advice. Estimates depend on explicit assumptions "
    "and source availability. No grey-market premium (GMP) is collected, inferred, "
    "or reported."
)


def generate_ipo_json_export(result: IPOWorkflowResult) -> bytes:
    """Return structured workflow output without uploaded document bytes."""
    return result.to_json(indent=2).encode("utf-8")


def generate_ipo_pdf(result: IPOWorkflowResult) -> bytes:
    """Render a compact PDF while retaining assumptions and source references."""
    output = BytesIO()
    company = result.issue.company.name if result.issue else "IPO research"
    document = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        title=f"AIxFinance IPO Research - {company}",
        author="AIxFinance",
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="IPOReportTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            textColor=colors.HexColor("#17324D"),
            fontSize=20,
            leading=25,
        )
    )
    styles.add(
        ParagraphStyle(
            name="IPOSection",
            parent=styles["Heading2"],
            textColor=colors.HexColor("#17324D"),
            spaceBefore=9,
            spaceAfter=5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="IPOSmall",
            parent=styles["BodyText"],
            fontSize=7.5,
            leading=9,
        )
    )
    styles.add(
        ParagraphStyle(
            name="IPOTableHeader",
            parent=styles["IPOSmall"],
            textColor=colors.white,
            fontName="Helvetica-Bold",
        )
    )
    body = styles["BodyText"]
    small = styles["IPOSmall"]
    story: list[object] = [
        Paragraph("AIxFinance — Indian IPO Intelligence", styles["IPOReportTitle"]),
        Spacer(1, 4 * mm),
        Paragraph(_p(company), styles["Heading1"]),
        Paragraph(f"Run ID: {_p(result.run_id)} · Status: {_p(result.status)}", small),
        Paragraph(f"Analysis date: {_p(result.started_at.date().isoformat())}", body),
        Spacer(1, 3 * mm),
        Paragraph(_p(_DISCLAIMER), small),
    ]

    story.append(Paragraph("Issue overview", styles["IPOSection"]))
    issue = result.issue
    if issue is None:
        story.append(Paragraph("No IPO issue was selected or discovered.", body))
    else:
        story.append(
            _table(
                ("Field", "Value"),
                (
                    ("Company", issue.company.name),
                    ("Industry", issue.company.industry or "Not supplied"),
                    ("Business model", issue.company.business_model or "Not supplied"),
                    ("Issue ID", issue.ipo_id),
                    ("Exchange / board", _join(issue.exchange, issue.board)),
                    ("Status / issue type", _join(issue.status, issue.issue_type)),
                    ("Open / close", _join(issue.open_date, issue.close_date)),
                    ("Listing date", issue.listing_date or "Not supplied"),
                    (
                        "Price band",
                        _join(issue.price_band_lower, issue.price_band_upper)
                        if issue.price_band_lower is not None
                        or issue.price_band_upper is not None
                        else "Not supplied",
                    ),
                    ("Issue size", _amount(issue.issue_size)),
                    ("Fresh issue / OFS", _join(_amount(issue.fresh_issue), _amount(issue.ofs))),
                    ("Pre- / post-issue shares", _join(issue.pre_issue_shares, issue.post_issue_shares)),
                    ("Metadata status", issue.validation_status),
                ),
                (42 * mm, 135 * mm),
                styles,
            )
        )
        if issue.warnings:
            story.extend(_bullets("Metadata notes", issue.warnings, styles))

    story.append(Paragraph("Financial profile", styles["IPOSection"]))
    if result.financial_profile.observations:
        story.append(
            _table(
                ("Metric", "Reported label/value", "Period / scope", "Evidence"),
                (
                    (
                        item.metric_name,
                        _join(item.original_label, item.original_value or item.reported_value),
                        _join(item.reporting_period, item.reporting_scope),
                        _join(item.source_document_name, item.source_location),
                    )
                    for item in result.financial_profile.observations
                ),
                (32 * mm, 52 * mm, 35 * mm, 58 * mm),
                styles,
            )
        )
    else:
        story.append(Paragraph("No grounded financial observations were available.", body))
    if result.financial_profile.kpis:
        story.append(Paragraph("Deterministic KPIs", styles["Heading3"]))
        story.append(
            _table(
                ("KPI", "Value / unit", "Period / scope", "Status / formula"),
                (
                    (
                        item.metric_name,
                        _join(item.value, item.unit),
                        _join(item.reporting_period, item.scope),
                        _join(item.status, item.formula),
                    )
                    for item in result.financial_profile.kpis
                ),
                (34 * mm, 34 * mm, 38 * mm, 71 * mm),
                styles,
            )
        )

    story.append(Paragraph("Business, management and risks", styles["IPOSection"]))
    qualitative_rows = (
        (
            observation.category.replace("_", " ").title(),
            observation.claim_type.replace("_", " ").title(),
            observation.claim,
            _join(observation.evidence_quote, observation.source_location),
        )
        for analysis in result.qualitative_analyses
        for observation in analysis.observations
    )
    if result.qualitative_analyses and any(
        analysis.observations for analysis in result.qualitative_analyses
    ):
        story.append(
            _table(
                ("Topic", "Claim type", "Claim", "Supporting disclosure"),
                qualitative_rows,
                (30 * mm, 28 * mm, 54 * mm, 65 * mm),
                styles,
            )
        )
    else:
        story.append(Paragraph("No qualitative observations were available.", body))

    story.append(Paragraph("Peer comparison", styles["IPOSection"]))
    if result.peers:
        story.append(
            _table(
                ("Peer", "Compatibility and reasons", "Currency / period", "Multiples"),
                (
                    (
                        item.peer.name,
                        _join(item.compatibility, "; ".join(item.reasons)),
                        _join(item.peer.currency, item.peer.financials.reporting_period),
                        "; ".join(
                            f"{name}: {value}"
                            for name, value in item.multiples.items()
                            if value is not None
                        )
                        or "Unavailable",
                    )
                    for item in result.peers
                ),
                (30 * mm, 56 * mm, 35 * mm, 56 * mm),
                styles,
            )
        )
    else:
        story.append(Paragraph("No peer data were supplied.", body))

    story.append(Paragraph("Valuation and scenarios", styles["IPOSection"]))
    valuation = result.valuation
    if valuation is not None:
        story.append(
            _table(
                ("Method", "Status", "Fair value/share by scenario", "Assumptions / warnings"),
                (
                    (
                        item.method,
                        item.status,
                        "; ".join(
                            f"{scenario}: {value}"
                            for scenario, value in item.scenario_fair_values_per_share.items()
                        )
                        or "Unavailable",
                        "; ".join(item.assumptions + item.warnings) or "None stated",
                    )
                    for item in valuation.methods
                ),
                (24 * mm, 25 * mm, 51 * mm, 77 * mm),
                styles,
            )
        )
        story.append(
            Paragraph(
                "Method-level equity and enterprise values are in the issue currency "
                "and stated unit. No currency normalization is applied.",
                small,
            )
        )
    else:
        story.append(Paragraph("Valuation was unavailable.", body))
    if result.scenarios and result.scenarios.scenarios:
        story.append(
            _table(
                ("Scenario", "Value/share and range", "Methods / evidence", "Explanation"),
                (
                    (
                        item.name,
                        _join(
                            item.fair_value_per_share,
                            f"{item.valuation_range_low}–{item.valuation_range_high}"
                            if item.valuation_range_low is not None
                            and item.valuation_range_high is not None
                            else "Range unavailable",
                        ),
                        _join(
                            ", ".join(item.methods_used),
                            ", ".join(item.evidence_references) or "No references",
                        ),
                        item.explanation,
                    )
                    for item in result.scenarios.scenarios
                ),
                (25 * mm, 35 * mm, 53 * mm, 64 * mm),
                styles,
            )
        )

    story.append(Paragraph("Estimated IPO premium", styles["IPOSection"]))
    if result.premium is not None:
        story.append(Paragraph(_p(result.premium.label), body))
        if result.premium.estimates:
            story.append(
                _table(
                    ("Scenario", "Price basis", "Fair value", "Issue price", "Premium"),
                    (
                        (
                            item.scenario,
                            item.price_basis,
                            item.fair_value_per_share,
                            item.issue_price,
                            f"{item.premium_amount} ({item.premium_percentage}%)",
                        )
                        for item in result.premium.estimates
                    ),
                    (25 * mm, 40 * mm, 30 * mm, 30 * mm, 52 * mm),
                    styles,
                )
            )
        else:
            story.append(Paragraph("Unavailable: " + _p("; ".join(result.premium.warnings)), body))
    else:
        story.append(Paragraph("Unavailable. This is not actual GMP.", body))

    story.append(Paragraph("Official subscription observations", styles["IPOSection"]))
    if result.subscription and result.subscription.observations:
        story.append(
            _table(
                ("Category", "Multiple", "Bid / offered shares", "Observed", "Source"),
                (
                    (
                        item.category,
                        item.subscription_multiple,
                        _join(item.shares_bid, item.shares_offered),
                        item.observed_at.isoformat(),
                        _join(
                            item.provenance.source_reference,
                            item.provenance.source_url,
                        ),
                    )
                    for item in result.subscription.observations
                ),
                (25 * mm, 20 * mm, 38 * mm, 43 * mm, 51 * mm),
                styles,
            )
        )
    else:
        story.append(
            Paragraph(
                "Unavailable. Official feed integration is not configured; "
                "no subscription values were invented.",
                body,
            )
        )

    story.append(Paragraph("Cross-source synthesis", styles["IPOSection"]))
    if result.ipo_synthesis is not None:
        story.append(Paragraph(_p(result.ipo_synthesis.summary), body))
        if result.ipo_synthesis.findings:
            story.append(
                _table(
                    ("Topic", "Statement", "Type / confidence", "Evidence / uncertainty"),
                    (
                        (
                            item.topic,
                            item.statement,
                            _join(item.statement_type, item.confidence),
                            _join(
                                ", ".join(item.evidence_references),
                                item.uncertainty,
                            ),
                        )
                        for item in result.ipo_synthesis.findings
                    ),
                    (30 * mm, 59 * mm, 36 * mm, 56 * mm),
                    styles,
                )
            )
        if result.ipo_synthesis.unresolved_conflicts:
            story.extend(
                _bullets(
                    "Unresolved cross-source conflicts",
                    result.ipo_synthesis.unresolved_conflicts,
                    styles,
                )
            )
        if result.ipo_synthesis.uncovered_topics:
            story.extend(
                _bullets(
                    "Unavailable source topics",
                    result.ipo_synthesis.uncovered_topics,
                    styles,
                )
            )
    else:
        story.append(Paragraph("Cross-source synthesis unavailable.", body))

    story.append(Paragraph("Assessment", styles["IPOSection"]))
    assessment = result.assessment
    if assessment is not None:
        story.append(
            Paragraph(
                f"Classification: <b>{_p(assessment.classification.replace('_', ' ').title())}</b> · "
                f"Confidence: {_p(assessment.confidence)} · "
                f"Evidence coverage: {assessment.evidence_coverage:.0%}",
                body,
            )
        )
        story.append(Paragraph(_p(assessment.explanation), body))
        if assessment.dimensions:
            story.append(
                _table(
                    ("Dimension", "Rating", "Rationale", "Evidence / unresolved"),
                    (
                        (
                            item.dimension.replace("_", " ").title(),
                            item.rating,
                            item.rationale,
                            _join(
                                ", ".join(item.evidence_references),
                                "; ".join(item.unresolved),
                            ),
                        )
                        for item in assessment.dimensions
                    ),
                    (31 * mm, 24 * mm, 65 * mm, 57 * mm),
                    styles,
                )
            )
        for heading, values in (
            ("Supporting arguments", assessment.supporting_arguments),
            ("Opposing arguments", assessment.opposing_arguments),
            ("Risks", tuple(item.description for item in assessment.risks)),
            ("Opportunities", tuple(item.description for item in assessment.opportunities)),
            ("Valuation concerns", assessment.valuation_concerns),
            ("Governance concerns", assessment.governance_concerns),
            ("Missing information", assessment.missing_information),
            ("Unresolved conflicts", assessment.unresolved_conflicts),
        ):
            story.extend(_bullets(heading, values, styles))
    else:
        story.append(Paragraph("Assessment unavailable.", body))

    story.append(Paragraph("Market environment", styles["IPOSection"]))
    market = result.market_environment
    if market is not None:
        story.append(
            Paragraph(
                f"{_p(market.instrument.ticker)}: {len(market.bars)} observations, "
                f"{_p(market.provenance.actual_start_date)} to "
                f"{_p(market.provenance.actual_end_date)}. Timing alone does not "
                "establish a causal link to the IPO.",
                body,
            )
        )
    else:
        story.append(Paragraph("Not requested or unavailable.", body))

    story.append(Paragraph("Pipeline status and limitations", styles["IPOSection"]))
    story.append(
        _table(
            ("Stage", "Status", "Notes"),
            (
                (
                    stage.name.replace("_", " ").title(),
                    stage.status,
                    "; ".join(stage.warnings)
                    or "; ".join(error.message for error in stage.errors)
                    or "—",
                )
                for stage in result.stages
                if stage.name != "report_generation"
            ),
            (42 * mm, 35 * mm, 100 * mm),
            styles,
        )
    )
    if result.warnings:
        story.extend(_bullets("Workflow warnings", result.warnings, styles))

    story.append(Paragraph("Source references", styles["IPOSection"]))
    if result.ipo_evidence_references:
        story.append(
            _table(
                ("Reference", "Source kind", "Evidence", "Location / URL"),
                (
                    (
                        item.reference_id,
                        item.source_kind,
                        item.evidence_text,
                        _join(
                            item.source_reference,
                            item.source_document_name,
                            item.source_location,
                            item.source_url,
                        ),
                    )
                    for item in result.ipo_evidence_references
                ),
                (38 * mm, 30 * mm, 62 * mm, 47 * mm),
                styles,
            )
        )
    else:
        story.append(Paragraph("No source references were available.", body))

    document.build(story)
    return output.getvalue()


def _table(headers, rows, widths, styles):
    rows = list(rows)
    data = [[_cell(value, styles, header=True) for value in headers]]
    data.extend([_cell(value, styles) for value in row] for row in rows)
    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17324D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#C8D1DA")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F6F8")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def _cell(value, styles, header: bool = False):
    style = styles["IPOTableHeader"] if header else styles["IPOSmall"]
    return Paragraph(_p(value), style)


def _bullets(heading: str, values, styles) -> list[object]:
    values = tuple(values)
    if not values:
        return []
    return [
        Paragraph(_p(heading), styles["Heading3"]),
        *(
            Paragraph(f"- {_p(value)}", styles["IPOSmall"])
            for value in values
        ),
    ]


def _p(value: object) -> str:
    return escape(str(value)).replace("\n", "<br/>")


def _join(*values: object) -> str:
    present = [str(value) for value in values if value is not None and str(value)]
    return " / ".join(present) if present else "Not supplied"


def _amount(value) -> str:
    if value is None:
        return "Not supplied"
    return _join(value.amount, value.currency, value.unit)
