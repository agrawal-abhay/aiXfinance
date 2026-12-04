"""Local, evidence-grounded extraction and comparison of qualitative observations."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import date, datetime
from decimal import Decimal
from difflib import SequenceMatcher
from typing import Any, Sequence, cast

from ingestion.document import DocumentSection, IngestedDocument, SourceLocation
from ingestion.report_io import chunk_text
from models.financial import (
    FinancialAnalysisResult,
    FinancialExtractionResult,
    FinancialNormalizationResult,
    FinancialObservation,
    NormalizedObservation,
)
from models.llm import generate_structured_response
from models.qualitative import (
    ClaimType,
    ComparisonStatus,
    DocumentScope,
    DocumentType,
    DocumentTypeSource,
    Materiality,
    ObservationDuplicateStatus,
    QualitativeAnalysisResult,
    QualitativeCategory,
    QualitativeComparison,
    QualitativeComparisonIssue,
    QualitativeComparisonResult,
    QualitativeDocumentMetadata,
    QualitativeObservation,
    ResolvedQualitativeMetadata,
    Sentiment,
)


_MAX_CONTEXT_CHARS = 1400
_MAX_CONTEXTS = 24
_MAX_CONTEXTS_PER_REQUEST = 4
_MAX_PROMPT_CONTEXT_CHARS = 5600
_MAX_FINANCIAL_REFERENCES = 30
_MAX_FINANCIAL_CONTEXT_CHARS = 1600
_MAX_OBSERVATIONS_PER_RESPONSE = 30

_CATEGORIES = (
    "business_overview",
    "performance_drivers",
    "management_commentary",
    "opportunities",
    "risks",
    "outlook_guidance",
    "competitive_position",
    "uncertainties_concerns",
)
_CLAIM_TYPES = (
    "reported_fact",
    "management_statement",
    "analyst_question",
    "model_interpretation",
    "uncertain",
)
_SENTIMENTS = ("positive", "negative", "neutral", "mixed", "unclear")
_MATERIALITIES = ("high", "medium", "low", "unknown")
_DOCUMENT_TYPES = (
    "annual_report",
    "quarterly_report",
    "investor_presentation",
    "earnings_call_transcript",
)
_QUALITATIVE_TERMS = (
    "business model", "products", "services", "segment", "geographic",
    "demand", "volume", "pricing", "product mix", "customer", "retention",
    "capacity", "utilisation", "utilization", "efficiency", "cost",
    "management", "strategy", "strategic", "priority", "expansion",
    "partnership", "opportunity", "market", "competition", "competitive",
    "risk", "regulatory", "litigation", "supplier", "concentration",
    "outlook", "guidance", "target", "expect", "forecast", "uncertainty",
    "concern", "challenge", "investigation", "capital expenditure",
)
_MANAGEMENT_ATTRIBUTION = re.compile(
    r"(?:^|[\s:])(?:management|the ceo|ceo|chief executive(?: officer)?|"
    r"the cfo|cfo|chief financial officer)\s*(?::|\bsaid\b|\bsays\b|"
    r"\bexpects?\b|\btargets?\b|\bplans?\b|\bbelieves?\b|\bintends?\b|"
    r"\battributed\b|\battributes\b|\bexplained\b|\bexplains\b|\bnoted\b|\breported\b)",
    re.IGNORECASE,
)

QUALITATIVE_OBSERVATIONS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "observations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source_id": {"type": "string"},
                    "category": {"type": "string", "enum": list(_CATEGORIES)},
                    "subcategory": {"type": ["string", "null"]},
                    "claim": {"type": "string"},
                    "evidence_quote": {"type": "string"},
                    "claim_type": {"type": "string", "enum": list(_CLAIM_TYPES)},
                    "sentiment": {"type": "string", "enum": list(_SENTIMENTS)},
                    "materiality": {"type": "string", "enum": list(_MATERIALITIES)},
                    "confidence": {"type": ["number", "null"]},
                    "speaker": {"type": ["string", "null"]},
                    "related_financial_observation_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": [
                    "source_id",
                    "category",
                    "subcategory",
                    "claim",
                    "evidence_quote",
                    "claim_type",
                    "sentiment",
                    "materiality",
                    "confidence",
                    "speaker",
                    "related_financial_observation_ids",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["observations"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class _SourceContext:
    source_id: str
    document_id: str
    text: str
    location: SourceLocation
    rank_score: int


def _normalize_whitespace(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split())


def _clean(value: str | None) -> str:
    return _normalize_whitespace(value or "").casefold()


def _contains_phrase(phrase: str, text: str) -> bool:
    normalized_phrase = _clean(phrase)
    normalized_text = _clean(text)
    if not normalized_phrase:
        return False
    return re.search(
        rf"(?<!\w){re.escape(normalized_phrase)}(?!\w)",
        normalized_text,
    ) is not None


def _known_document_type(value: object) -> bool:
    return isinstance(value, str) and (
        value == "unknown" or value in _DOCUMENT_TYPES
    )


def _classify_document(document: IngestedDocument) -> tuple[DocumentType, bool]:
    sample = _clean(
        f"{document.original_filename}\n{document.extracted_text[:2500]}"
    )
    markers: dict[str, tuple[str, ...]] = {
        "annual_report": (
            "annual report",
            "integrated annual report",
            "annual accounts",
        ),
        "quarterly_report": (
            "quarterly report",
            "quarterly results",
            "quarter ended",
            "quarterly financial results",
        ),
        "investor_presentation": (
            "investor presentation",
            "investor update",
            "earnings presentation",
        ),
        "earnings_call_transcript": (
            "earnings call transcript",
            "transcript of earnings call",
            "analyst call transcript",
        ),
    }
    matches = [
        document_type
        for document_type, phrases in markers.items()
        if any(phrase in sample for phrase in phrases)
    ]
    if len(matches) == 1:
        return cast(DocumentType, matches[0]), False
    return "unknown", len(matches) > 1


def _resolve_metadata(
    document: IngestedDocument,
    supplied: QualitativeDocumentMetadata | None,
) -> tuple[ResolvedQualitativeMetadata, list[str]]:
    metadata = supplied or QualitativeDocumentMetadata()
    warnings: list[str] = []

    def metadata_text(value: object, label: str) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            warnings.append(f"{label} metadata is not text and was ignored.")
            return None
        return value.strip() or None

    if metadata.document_type is not None:
        if _known_document_type(metadata.document_type):
            document_type = cast(DocumentType, metadata.document_type)
            type_source: DocumentTypeSource = "explicit"
        else:
            document_type = "unknown"
            type_source = "unknown"
            warnings.append("Explicit document type is unsupported; type remains unknown.")
    elif _known_document_type(document.document_type):
        document_type = cast(DocumentType, document.document_type)
        type_source = "document"
    elif document.document_type == "unknown":
        document_type = "unknown"
        type_source = "document"
    else:
        document_type, ambiguous = _classify_document(document)
        type_source = "heuristic" if document_type != "unknown" else "unknown"
        if ambiguous:
            warnings.append(
                "Document-type markers are ambiguous; type remains unknown."
            )
        elif document_type == "unknown":
            warnings.append(
                "Document type could not be determined reliably; type remains unknown."
            )

    if document_type == "unknown" and not any(
        "document type" in warning.lower() for warning in warnings
    ):
        warnings.append("Document type is unknown.")
    if not document.document_id:
        warnings.append("Document identity is missing.")
    supplied_company_name = metadata_text(metadata.company_name, "Company name")
    supplied_company_identifier = metadata_text(
        metadata.company_identifier,
        "Company identifier",
    )
    supplied_ticker = metadata_text(metadata.ticker, "Ticker")
    supplied_reporting_period = metadata_text(
        metadata.reporting_period,
        "Reporting period",
    )
    supplied_financial_year = metadata_text(
        metadata.financial_year,
        "Financial year",
    )
    supplied_quarter = metadata_text(metadata.quarter, "Quarter")
    company_name = (
        supplied_company_name
        if metadata.company_name is not None
        else document.company
    )
    reporting_period = (
        supplied_reporting_period
        if metadata.reporting_period is not None
        else document.reporting_period
    )
    if not company_name:
        warnings.append("Company name is unavailable.")
    if metadata.publication_date is not None and (
        not isinstance(metadata.publication_date, date)
        or isinstance(metadata.publication_date, datetime)
    ):
        publication_date = None
        warnings.append("Publication date metadata is invalid and was ignored.")
    else:
        publication_date = metadata.publication_date
    if metadata.scope is None:
        scope: DocumentScope = "unknown"
    elif isinstance(metadata.scope, str) and metadata.scope in (
        "standalone",
        "consolidated",
        "mixed",
        "unknown",
    ):
        scope = cast(DocumentScope, metadata.scope)
    else:
        scope = "unknown"
        warnings.append("Document scope metadata is invalid and remains unknown.")

    resolved = ResolvedQualitativeMetadata(
        company_name=company_name,
        company_identifier=supplied_company_identifier,
        ticker=supplied_ticker,
        document_type=document_type,
        document_type_source=type_source,
        reporting_period=reporting_period,
        publication_date=publication_date,
        financial_year=supplied_financial_year,
        quarter=supplied_quarter,
        scope=scope,
        document_id=document.document_id,
        original_filename=document.original_filename,
    )
    return resolved, warnings


def _hard_split(value: str, max_chars: int) -> list[str]:
    result: list[str] = []
    start = 0
    while start < len(value):
        end = min(start + max_chars, len(value))
        if end < len(value):
            boundary = value.rfind(" ", start + max_chars // 2, end)
            if boundary > start:
                end = boundary
        piece = value[start:end].strip()
        if piece:
            result.append(piece)
        start = end
    return result


def _bounded_chunks(value: str) -> list[str]:
    if len(value) <= _MAX_CONTEXT_CHARS:
        return [value.strip()] if value.strip() else []
    chunks = chunk_text(value, size=_MAX_CONTEXT_CHARS, overlap=0)
    bounded: list[str] = []
    for chunk in chunks:
        bounded.extend(
            [chunk] if len(chunk) <= _MAX_CONTEXT_CHARS
            else _hard_split(chunk, _MAX_CONTEXT_CHARS)
        )
    return bounded


def _rank_score(text: str) -> int:
    normalized = _clean(text)
    return sum(normalized.count(term) * (2 if term in {"risk", "guidance", "target"} else 1)
               for term in _QUALITATIVE_TERMS)


def _source_contexts(
    document: IngestedDocument,
    warnings: list[str],
) -> list[_SourceContext]:
    contexts: list[_SourceContext] = []
    sections = [section for section in document.sections if section.text.strip()]
    if not sections and document.extracted_text.strip():
        sections = [
            DocumentSection(
                text=document.extracted_text,
                location=SourceLocation(
                    location_type="section",
                    location_value="document_text",
                ),
            )
        ]

    for section_index, section in enumerate(sections, start=1):
        for part_index, text in enumerate(_bounded_chunks(section.text), start=1):
            source_id = f"text-{section_index:04d}-{part_index:02d}"
            contexts.append(
                _SourceContext(
                    source_id=source_id,
                    document_id=document.document_id,
                    text=text,
                    location=section.location,
                    rank_score=_rank_score(text),
                )
            )

    for table_index, table in enumerate(document.extracted_tables, start=1):
        table_text = table.text.strip()
        if not table_text and table.rows:
            headers = table.headers or table.column_names
            lines: list[str] = []
            if headers:
                lines.append(" | ".join(headers))
            for row in table.rows:
                lines.append(" | ".join("" if value is None else str(value) for value in row))
            table_text = "\n".join(lines)
        if not table_text:
            continue
        for part_index, text in enumerate(_bounded_chunks(table_text), start=1):
            source_id = f"table-{table_index:04d}-{part_index:02d}"
            contexts.append(
                _SourceContext(
                    source_id=source_id,
                    document_id=document.document_id,
                    text=text,
                    location=table.location,
                    rank_score=_rank_score(text),
                )
            )

    contexts.sort(key=lambda context: (-context.rank_score, context.source_id))
    if len(contexts) > _MAX_CONTEXTS:
        warnings.append(
            f"Qualitative relevance ranking selected {_MAX_CONTEXTS} of "
            f"{len(contexts)} source contexts."
        )
        contexts = contexts[:_MAX_CONTEXTS]
    contexts.sort(key=lambda context: context.source_id)
    return contexts


def _context_batches(
    contexts: Sequence[_SourceContext],
) -> list[list[_SourceContext]]:
    batches: list[list[_SourceContext]] = []
    current: list[_SourceContext] = []
    current_chars = 0
    for context in contexts:
        if len(context.text) > _MAX_CONTEXT_CHARS:
            raise ValueError("A qualitative source context exceeded the configured limit.")
        if current and (
            len(current) >= _MAX_CONTEXTS_PER_REQUEST
            or current_chars + len(context.text) > _MAX_PROMPT_CONTEXT_CHARS
        ):
            batches.append(current)
            current = []
            current_chars = 0
        current.append(context)
        current_chars += len(context.text)
    if current:
        batches.append(current)
    return batches


def _financial_reference(
    observation: FinancialObservation | NormalizedObservation,
) -> tuple[str, FinancialObservation]:
    if isinstance(observation, NormalizedObservation):
        return observation.reference_id, observation.original
    reference = "|".join(
        (
            observation.source_document_id,
            observation.metric_name,
            observation.reporting_period or "",
            observation.original_value or "",
            repr(observation.source_location),
        )
    )
    digest = hashlib.sha256(reference.encode("utf-8")).hexdigest()[:20]
    return f"finobs:{digest}", observation


def _financial_context(
    document: IngestedDocument,
    financial_observations: Sequence[FinancialObservation | NormalizedObservation],
    warnings: list[str],
) -> tuple[str, dict[str, FinancialObservation]]:
    lines: list[str] = []
    allowed: dict[str, FinancialObservation] = {}
    context_chars = 0
    document_sources = [
        document.extracted_text,
        *(section.text for section in document.sections),
        *(table.text for table in document.extracted_tables),
    ]
    for item in financial_observations:
        reference_id, observation = _financial_reference(item)
        if observation.source_document_id != document.document_id:
            warnings.append(
                f"Financial observation '{reference_id}' belongs to another document and was ignored."
            )
            continue
        if reference_id in allowed:
            continue
        if isinstance(item, NormalizedObservation) and not item.is_calculation_eligible:
            warnings.append(
                f"Financial observation '{reference_id}' is not calculation-ready and was ignored."
            )
            continue
        if (
            observation.validation_status != "verified"
            or not isinstance(observation.value, Decimal)
            or not observation.value.is_finite()
        ):
            warnings.append(
                f"Financial observation '{reference_id}' is not verified and was ignored."
            )
            continue
        if not observation.evidence or not any(
            _valid_quote(observation.evidence, source)
            for source in document_sources
            if source
        ):
            warnings.append(
                f"Financial observation '{reference_id}' has no source evidence in this document and was ignored."
            )
            continue
        line = (
            f"{reference_id}: {observation.original_label} = "
            f"{observation.original_value or observation.value} "
            f"{observation.unit or ''} {observation.currency or ''} "
            f"[{observation.reporting_period or 'period unknown'}]"
        )
        if len(allowed) >= _MAX_FINANCIAL_REFERENCES or (
            context_chars + len(line) > _MAX_FINANCIAL_CONTEXT_CHARS
        ):
            warnings.append(
                "Validated financial references were truncated to keep prompts bounded."
            )
            break
        allowed[reference_id] = observation
        lines.append(line)
        context_chars += len(line)
    return "\n".join(lines), allowed


def _financial_observations_from(
    source: Sequence[FinancialObservation | NormalizedObservation]
    | FinancialExtractionResult
    | FinancialNormalizationResult
    | FinancialAnalysisResult,
) -> tuple[FinancialObservation | NormalizedObservation, ...]:
    if isinstance(source, FinancialExtractionResult):
        return tuple(source.observations)
    if isinstance(source, FinancialNormalizationResult):
        return source.observations
    if isinstance(source, FinancialAnalysisResult):
        unique: dict[str, NormalizedObservation] = {}
        for metric in source.derived_metrics:
            for observation in metric.input_observations:
                unique.setdefault(observation.reference_id, observation)
        return tuple(unique.values())
    return tuple(source)


def _build_prompt(
    contexts: Sequence[_SourceContext],
    metadata: ResolvedQualitativeMetadata,
    financial_context: str,
) -> str:
    source_text = "\n\n".join(
        f"SOURCE_ID: {context.source_id}\n"
        f"SOURCE_LOCATION: {context.location.location_type}: "
        f"{context.location.location_value}\n"
        f"CONTENT:\n{context.text}"
        for context in contexts
    )
    if financial_context:
        financial_instructions = (
            "Related validated financial observations (reference only; do not repeat or "
            "recalculate their values):\n"
            f"{financial_context}\n"
            "Return a related financial observation ID only if the excerpt explicitly "
            "discusses that observation. Do not claim that management's explanation "
            "caused a financial result."
        )
    else:
        financial_instructions = (
            "No validated financial observation references were provided."
        )
    document_guidance = {
        "annual_report": (
            "Prioritize business performance, management discussion, segment and "
            "operational developments, disclosed risks, outlook, and explanations "
            "explicitly given for financial changes."
        ),
        "quarterly_report": (
            "Prioritize period-specific performance drivers, segment commentary, "
            "operational developments, risks, management responses, and changes in "
            "outlook or guidance."
        ),
        "investor_presentation": (
            "Prioritize strategy, growth plans, capacity additions, market claims, "
            "targets, and forward-looking statements. Clearly retain targets as "
            "management statements, not achieved results."
        ),
        "earnings_call_transcript": (
            "Prioritize management commentary, analyst questions, management responses, "
            "guidance, repeated concerns, and unresolved questions. Preserve speaker "
            "attribution only when supported by the excerpt."
        ),
        "unknown": (
            "Use the general qualitative categories without assuming the document's "
            "purpose or company."
        ),
    }[metadata.document_type]

    return f"""Extract substantive business and management observations from the source excerpts.

DOCUMENT METADATA (use only as context; do not infer missing fields):
Company: {metadata.company_name or "unknown"}
Document type: {metadata.document_type}
Reporting period: {metadata.reporting_period or "unknown"}
Scope: {metadata.scope}
Document-specific focus: {document_guidance}

Use only the supplied excerpts. Discover relevant content without assuming a company or
industry schema. Return the exact source_id and an exact contiguous evidence_quote copied
from that source. Make claim an extractive span contained in evidence_quote; do not
paraphrase unsupported implications. Return one observation per distinct supported claim.
Assign a broad category and a concise, reusable subcategory for the specific topic. Include
claim_type, sentiment, materiality, an estimated confidence from 0 to 1 or null, speaker or
null, and an array of related financial observation IDs (empty when none apply).
Use reported_fact only for explicit disclosed facts. Attribute expectations, targets, and
opinions to management_statement; do not present them as achieved results or independent
facts. Use analyst_question for analyst questions, model_interpretation only for clearly
labeled interpretation, and uncertain when attribution or meaning is unclear. Never invent
speaker names or roles. Leave speaker null unless the source identifies it.
Sentiment describes the supported observation, not investment attractiveness. Keep
sentiment and materiality separate. Do not recalculate financial values, repeat financial
metrics unnecessarily, or make BUY/HOLD/AVOID recommendations or a final investment view.
Return an empty observations array when no substantive observation is supported.

{financial_instructions}

SOURCE EXCERPTS:
{source_text}
"""


def _valid_quote(quote: str, source: str) -> bool:
    normalized_quote = _normalize_whitespace(quote)
    normalized_source = _normalize_whitespace(source)
    return bool(normalized_quote) and normalized_quote in normalized_source


def _speaker_supported(speaker: str, quote: str, source: str) -> bool:
    if _contains_phrase(speaker, quote):
        return True
    normalized_source = _normalize_whitespace(source)
    normalized_quote = _normalize_whitespace(quote)
    speaker_pattern = (
        rf"(?:^|\s){re.escape(_normalize_whitespace(speaker))}"
        r"(?:\s*\([^)]*\))?\s*[:\-–]\s*$"
    )
    quote_start = 0
    while True:
        quote_start = normalized_source.find(normalized_quote, quote_start)
        if quote_start < 0:
            return False
        prefix = normalized_source[max(0, quote_start - 120) : quote_start].rstrip()
        if re.search(speaker_pattern, prefix, re.IGNORECASE):
            return True
        quote_start += 1


def _stable_observation_id(
    document_id: str,
    source_id: str,
    ordinal: int,
    quote: str,
) -> str:
    payload = f"{document_id}|{source_id}|{ordinal}|{quote}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _parse_observation(
    raw: object,
    contexts: dict[str, _SourceContext],
    metadata: ResolvedQualitativeMetadata,
    allowed_financial_observations: dict[str, FinancialObservation],
    ordinal: int,
    warnings: list[str],
) -> QualitativeObservation | None:
    if not isinstance(raw, dict):
        warnings.append("The model returned an observation that was not a JSON object.")
        return None

    expected_fields = set(
        QUALITATIVE_OBSERVATIONS_SCHEMA["properties"]["observations"]["items"]["required"]
    )
    if raw.keys() != expected_fields:
        warnings.append(
            "The model returned an incomplete or unexpected qualitative observation."
        )
        return None

    source_id = raw.get("source_id")
    category_value = raw.get("category")
    claim_type_value = raw.get("claim_type")
    sentiment_value = raw.get("sentiment")
    materiality_value = raw.get("materiality")
    claim = raw.get("claim")
    quote = raw.get("evidence_quote")
    subcategory_value = raw.get("subcategory")
    speaker_value = raw.get("speaker")
    related_value = raw.get("related_financial_observation_ids")
    confidence_value = raw.get("confidence")

    if (
        not isinstance(source_id, str)
        or category_value not in _CATEGORIES
        or claim_type_value not in _CLAIM_TYPES
        or not isinstance(claim, str)
        or not claim.strip()
        or not isinstance(quote, str)
        or not quote.strip()
    ):
        warnings.append("The model returned an observation with invalid required fields.")
        return None
    if subcategory_value is not None and not isinstance(subcategory_value, str):
        warnings.append("An observation with an invalid subcategory was discarded.")
        return None
    if speaker_value is not None and not isinstance(speaker_value, str):
        warnings.append("An observation with an invalid speaker was discarded.")
        return None

    item_warnings: list[str] = []
    context = contexts.get(source_id)
    source_is_valid = context is not None and context.document_id == metadata.document_id
    quote_is_valid = (
        source_is_valid
        and context is not None
        and _valid_quote(quote, context.text)
    )
    if not source_is_valid:
        validation_status = "rejected"
        item_warnings.append("Source reference does not belong to this input document.")
    elif not quote_is_valid:
        validation_status = "rejected"
        item_warnings.append("Evidence quote is not present verbatim in the referenced source.")
    elif _normalize_whitespace(claim) not in _normalize_whitespace(quote):
        validation_status = "unverified"
        item_warnings.append(
            "Claim is not an extractive span of the evidence quote and remains unverified."
        )
    else:
        validation_status = "verified"

    if (
        claim_type_value == "model_interpretation"
        and validation_status != "rejected"
    ):
        validation_status = "unverified"
        item_warnings.append(
            "Model interpretation is retained as interpretation, not as a reported fact."
        )
    elif claim_type_value == "uncertain" and validation_status == "verified":
        validation_status = "ambiguous"
        item_warnings.append("Claim attribution or meaning is explicitly uncertain.")

    source_location = context.location if source_is_valid and quote_is_valid else None
    speaker_was_provided = bool(speaker_value and speaker_value.strip())
    speaker: str | None = speaker_value.strip() if speaker_value else None
    if speaker and (
        context is None
        or not _speaker_supported(speaker, quote, context.text)
    ):
        speaker = None
        if validation_status == "verified":
            validation_status = "ambiguous"
        item_warnings.append(
            "Speaker attribution could not be verified in the source; speaker was cleared."
        )

    claim_type = cast(ClaimType, claim_type_value)
    if claim_type == "reported_fact" and _MANAGEMENT_ATTRIBUTION.search(quote):
        claim_type = "management_statement"
        item_warnings.append(
            "Explicit management attribution was kept separate from reported facts."
        )
    elif speaker_was_provided and speaker is None and claim_type == "reported_fact":
        claim_type = "uncertain"
        if validation_status == "verified":
            validation_status = "ambiguous"
        item_warnings.append(
            "Unverified speaker attribution was not treated as an independent reported fact."
        )
    if speaker and "analyst" in _clean(speaker) and claim_type != "analyst_question":
        if "?" in quote:
            claim_type = "analyst_question"
            item_warnings.append(
                "Analyst-attributed question was classified as an analyst question."
            )
        else:
            claim_type = "uncertain"
            if validation_status == "verified":
                validation_status = "ambiguous"
            item_warnings.append(
                "Analyst attribution does not establish a reported fact or management statement."
            )
    elif (
        speaker
        and claim_type == "reported_fact"
        and not re.search(
            r"\b(?:ceo|cfo|chief executive|chief financial|management)\b",
            _clean(speaker),
        )
    ):
        claim_type = "uncertain"
        if validation_status == "verified":
            validation_status = "ambiguous"
        item_warnings.append(
            "A speaker-attributed statement was not treated as an independently verified fact."
        )

    if not isinstance(confidence_value, (int, float)) or isinstance(confidence_value, bool):
        confidence = None
        if confidence_value is not None:
            item_warnings.append("Model confidence was malformed.")
            if validation_status == "verified":
                validation_status = "ambiguous"
    elif not 0 <= float(confidence_value) <= 1:
        confidence = None
        item_warnings.append("Model confidence was outside the supported 0-1 range.")
        if validation_status == "verified":
            validation_status = "ambiguous"
    else:
        confidence = float(confidence_value)

    if sentiment_value not in _SENTIMENTS:
        sentiment: Sentiment = "unclear"
        item_warnings.append("Sentiment was not recognized; it is recorded as unclear.")
    else:
        sentiment = cast(Sentiment, sentiment_value)
    if claim_type == "analyst_question" and sentiment != "unclear":
        sentiment = "unclear"
        item_warnings.append(
            "An analyst question is not evidence for its premise; sentiment was set to unclear."
        )
    if materiality_value not in _MATERIALITIES:
        materiality: Materiality = "unknown"
        item_warnings.append("Materiality was not recognized; it is recorded as unknown.")
    else:
        materiality = cast(Materiality, materiality_value)

    related_ids: list[str] = []
    if isinstance(related_value, list):
        for candidate in related_value:
            if not isinstance(candidate, str):
                item_warnings.append("A non-text financial reference was ignored.")
            elif candidate not in allowed_financial_observations:
                item_warnings.append(
                    f"Unknown or cross-document financial reference '{candidate}' was ignored."
                )
            elif not _contains_phrase(
                allowed_financial_observations[candidate].original_label,
                quote,
            ):
                item_warnings.append(
                    f"Financial reference '{candidate}' is not named in the evidence quote and was ignored."
                )
            elif candidate not in related_ids:
                related_ids.append(candidate)
    else:
        item_warnings.append("Financial observation references were malformed.")

    return QualitativeObservation(
        observation_id=_stable_observation_id(
            metadata.document_id,
            source_id,
            ordinal,
            quote,
        ),
        company_identifier=metadata.company_identifier or metadata.ticker,
        document_id=metadata.document_id,
        document_type=metadata.document_type,
        reporting_period=metadata.reporting_period,
        category=cast(QualitativeCategory, category_value),
        subcategory=subcategory_value.strip() if subcategory_value else None,
        claim=claim.strip(),
        evidence_quote=quote,
        source_id=source_id,
        source_location=source_location,
        speaker=speaker,
        claim_type=claim_type,
        sentiment=sentiment,
        materiality=materiality,
        confidence=confidence,
        validation_status=validation_status,
        warnings=tuple(item_warnings),
        related_financial_observation_ids=tuple(related_ids),
    )


def _mark_duplicates(
    observations: Sequence[QualitativeObservation],
) -> tuple[QualitativeObservation, ...]:
    groups: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for index, item in enumerate(observations):
        key = (
            _clean(item.company_identifier),
            item.document_id,
            item.reporting_period or "",
            item.category,
            _clean(item.subcategory),
            _clean(item.claim),
            _clean(item.evidence_quote),
            item.source_id,
            _clean(item.speaker),
        )
        groups[key].append(index)

    statuses: dict[int, ObservationDuplicateStatus] = {}
    for indexes in groups.values():
        if len(indexes) > 1:
            statuses.update({index: "exact_duplicate" for index in indexes})

    for first_index, first in enumerate(observations):
        for second_index in range(first_index + 1, len(observations)):
            second = observations[second_index]
            if (
                first.document_id != second.document_id
                or first.reporting_period != second.reporting_period
                or _clean(first.company_identifier)
                != _clean(second.company_identifier)
                or _clean(first.speaker) != _clean(second.speaker)
                or first.category != second.category
                or _clean(first.subcategory) != _clean(second.subcategory)
                or _clean(first.claim) == _clean(second.claim)
            ):
                continue
            if SequenceMatcher(
                None,
                _clean(first.claim),
                _clean(second.claim),
            ).ratio() >= 0.9:
                statuses.setdefault(first_index, "potential_duplicate")
                statuses.setdefault(second_index, "potential_duplicate")

    return tuple(
        replace(item, duplicate_status=statuses.get(index, "unique"))
        for index, item in enumerate(observations)
    )


def analyze_qualitative_document(
    document: IngestedDocument,
    metadata: QualitativeDocumentMetadata | None = None,
    financial_observations: Sequence[FinancialObservation | NormalizedObservation]
    | FinancialExtractionResult
    | FinancialNormalizationResult
    | FinancialAnalysisResult = (),
) -> QualitativeAnalysisResult:
    """Extract bounded, source-grounded qualitative observations from one document."""
    resolved_metadata, warnings = _resolve_metadata(document, metadata)
    contexts = _source_contexts(document, warnings)
    if not contexts:
        return QualitativeAnalysisResult(
            metadata=resolved_metadata,
            warnings=tuple(warnings),
            errors=("Document contains no usable text or table content.",),
        )

    financial_text, allowed_financial_observations = _financial_context(
        document,
        _financial_observations_from(financial_observations),
        warnings,
    )
    observations: list[QualitativeObservation] = []
    ordinal = 0

    for batch in _context_batches(contexts):
        context_lookup = {context.source_id: context for context in batch}
        response_text = generate_structured_response(
            _build_prompt(batch, resolved_metadata, financial_text),
            QUALITATIVE_OBSERVATIONS_SCHEMA,
        )
        try:
            response = json.loads(response_text)
        except (json.JSONDecodeError, TypeError) as exc:
            warnings.append(f"Model returned malformed qualitative JSON: {exc}")
            continue
        if (
            not isinstance(response, dict)
            or set(response) != {"observations"}
            or not isinstance(response["observations"], list)
        ):
            warnings.append("Model response did not match the qualitative response schema.")
            continue
        if len(response["observations"]) > _MAX_OBSERVATIONS_PER_RESPONSE:
            warnings.append(
                "Model returned too many observations in one response; excess items were ignored."
            )
        for raw in response["observations"][:_MAX_OBSERVATIONS_PER_RESPONSE]:
            ordinal += 1
            item = _parse_observation(
                raw,
                context_lookup,
                resolved_metadata,
                allowed_financial_observations,
                ordinal,
                warnings,
            )
            if item is not None:
                observations.append(item)
                warnings.extend(item.warnings)

    marked_observations = _mark_duplicates(observations)
    for item in marked_observations:
        if item.duplicate_status == "exact_duplicate":
            warnings.append(
                f"Exact duplicate qualitative observation '{item.observation_id}' was retained."
            )
        elif item.duplicate_status == "potential_duplicate":
            warnings.append(
                f"Potential duplicate qualitative observation '{item.observation_id}' was retained."
            )

    return QualitativeAnalysisResult(
        metadata=resolved_metadata,
        observations=marked_observations,
        warnings=tuple(dict.fromkeys(warnings)),
    )


def _company_key(
    metadata: ResolvedQualitativeMetadata,
) -> tuple[str, str] | None:
    if metadata.company_identifier:
        return "identifier", _clean(metadata.company_identifier)
    if metadata.ticker:
        return "ticker", _clean(metadata.ticker)
    if metadata.company_name:
        return "name", _clean(metadata.company_name)
    return None


def _numeric_signature(value: str) -> tuple[str, ...]:
    return tuple(re.findall(r"(?<!\w)\d+(?:[.,]\d+)?%?", _clean(value)))


def _topic_groups(
    result: QualitativeAnalysisResult,
) -> dict[tuple[str, str], list[QualitativeObservation]]:
    groups: dict[tuple[str, str], list[QualitativeObservation]] = defaultdict(list)
    for item in result.observations:
        if item.subcategory:
            groups[(item.category, _clean(item.subcategory))].append(item)
    return groups


def compare_qualitative_documents(
    results: Sequence[QualitativeAnalysisResult],
) -> QualitativeComparisonResult:
    """Compare same-company observations conservatively, retaining both source sides."""
    comparisons: list[QualitativeComparison] = []
    issues: list[QualitativeComparisonIssue] = []

    for first_index, first_result in enumerate(results):
        for second_result in results[first_index + 1 :]:
            first_meta = first_result.metadata
            second_meta = second_result.metadata
            document_ids = (first_meta.document_id, second_meta.document_id)
            first_company = _company_key(first_meta)
            second_company = _company_key(second_meta)
            if first_company is None or second_company is None:
                issues.append(
                    QualitativeComparisonIssue(
                        document_ids,
                        "Company identity is missing; documents were not compared.",
                    )
                )
                continue
            if first_company != second_company:
                issues.append(
                    QualitativeComparisonIssue(
                        document_ids,
                        "Company identifiers differ; documents were not compared.",
                    )
                )
                continue
            if first_meta.document_id == second_meta.document_id:
                issues.append(
                    QualitativeComparisonIssue(
                        document_ids,
                        "The same document was supplied twice; cross-document comparison was skipped.",
                    )
                )
                continue

            first_scope = first_meta.scope
            second_scope = second_meta.scope
            first_topics = _topic_groups(first_result)
            second_topics = _topic_groups(second_result)
            shared_topics = set(first_topics) & set(second_topics)
            if first_scope == "unknown" or second_scope == "unknown":
                if shared_topics:
                    issues.append(
                        QualitativeComparisonIssue(
                            document_ids,
                            "Document scope is unknown; related observations remain unresolved.",
                        )
                    )
                continue
            if first_scope != second_scope:
                if shared_topics:
                    issues.append(
                        QualitativeComparisonIssue(
                            document_ids,
                            "Document scopes differ; observations were not compared directly.",
                        )
                    )
                continue

            same_period = (
                _clean(first_meta.reporting_period)
                and _clean(first_meta.reporting_period)
                == _clean(second_meta.reporting_period)
            )
            has_reporting_periods = bool(
                first_meta.reporting_period and second_meta.reporting_period
            )
            has_publication_order = (
                first_meta.publication_date is not None
                and second_meta.publication_date is not None
                and first_meta.publication_date != second_meta.publication_date
            )
            for category, subcategory in sorted(shared_topics):
                first_items = first_topics[(category, subcategory)]
                second_items = second_topics[(category, subcategory)]
                for first_item in first_items:
                    for second_item in second_items:
                        pair = (first_item, second_item)
                        if (
                            first_item.validation_status != "verified"
                            or second_item.validation_status != "verified"
                        ):
                            status: ComparisonStatus = "unresolved"
                            explanation = (
                                "At least one observation is not fully validated; "
                                "both claims are retained without a conclusion."
                            )
                        elif not has_reporting_periods:
                            status = "unresolved"
                            explanation = (
                                "Reporting period metadata is missing; the observations "
                                "are not treated as temporally comparable."
                            )
                        elif not same_period and not has_publication_order:
                            status = "unresolved"
                            explanation = (
                                "Reporting periods differ or are missing and publication "
                                "dates do not establish an order."
                            )
                        elif (
                            _clean(first_item.claim) == _clean(second_item.claim)
                            and _clean(first_item.evidence_quote)
                            == _clean(second_item.evidence_quote)
                        ):
                            status = "repeated"
                            explanation = (
                                "The same validated claim and quote recur; this does not "
                                "independently verify the claim."
                            )
                        elif (
                            same_period
                            and first_item.claim_type == second_item.claim_type
                            and _numeric_signature(first_item.claim)
                            and _numeric_signature(first_item.claim)
                            != _numeric_signature(second_item.claim)
                        ):
                            status = "potential_contradiction"
                            explanation = (
                                "The same topic and reporting period contain different "
                                "numeric claims; the conflict is flagged, not adjudicated."
                            )
                        elif (
                            same_period
                            and first_item.claim_type == second_item.claim_type
                            and {
                                first_item.sentiment,
                                second_item.sentiment,
                            }
                            == {"positive", "negative"}
                        ):
                            status = "potential_contradiction"
                            explanation = (
                                "The same topic and reporting period have opposing "
                                "sentiment classifications; inspect both source quotes "
                                "before drawing a conclusion."
                            )
                        elif same_period:
                            status = "unresolved"
                            explanation = (
                                "Claims differ within the same reporting period; their "
                                "semantic relationship is unresolved."
                            )
                        elif has_publication_order:
                            status = "changed_commentary"
                            if {first_item.claim_type, second_item.claim_type} == {
                                "management_statement",
                                "reported_fact",
                            }:
                                explanation = (
                                    "A management statement and a later reported fact "
                                    "share a topic. This does not establish that a target "
                                    "was achieved."
                                )
                            else:
                                explanation = (
                                    "Claims differ across time-ordered, comparable "
                                    "documents; wording changes are not treated as proof "
                                    "of a guidance change."
                                )
                        else:
                            status = "unresolved"
                            explanation = "Insufficient reporting metadata to compare claims."

                        comparison_observations = pair
                        if has_publication_order and (
                            first_meta.publication_date
                            > second_meta.publication_date
                        ):
                            comparison_observations = (second_item, first_item)
                        comparisons.append(
                            QualitativeComparison(
                                company_identifier=(
                                    first_meta.company_identifier
                                    or first_meta.ticker
                                    or first_meta.company_name
                                    or ""
                                ),
                                category=cast(QualitativeCategory, category),
                                subcategory=subcategory,
                                status=status,
                                observations=comparison_observations,
                                explanation=explanation,
                            )
                        )

    return QualitativeComparisonResult(
        comparisons=tuple(comparisons),
        issues=tuple(issues),
    )
