"""Dynamic, source-grounded extraction of financial observations."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import defaultdict, deque
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from typing import Any

from ingestion.document import (
    DocumentSection,
    ExtractedTable,
    IngestedDocument,
    SourceLocation,
)
from ingestion.report_io import chunk_text, rank_financial_chunks
from models.financial import FinancialExtractionResult, FinancialObservation
from models.llm import MODEL_NAME, generate_structured_response


_MAX_CONTEXT_CHARS = 1800
_MAX_CONTEXTS_PER_REQUEST = 4
_MAX_PROMPT_CONTEXT_CHARS = 7200
_MAX_TEXT_CONTEXTS = 8
_NUMBER_PATTERN = re.compile(
    r"(?<![\w.])[-+]?\(?\d[\d,]*(?:\.\d+)?%?\)?(?![\w.])"
)
_MISSING_PATTERN = re.compile(
    r"\b(?:not reported|not disclosed|not available|not provided|n/?a|nil)\b",
    re.IGNORECASE,
)

FINANCIAL_OBSERVATIONS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "observations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source_id": {"type": "string"},
                    "metric_name": {"type": "string"},
                    "original_label": {"type": "string"},
                    "reported_value": {"type": ["string", "null"]},
                    "unit": {"type": ["string", "null"]},
                    "currency": {"type": ["string", "null"]},
                    "reporting_period": {"type": ["string", "null"]},
                    "context": {"type": ["string", "null"]},
                    "statement_type": {"type": ["string", "null"]},
                    "segment": {"type": ["string", "null"]},
                    "ambiguity": {"type": ["string", "null"]},
                    "evidence": {"type": "string"},
                },
                "required": [
                    "source_id",
                    "metric_name",
                    "original_label",
                    "reported_value",
                    "unit",
                    "currency",
                    "reporting_period",
                    "context",
                    "statement_type",
                    "segment",
                    "ambiguity",
                    "evidence",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["observations"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class _ExtractionContext:
    source_id: str
    kind: str
    text: str
    location: SourceLocation
    source_sections: tuple[DocumentSection, ...] = ()
    table_values: tuple[str, ...] = ()
    formula_value_columns: tuple[tuple[int, Decimal], ...] = ()


def _normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _display_cell(value: object) -> str:
    if value is None or not str(value).strip():
        return "<empty>"
    return str(value)


def _document_from_chunks(chunks: list[str]) -> IngestedDocument:
    if not chunks or not any(chunk.strip() for chunk in chunks):
        raise ValueError("No report chunks provided.")

    text = "\n\n".join(chunks)
    sections = [
        DocumentSection(
            text=chunk,
            location=SourceLocation(
                location_type="section",
                location_value=f"input_chunk:{index}",
                start=index,
                end=index,
            ),
        )
        for index, chunk in enumerate(chunks, start=1)
        if chunk.strip()
    ]
    return IngestedDocument(
        document_id=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        original_filename="provided text chunks",
        file_type="text",
        extracted_text=text,
        sections=sections,
    )


def _table_sections(
    document: IngestedDocument,
    table: ExtractedTable,
    row_number: int,
) -> tuple[DocumentSection, ...]:
    matches: list[DocumentSection] = []
    for section in document.sections:
        location = section.location
        if location.location_type != "cell" or location.row != row_number:
            continue
        if table.worksheet_name is not None:
            if location.worksheet != table.worksheet_name:
                continue
        elif table.location.table_index is not None:
            if location.table_index != table.location.table_index:
                continue
        elif location.table_index is not None and location.table_index != table.location.table_index:
            continue
        matches.append(section)
    return tuple(matches)


def _table_contexts(
    document: IngestedDocument,
    max_chars: int,
    warnings: list[str],
) -> list[_ExtractionContext]:
    contexts: list[_ExtractionContext] = []
    for table_index, table in enumerate(document.extracted_tables, start=1):
        headers = table.headers or table.column_names
        for row_index, row in enumerate(table.rows):
            row_number = (
                table.row_numbers[row_index]
                if row_index < len(table.row_numbers)
                else row_index + 1
            )
            values = [_display_cell(value) for value in row]
            source_sections = _table_sections(document, table, row_number)
            formulas_by_reference = {
                formula.cell_reference: formula for formula in table.formulas
            }
            formula_value_columns: list[tuple[int, Decimal]] = []
            for section in source_sections:
                location = section.location
                formula = formulas_by_reference.get(location.cell_reference or "")
                column_index = location.column - 1 if location.column is not None else -1
                if formula is None or not 0 <= column_index < len(values):
                    continue
                if formula.cached_value is None:
                    values[column_index] = "<formula result unavailable>"
                    continue
                formula_value = _reported_decimal(str(formula.cached_value))
                if formula_value is not None:
                    formula_value_columns.append((column_index, formula_value))

            row_items = []
            for column_index, value in enumerate(values):
                header = (
                    headers[column_index]
                    if column_index < len(headers) and headers[column_index]
                    else f"Column {column_index + 1}"
                )
                row_items.append(f"{header}={value}")

            location = table.location
            table_number = location.table_index or table_index
            source_location = SourceLocation(
                location_type="row",
                location_value=(
                    f"{table.worksheet_name}!row:{row_number}"
                    if table.worksheet_name
                    else f"table:{table_number},row:{row_number}"
                ),
                worksheet=table.worksheet_name,
                row=row_number,
                table_index=location.table_index,
                element_type="table_row",
                element_index=row_index + 1,
                element_id=location.element_id,
            )
            text = (
                f"Table {table_number}"
                + (f", worksheet {table.worksheet_name}" if table.worksheet_name else "")
                + (f"\nHeaders: {' | '.join(headers)}" if headers else "")
                + f"\nRow {row_number}: {' | '.join(row_items)}"
            )
            if len(text) > max_chars:
                warnings.append(
                    f"Table row context {table_index}:{row_number} was truncated "
                    f"to {max_chars} characters."
                )
                text = text[:max_chars]
            contexts.append(
                _ExtractionContext(
                    source_id=f"table-{table_index:03d}-row-{row_number:04d}",
                    kind="table",
                    text=text,
                    location=source_location,
                    source_sections=source_sections,
                    table_values=tuple(values),
                    formula_value_columns=tuple(formula_value_columns),
                )
            )

        if not table.rows and table.text.strip():
            location = table.location
            text = f"Table {table_index}\n{table.text}"
            if len(text) > max_chars:
                warnings.append(
                    f"Table context {table_index} was truncated to {max_chars} characters."
                )
                text = text[:max_chars]
            contexts.append(
                _ExtractionContext(
                    source_id=f"table-{table_index:03d}",
                    kind="table",
                    text=text,
                    location=location,
                )
            )

    contexts.sort(
        key=lambda context: (
            -len(_NUMBER_PATTERN.findall(context.text)),
            context.source_id,
        )
    )
    return contexts


def _split_text(value: str, max_chars: int) -> list[str]:
    if len(value) <= max_chars:
        return [value]
    chunks: list[str] = []
    start = 0
    while start < len(value):
        end = min(start + max_chars, len(value))
        if end < len(value):
            boundary = value.rfind("\n", start + max_chars // 2, end)
            if boundary <= start:
                boundary = value.rfind(" ", start + max_chars // 2, end)
            if boundary > start:
                end = boundary
        chunks.append(value[start:end].strip())
        if end >= len(value):
            break
        start = end
    return [chunk for chunk in chunks if chunk]


def _text_contexts(
    document: IngestedDocument,
    max_chars: int,
) -> list[_ExtractionContext]:
    sections = [
        section for section in document.sections
        if section.location.location_type != "cell" and section.text.strip()
    ]
    if not document.sections and document.extracted_text.strip():
        sections = [
            DocumentSection(
                text=document.extracted_text,
                location=SourceLocation(
                    location_type="section",
                    location_value="document_text",
                ),
            )
        ]

    groups: list[list[DocumentSection]] = []
    current: list[DocumentSection] = []
    current_size = 0
    for section in sections:
        page_boundary = section.location.location_type == "page"
        if current and (page_boundary or current_size + len(section.text) > max_chars):
            groups.append(current)
            current = []
            current_size = 0
        if page_boundary:
            groups.append([section])
            continue
        current.append(section)
        current_size += len(section.text) + 1
    if current:
        groups.append(current)

    contexts: list[_ExtractionContext] = []
    for group_index, group in enumerate(groups, start=1):
        combined = "\n".join(section.text.strip() for section in group if section.text.strip())
        if not combined:
            continue
        pipeline_chunks = chunk_text(
            combined,
            size=max_chars,
            overlap=0,
        )
        part_index = 0
        for pipeline_chunk in pipeline_chunks:
            for part in _split_text(pipeline_chunk, max_chars):
                part_index += 1
                contexts.append(
                    _ExtractionContext(
                        source_id=(
                            f"text-{group_index:03d}"
                            if part_index == 1
                            else f"text-{group_index:03d}-part-{part_index:02d}"
                        ),
                        kind="text",
                        text=part,
                        location=group[0].location,
                        source_sections=tuple(group),
                    )
                )

    ranked_text = rank_financial_chunks(
        [context.text for context in contexts],
        top_k=min(_MAX_TEXT_CONTEXTS, len(contexts)),
    )
    by_text: dict[str, deque[_ExtractionContext]] = defaultdict(deque)
    for context in contexts:
        by_text[context.text].append(context)
    return [by_text[text].popleft() for text in ranked_text]


def _context_batches(
    contexts: list[_ExtractionContext],
) -> list[list[_ExtractionContext]]:
    batches: list[list[_ExtractionContext]] = []
    current: list[_ExtractionContext] = []
    current_size = 0
    for context in contexts:
        added_size = len(context.text)
        if current and (
            len(current) >= _MAX_CONTEXTS_PER_REQUEST
            or current_size + added_size > _MAX_PROMPT_CONTEXT_CHARS
        ):
            batches.append(current)
            current = []
            current_size = 0
        current.append(context)
        current_size += added_size
    if current:
        batches.append(current)
    return batches


def _build_prompt(contexts: list[_ExtractionContext]) -> str:
    source_text = "\n\n".join(
        f"SOURCE_ID: {context.source_id}\n"
        f"SOURCE_LOCATION: {context.location.location_type}: "
        f"{context.location.location_value}\n"
        f"SOURCE_KIND: {context.kind}\n"
        f"CONTENT:\n{context.text}"
        for context in contexts
    )
    return f"""Extract explicitly reported financial or operating metric observations from the source excerpts below.

Discover metric names from the excerpts; do not use a fixed industry or company schema.
Return one observation for each distinct reported value. Keep repeated metrics, reporting
periods, segments, and statement types separate. Preserve the source's original metric label.
Do not calculate, convert, normalize units/currencies, infer missing values, or treat a
period/date as a metric. Include the exact source_id for each observation.
reported_value must be only the numeric text as printed, or null when the source explicitly
says the value is unavailable. Put the exact original unit and currency in their own fields.
Evidence must be an exact, contiguous quote from that source's CONTENT and include both the
original metric label and reported value, or the explicit missing-value wording. Do not cite
information outside these excerpts. When a metric name, unit, period, or table header is
ambiguous, state the ambiguity in the ambiguity field instead of silently resolving it.
Return an empty observations array when no metric is explicitly supported.

SOURCE EXCERPTS:
{source_text}
"""


def _number_tokens(text: str) -> list[tuple[str, Decimal]]:
    tokens: list[tuple[str, Decimal]] = []
    for match in _NUMBER_PATTERN.finditer(text):
        original = match.group(0)
        number = original.replace(",", "").replace("%", "")
        if number.startswith("(") and number.endswith(")"):
            number = "-" + number[1:-1]
        try:
            tokens.append((original, Decimal(number)))
        except InvalidOperation:
            continue
    return tokens


def _reported_decimal(value: object) -> Decimal | None:
    if not isinstance(value, str) or not value.strip():
        return None
    tokens = _number_tokens(value)
    if len(tokens) != 1:
        return None
    return tokens[0][1]


def _resolve_location(
    context: _ExtractionContext,
    evidence: str,
    value: Decimal | None,
) -> SourceLocation:
    normalized_evidence = _normalize(evidence)
    for section in context.source_sections:
        normalized_section = _normalize(section.text)
        if normalized_evidence and normalized_evidence in normalized_section:
            return section.location

    if context.kind == "table" and value is not None:
        matching_cells = [
            section
            for section in context.source_sections
            if any(cell_value == value for _, cell_value in _number_tokens(section.text))
        ]
        if len(matching_cells) == 1:
            return matching_cells[0].location
    return context.location


def _optional_text(item: dict[str, Any], key: str) -> str | None:
    value = item.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        return None
    return value.strip() or None


def _validate_observation(
    raw: object,
    contexts: dict[str, _ExtractionContext],
    document: IngestedDocument,
    warnings: list[str],
) -> FinancialObservation | None:
    if not isinstance(raw, dict):
        warnings.append("The model returned an observation that was not a JSON object.")
        return None

    required_fields = set(
        FINANCIAL_OBSERVATIONS_SCHEMA["properties"]["observations"]["items"]["required"]
    )
    unexpected_fields = raw.keys() - required_fields
    missing_fields = required_fields - raw.keys()
    response_shape_valid = not missing_fields and not unexpected_fields
    if missing_fields:
        warnings.append(
            "The model returned an observation missing required fields: "
            + ", ".join(sorted(missing_fields))
            + "."
        )
    if unexpected_fields:
        warnings.append(
            "The model returned unexpected observation fields: "
            + ", ".join(sorted(unexpected_fields))
            + "."
        )
    nullable_text_fields = (
        "reported_value",
        "unit",
        "currency",
        "reporting_period",
        "context",
        "statement_type",
        "segment",
        "ambiguity",
    )
    invalid_fields = [
        key
        for key in nullable_text_fields
        if key in raw and raw[key] is not None and not isinstance(raw[key], str)
    ]
    if invalid_fields:
        response_shape_valid = False
        warnings.append(
            "The model returned non-text values for fields: "
            + ", ".join(invalid_fields)
            + "."
        )

    source_id = raw.get("source_id")
    metric_name = raw.get("metric_name")
    original_label = raw.get("original_label")
    value_text = raw.get("reported_value")
    evidence = raw.get("evidence")
    ambiguity = _optional_text(raw, "ambiguity")
    if not isinstance(metric_name, str) or not metric_name.strip():
        warnings.append("An observation without a metric name was discarded.")
        return None
    if not isinstance(original_label, str) or not original_label.strip():
        warnings.append(
            f"Observation '{metric_name}' had no original reported label and was discarded."
        )
        return None

    source_context = contexts.get(source_id) if isinstance(source_id, str) else None
    valid_evidence = (
        source_context is not None
        and isinstance(evidence, str)
        and bool(evidence.strip())
        and _normalize(evidence) in _normalize(source_context.text)
        and _normalize(original_label) in _normalize(evidence)
    )
    parsed_value = _reported_decimal(value_text)
    calculated_value = False
    if value_text is not None and parsed_value is None:
        warnings.append(
            f"Observation '{original_label}' contained a non-numeric or ambiguous value."
        )
    if parsed_value is not None:
        value_token_present = any(
            token_value == parsed_value for _, token_value in _number_tokens(evidence or "")
        )
        valid_evidence = valid_evidence and value_token_present
        if source_context is not None and source_context.kind == "table":
            matching_columns = [
                column_index
                for column_index, cell in enumerate(source_context.table_values)
                if any(
                    cell_value == parsed_value
                    for _, cell_value in _number_tokens(cell)
                )
            ]
            valid_evidence = valid_evidence and len(matching_columns) == 1
            if len(matching_columns) == 1:
                calculated_value = any(
                    formula_column == matching_columns[0]
                    and formula_value == parsed_value
                    for formula_column, formula_value in source_context.formula_value_columns
                )

    if source_context is None:
        warnings.append(
            f"Observation '{original_label}' referenced an unknown source; its value is unverified."
        )
    elif not valid_evidence:
        warnings.append(
            f"Observation '{original_label}' could not be grounded in its source excerpt."
        )

    if parsed_value is not None and valid_evidence and response_shape_valid:
        value_origin = "calculated" if calculated_value else "reported"
        validation_status = "ambiguous" if ambiguity else "verified"
        final_value = parsed_value
        original_value = value_text
    elif (
        value_text is None
        and valid_evidence
        and response_shape_valid
        and _MISSING_PATTERN.search(evidence or "")
    ):
        value_origin = "missing"
        validation_status = "ambiguous" if ambiguity else "missing"
        final_value = None
        original_value = None
    else:
        value_origin = "unverified"
        validation_status = "unverified"
        final_value = None
        original_value = value_text if isinstance(value_text, str) else None
    if ambiguity:
        warnings.append(f"Observation '{original_label}' is ambiguous: {ambiguity}")

    location = (
        _resolve_location(source_context, evidence, parsed_value)
        if source_context is not None and isinstance(evidence, str) and valid_evidence
        else None
    )
    return FinancialObservation(
        metric_name=metric_name.strip(),
        original_label=original_label.strip(),
        value=final_value,
        original_value=original_value,
        unit=_optional_text(raw, "unit"),
        currency=_optional_text(raw, "currency"),
        reporting_period=_optional_text(raw, "reporting_period"),
        context=_optional_text(raw, "context"),
        statement_type=_optional_text(raw, "statement_type"),
        segment=_optional_text(raw, "segment"),
        ambiguity=ambiguity,
        value_origin=value_origin,
        validation_status=validation_status,
        source_document_id=document.document_id,
        source_document_name=document.original_filename,
        source_location=location,
        evidence=evidence.strip() if isinstance(evidence, str) else "",
    )


def _conflict_key(observation: FinancialObservation) -> tuple[str, ...]:
    return tuple(
        _normalize(value or "")
        for value in (
            observation.metric_name,
            observation.reporting_period,
            observation.unit,
            observation.currency,
            observation.statement_type,
            observation.segment,
        )
    )


def _mark_conflicts(
    observations: list[FinancialObservation],
    warnings: list[str],
) -> list[FinancialObservation]:
    grouped: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for index, observation in enumerate(observations):
        if observation.validation_status == "verified" and observation.value is not None:
            grouped[_conflict_key(observation)].append(index)

    conflicted: set[int] = set()
    for key, indices in grouped.items():
        if len({observations[index].value for index in indices}) > 1:
            conflicted.update(indices)
            metric, period, *_ = key
            warnings.append(
                f"Conflicting reported values were retained for '{metric}' "
                f"({period or 'period not stated'})."
            )

    return [
        replace(observation, validation_status="conflict")
        if index in conflicted
        else observation
        for index, observation in enumerate(observations)
    ]


def extract_financial_observations(
    report: IngestedDocument | list[str],
) -> FinancialExtractionResult:
    """Extract dynamic, source-grounded observations from a document or text chunks."""
    document = _document_from_chunks(report) if isinstance(report, list) else report
    warnings = list(document.warnings)
    table_contexts = _table_contexts(document, _MAX_CONTEXT_CHARS, warnings)
    text_contexts = _text_contexts(document, _MAX_CONTEXT_CHARS)
    contexts = table_contexts + text_contexts
    if not contexts:
        raise ValueError("The document contains no text or table contexts to extract.")

    observations: list[FinancialObservation] = []
    for batch in _context_batches(contexts):
        prompt = _build_prompt(batch)
        response_text = generate_structured_response(
            prompt,
            FINANCIAL_OBSERVATIONS_SCHEMA,
        )
        try:
            response = json.loads(response_text)
        except (json.JSONDecodeError, TypeError) as exc:
            warnings.append(f"Model returned malformed JSON: {exc}")
            continue
        if not isinstance(response, dict) or not isinstance(response.get("observations"), list):
            warnings.append("Model response did not contain an observations array.")
            continue
        if response.keys() != {"observations"}:
            warnings.append("Model response contained fields outside the extraction schema.")
            continue

        batch_contexts = {context.source_id: context for context in batch}
        for raw_observation in response["observations"]:
            observation = _validate_observation(
                raw_observation,
                batch_contexts,
                document,
                warnings,
            )
            if observation is not None:
                observations.append(observation)

    return FinancialExtractionResult(
        observations=_mark_conflicts(observations, warnings),
        errors=list(document.errors),
        warnings=warnings,
        model_name=MODEL_NAME,
    )


def extract_financial_metrics(
    chunks: IngestedDocument | list[str],
) -> FinancialExtractionResult:
    """Compatibility entry point; now returns dynamic observation records."""
    return extract_financial_observations(chunks)
