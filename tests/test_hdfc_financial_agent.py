from agents.financial_agent import extract_financial_observations
from ingestion.report_io import ingest_document


def main():
    report_path = "data/reports/HDFC_quarter_report.pdf"
    document = ingest_document(report_path)

    print(f"Extracted characters: {len(document.extracted_text)}")
    print("\nExtracting source-grounded financial observations...")
    result = extract_financial_observations(document)

    for observation in result.observations:
        location = observation.source_location
        location_text = (
            f"{location.location_type}: {location.location_value}"
            if location is not None
            else "source location unverified"
        )
        print(
            f"\n{observation.original_label}: {observation.original_value} "
            f"{observation.unit or ''} "
            f"[{observation.reporting_period or 'period not stated'}]"
        )
        print(f"Status: {observation.validation_status}")
        print(f"Source: {location_text}")
        print(f"Evidence: {observation.evidence}")

    for warning in result.warnings:
        print(f"Warning: {warning}")


if __name__ == "__main__":
    main()
