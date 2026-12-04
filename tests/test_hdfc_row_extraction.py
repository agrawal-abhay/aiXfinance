
from ingestion.report_io import load_report_text


def inspect_row(text: str, label: str, pattern: str):

    lines = text.splitlines()

    for i, line in enumerate(lines):

        if pattern.lower() in line.lower():

            print(f"\n{'=' * 60}")
            print(f"SEARCH: {label}")
            print(f"LINE NUMBER: {i + 1}")

            # Print the matched line and next 3 lines
            for j in range(i, min(i + 4, len(lines))):
                print(f"{j + 1}: {lines[j]}")

            return

    print(f"\nCould not find: {label}")


def main():

    text = load_report_text(
        "data/reports/HDFC_quarter_report.pdf"
    )

    inspect_row(text, "Interest earned", "Interest earned")
    inspect_row(text, "Total income", "Total Income")
    inspect_row(text, "Interest expended", "Interest expended")
    inspect_row(text, "Net profit", "Net Profit for the period")
    inspect_row(text, "Deposits", "Deposits")
    inspect_row(text, "Advances", "\nAdvances ")


if __name__ == "__main__":
    main()
