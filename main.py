import argparse
from pathlib import Path

from ingestion.report_io import (
    load_report_text,
    chunk_text,
    rank_financial_chunks,
)


def main():
    parser = argparse.ArgumentParser(
        description="Load an earnings report and extract financially relevant chunks."
    )
    parser.add_argument(
        "report_path",
        help="Path to the earnings report PDF, TXT, or MD file",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of financially relevant chunks to display (default: 3)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=3000,
        help="Maximum target chunk size in characters (default: 3000)",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=200,
        help="Character overlap between chunks (default: 200)",
    )

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    if args.chunk_size < 1:
        parser.error("--chunk-size must be at least 1")
    if not 0 <= args.overlap < args.chunk_size:
        parser.error("--overlap must be >= 0 and less than --chunk-size")

    report_path = Path(args.report_path)

    try:
        # Step 1: Load and extract report text
        print("\n[1/3] Loading earnings report...")
        text = load_report_text(report_path)
        print(f"Report: {report_path}")
        print(f"Extracted characters: {len(text):,}")

        # Step 2: Split the report into chunks
        print("\n[2/3] Splitting report into chunks...")
        chunks = chunk_text(
            text,
            size=args.chunk_size,
            overlap=args.overlap,
        )
        print(f"Total chunks created: {len(chunks)}")

        if not chunks:
            print("No chunks were generated.")
            return

        # Step 3: Rank chunks by financial relevance
        print("\n[3/3] Ranking financial chunks...")
        ranked_chunks = rank_financial_chunks(
            chunks,
            top_k=min(args.top_k, len(chunks)),
        )

        # Display results in document order
        for i, chunk in enumerate(ranked_chunks, start=1):
            print("\n" + "=" * 80)
            print(f"FINANCIAL CHUNK {i}")
            print("=" * 80)
            print(chunk)

        # Save selected chunks for downstream AI processing
        output_path = report_path.with_name(
            f"{report_path.stem}_financial_chunks.txt"
        )

        with output_path.open("w", encoding="utf-8") as file:
            for i, chunk in enumerate(ranked_chunks, start=1):
                file.write(f"\n{'=' * 80}\n")
                file.write(f"FINANCIAL CHUNK {i}\n")
                file.write(f"{'=' * 80}\n")
                file.write(chunk + "\n")

        print(f"\nSelected chunks saved to: {output_path}")

    except (FileNotFoundError, ValueError) as exc:
        print(f"\nError: {exc}")


if __name__ == "__main__":
    main()
