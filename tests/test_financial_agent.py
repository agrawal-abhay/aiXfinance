
from agents.financial_agent import extract_financial_observations


# Synthetic data for testing — NOT actual HDFC Bank results
sample_chunks = [
    """
    Financial performance comparison:

    Revenue increased from Rs. 100 crore in FY2024
    to Rs. 112 crore in FY2025, representing growth of 12%.

    Net profit increased from Rs. 40 crore to Rs. 44 crore,
    representing growth of 10%.

    Net interest income increased from Rs. 50 crore
    to Rs. 55 crore, representing growth of 10%.

    Net interest margin declined from 3.5% to 3.3%.

    Advances increased from Rs. 1000 crore to Rs. 1150 crore,
    representing growth of 15%.

    Deposits increased from Rs. 1200 crore to Rs. 1320 crore,
    representing growth of 10%.
    """
]


def main():
    print("\nExtracting source-grounded financial observations...\n")
    result = extract_financial_observations(sample_chunks)

    for observation in result.observations:
        print(
            f"{observation.original_label}: {observation.original_value} "
            f"{observation.unit or ''} [{observation.reporting_period or 'period not stated'}] "
            f"({observation.validation_status})"
        )
        print(f"Evidence: {observation.evidence}")

    for warning in result.warnings:
        print(f"Warning: {warning}")


if __name__ == "__main__":
    main()
