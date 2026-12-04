
from agents.report_agent import analyze_report


sample_chunks = [
    """
    HDFC Bank reported revenue growth of 12% year-on-year.
    Net profit increased by 8% compared to the previous year.
    Net interest income grew by 10%.
    The bank's net interest margin declined slightly.
    Management expects loan growth to remain healthy.
    """
]

if __name__ == "__main__":
    result = analyze_report(sample_chunks)

    print("\n========== REPORT ANALYSIS ==========\n")
    print(result)
