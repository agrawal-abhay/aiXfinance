
from models.llm import generate_response


def analyze_report(chunks: list[str]) -> str:
    """
    Analyze financially relevant earnings report chunks
    and generate a structured financial summary.
    """

    if not chunks:
        raise ValueError("No financial chunks provided for analysis.")

    report_text = "\n\n".join(chunks)


    
    prompt = f"""
You are an objective financial analyst.

Analyze the earnings report sections provided below.

STRICT RULES:
1. Use only facts present in the input.
2. Never invent numbers or explanations.
3. Do not repeat the same fact in multiple sections unnecessarily.
4. Never classify positive business developments as negative.
5. A decline in a financial metric should be identified as a concern,
   but do not assume its cause.
6. Clearly distinguish facts from interpretations.
7. If information is unavailable, say so.

CLASSIFICATION GUIDANCE:
- Revenue growth: Generally positive.
- Net profit growth: Generally positive.
- Net interest income growth: Generally positive.
- Net interest margin decline: Generally negative.
- Healthy loan growth expectations: Generally positive.
- These classifications must not override contradictory evidence.

OUTPUT FORMAT:

1. KEY FINANCIAL RESULTS
List reported figures and changes.

2. POSITIVE DEVELOPMENTS
List positive developments with supporting evidence.

3. NEGATIVE DEVELOPMENTS
List negative developments with supporting evidence.

4. RISKS AND CONCERNS
Mention only risks supported by the report.

5. MANAGEMENT OUTLOOK
Summarize management expectations.

6. OVERALL ASSESSMENT
Give a balanced conclusion using the available evidence.

Avoid unnecessary repetition. Keep the answer concise.

EARNINGS REPORT:
{report_text}
"""


    analysis = generate_response(prompt)

    return analysis
