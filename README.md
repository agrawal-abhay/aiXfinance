# AIxFinance

AIxFinance is a local-first research application for listed companies and Indian IPOs. IPO research runs through a separate `src/ipo` package and `run_ipo_workflow()` entry point; it does not replace or alter the existing listed-company `run_workflow()` pipeline.

## Run the application

From the project root on Windows:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The sidebar includes three IPO pages:

- **IPO Discovery** imports and filters an official normalized IPO JSON snapshot.
- **IPO Research** accepts issue metadata, DRHP/RHP/prospectus files, sourced peers, and official subscription observations.
- **IPO Results** shows stage status, evidence, assessment, and PDF/JSON exports.

Uploaded documents are staged in a temporary local directory for the workflow run. They are not added to JSON exports or retained by the IPO workflow.

## IPO workflow

The independent IPO pipeline reuses the existing document ingestion, financial extraction and normalization, deterministic financial calculations, qualitative analysis, market provider, local Ollama integration, and report dependencies. Its IPO-specific modules provide:

- Typed issue, provenance, source-reference, financial-profile, peer, valuation, scenario, subscription, assessment, and workflow models.
- Separate discovery and subscription provider interfaces.
- Conservative peer screening and compatible P/E, P/B, EV/EBITDA, and EV/Sales calculations.
- Optional DCF with explicit conservative/base/optimistic inputs; it is not calculated by the LLM.
- EIP (Estimated IPO Premium) calculations from supported modeled fair values and supplied issue prices.
- A deterministic cross-source synthesis that separates reported data, calculations, interpretation, and uncertainty.
- A categorical evidence-based assessment. It does not generate buy/sell/hold recommendations.

Run the workflow from Python with `from ipo.workflow import run_ipo_workflow`, `IPOWorkflowInput`, and `IPOWorkflowConfig` from `ipo.models`.

### Exchange discovery limitation

The default NSE and BSE adapters currently return **unavailable**. No live exchange IPO or subscription endpoint has been verified or configured, and the application does not scrape exchange websites. These adapters accept injected official transports or normalized snapshots, but the application makes no claim of live exchange integration.

For discovery, import an official normalized JSON snapshot with a source reference:

```json
{
  "source_reference": "OFFICIAL_SOURCE_URL_OR_REFERENCE",
  "issues": [
    {
      "ipo_id": "OFFICIAL_ISSUE_IDENTIFIER",
      "company_name": "COMPANY_NAME",
      "board": "mainboard",
      "status": "upcoming",
      "issue_type": "fresh_issue",
      "currency": "INR",
      "issue_size": {
        "amount": "REPORTED_AMOUNT",
        "currency": "INR",
        "unit": "REPORTED_UNIT"
      }
    }
  ]
}
```

Select the exchange separately on the discovery page; it is not inferred from a row. The importer leaves absent fields unset. Scalar money amounts are retained with an unknown unit; the importer does not assume rupees, lakhs, or crores. A separate `source_url` may be included when it differs from the required `source_reference`.

Manual issue entry is available in **IPO Research** when an official feed is unavailable. Use exchange-sourced or company-filed references where possible. Manually entered values remain unverified/partially verified and missing values stay missing.

### Peer and subscription inputs

Peer data can be supplied as a JSON array in **IPO Research**. Every peer requires a `source_reference`; data should include the selected company’s industry/business model, the peer’s native currency, unit, period/as-of date, and actual reported financial values. The workflow excludes material industry, business-model, or currency mismatches; it does not normalize currencies.

Subscription inputs can be imported as either:

- JSON containing `source_reference` and timestamped `observations` with category and reported multiple or bid/offered shares; timestamps must include a timezone.
- An official CSV with `category,subscription_multiple,shares_offered,shares_bid,observed_at` headers and a source URL/reference.

Historical observations are retained and imported snapshots are marked partially verified because the application does not authenticate the supplied source. Conflicting latest values are surfaced instead of silently selected. Partially verified observations remain visible but do not drive the verified subscription-demand assessment. No subscription values are supplied when source data are unavailable.

### Valuation and EIP

Relative methods use only compatible, sourced peer multiples and a selected, validated issuer financial observation. EV-based methods require matching debt and cash. Fresh-issue proceeds are added to issuer equity; OFS proceeds are not. Valuation requires a known issue currency, supported units, compatible period/scope, and post-issue share count.

DCF is optional and requires complete, distinct conservative/base/optimistic assumptions. Rates are decimals (for example `0.10` means 10%). The interface validates bounds and ordering and reports unavailable scenarios rather than filling missing assumptions.

The displayed EIP label is **“AIxFinance Estimated IPO Premium — not actual grey-market GMP.”** EIP is the difference between supported modeled fair value and a supplied issue-price basis. It is not a market quote, does not use external GMP data, and is not an investment recommendation.

## Local model and privacy

The IPO workflow reuses the project’s existing local Ollama-backed analysis integration. `IPOWorkflowConfig.local_llm_enabled` controls financial extraction, qualitative extraction, and whether the existing synthesis engine may use Ollama. When disabled, model-dependent extraction stages are explicitly marked unavailable; no cloud fallback or guessed data is used. Offline tests disable/mock external model execution. No paid LLM or cloud dependency has been added. Market data retrieval is optional and uses the existing market provider; enabling it may contact that provider.

## Tests and checks

Run tests with the project virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m compileall -q src
```

IPO unit and workflow tests are offline and use fixture snapshots/providers. They do not prove live exchange, market-data, or Ollama integrations.

## Known limitations

- Live NSE/BSE discovery and subscription integrations are not configured.
- The application does not scrape for, import, or claim actual grey-market GMP.
- Financial and peer comparisons require compatible disclosed periods, scopes, currencies, and units; currency conversion is intentionally out of scope.
- DCF results depend on user-supplied assumptions and are unavailable when required historical inputs or assumptions are missing.
- Manual, imported, or incomplete data are not represented as independently verified.
- The market-environment series is contextual only; coincident dates do not establish that an event caused a price movement.
- The IPO workflow is focused on India and does not provide investment recommendations or store IPO results in a database.
