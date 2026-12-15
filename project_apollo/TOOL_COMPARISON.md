# Project Apollo: tool comparison and research references

Reviewed 28 September 2026. This comparison accompanies [TASK_2_REPORT.md](TASK_2_REPORT.md).
Capabilities below are drawn from official documentation; recommendations and suitability
scores are project judgments. Only the tools marked **tested** were exercised locally.
No simulated domain was treated as a live source, and no vendor accuracy or cost benchmark
was performed. Open-source options still incur compute, storage and maintenance costs.

## Collection and extraction

| Tool / official source | Strength for Apollo | Limitation and cost driver | Evidence and decision |
|---|---|---|---|
| [BeautifulSoup](https://www.crummy.com/software/BeautifulSoup/bs4/doc/) with an HTTP client | Explicit selectors for funding amount, date and company in static HTML | Cannot execute JavaScript; each source needs parsing rules and change monitoring | **BeautifulSoup tested** on 8 local cards; start here. HTTP fetching remains proposed. |
| [Scrapy](https://docs.scrapy.org/en/latest/) | Crawling, request scheduling, middleware and item pipelines | More setup than a single-page parser; JavaScript needs a separate browser integration; an external scheduler runs recurring jobs | Research only; add for recurring multi-source ingestion. |
| [Playwright](https://playwright.dev/python/docs/intro) | Browser automation for dynamically rendered pages | Browser installation, memory, page latency and selector maintenance | Research only; targeted fallback for JavaScript sources. |
| [Selenium](https://www.selenium.dev/documentation/webdriver/) | Established WebDriver browser automation | Browser/driver management and explicit synchronization add work | Research only; reasonable if the team already uses Selenium. Prefer one browser stack. |
| [pypdf](https://pypdf.readthedocs.io/en/stable/user/extract-text.html) | Lightweight digital PDF text extraction | No OCR; text order does not reliably preserve arbitrary table structure | **Tested** on a generated pipe-delimited PDF (4 rows); this is not a complex-table benchmark. |
| [Docling](https://docling-project.github.io/docling/) | Layout, table structure and OCR support; local execution | Model downloads, compute and document-specific validation | Research only; preferred candidate for the report PDFs, subject to a labeled benchmark. |
| [Unstructured](https://docs.unstructured.io/open-source/introduction/overview) | Partition heterogeneous documents into typed elements | Dependencies and OCR/layout strategy affect effort and quality; hosted options have separate costs | Research only; benchmark against Docling if formats extend beyond PDFs. |
| [Firecrawl](https://docs.firecrawl.dev/introduction) | Web scraping/crawling into Markdown or structured content for AI workflows | Hosted usage cost, service dependency and validation of extracted fields | Research only; optional comparison when source-specific adapter work becomes expensive. |
| [Diffbot](https://www.diffbot.com/docs/) | Managed page extraction and structured entities | Commercial API dependency; coverage must be tested on niche regulatory and lunar pages | Research only; optional vendor benchmark, not a Phase 1 dependency. |

For `newspaceventures.com/blog` (simulated), begin with a static parser and add a browser
only if needed. For `spaceregulations.gov` (simulated), design a Scrapy adapter around
filing identifiers, publication dates, text and source links. For
`lunarindustryalliance.org` (simulated), retain original PDFs and benchmark Docling
against labeled table cells. Where access is blocked, use permitted feeds, APIs or
downloads; use backoff and caching rather than circumventing access controls.

LLM-assisted extraction can map varied wording into a schema (company, date, USD amount,
funding round). It should return supporting text spans/page references and null for
missing fields. Validate dates, currency, totals and duplicates deterministically, and
review unsupported fields. A plausible generated number is not evidence. Compare field
precision/recall, table-cell accuracy, provenance coverage, runtime and cost per document
on the same manually labeled sample before adopting it.

## Analytics

| Tool / official source | Strength for Apollo | Limitation and cost driver | Evidence and decision |
|---|---|---|---|
| [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) | Explicit baseline models and chronological splits | Feature engineering and model choice remain manual; complex search can overfit short series | **LinearRegression tested** for mentions and payload; core Phase 1 baseline. |
| [Prophet](https://facebook.github.io/prophet/docs/quick_start.html) | Configurable trend and seasonal forecasting | Sparse quarterly counts provide little seasonal evidence; intervals need validation and forecasts may violate count constraints | Research only; defer until more real history exists. |
| [PyCaret time series](https://pycaret.readthedocs.io/en/latest/api/time_series.html) | Low-code model comparison with forecasting horizons and expanding/rolling folds | Broad dependency environment; many candidate models can overfit a tiny sample | Research only; isolated environment and a locked chronological holdout. |
| [Optuna](https://optuna.readthedocs.io/en/stable/) | Automated hyperparameter search for an explicit objective | Not a forecasting model; trial count costs compute and repeated tuning can leak holdout information | Research only; add after a baseline and training-only temporal validation are established. |
| Transparent sentiment lexicon (local code) | Auditable positive/negative term counts | Misses negation and domain context; promotional releases skew scores | **Tested** on 8 synthetic funding texts; compare with human labels before using a domain model. |

PyCaret integration: create a quarterly PeriodIndex, reserve the final four quarters,
then use `TSForecastingExperiment.setup` on the training series with `fh=4`,
`fold_strategy='expanding'` and a fixed `session_id`. Compare models by MAE within
training folds; evaluate the chosen model once on the untouched holdout. A separate
`RegressionExperiment` can compare payload models using `Payload_kg` as target and
`Year` as predictor, chronological splits, and no shuffled folds. This is an integration
proposal; PyCaret was not installed or benchmarked in this environment.

For Goal 1, compare count forecasts with a last-observation baseline from the same
cutoff, report MAE and forecast intervals, and track document-normalized mention rates.
For Goal 2, align funding events with the manifest known at announcement time; correlate
sentiment with subsequent delay and report matched/missing/censored counts. Repeated
events from the same company require company-aware uncertainty estimates. The local
retrospective Spearman correlation is only a synthetic workflow check.

## Phase 1 decision

Use BeautifulSoup plus an HTTP client for static sources; add Scrapy as crawling grows,
Playwright for essential dynamic pages, and Docling after PDF validation. Use pandas
and a proposed SQLite store for normalized data, immutable files for raw evidence,
and scikit-learn plus a transparent sentiment baseline for analysis. Storage, live
crawling, OCR and AutoML remain proposed. Start with a shared labeled extraction set
and temporal baselines before paying for managed extraction or model search.

Workbook scores mean: 5 = core Phase 1 fit, 4 = strong conditional fit, 3 = optional
benchmark, 2 = weak fit, 1 = unsuitable. Setup, scalability and auditability ratings
are qualitative estimates. They are not measured rankings across unlike tool categories.
