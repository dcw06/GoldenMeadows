# Project Apollo Phase 1 — Task 2 Comparative Analysis

## Executive summary

This proof of concept demonstrates a reproducible pipeline for collecting, structuring,
and analyzing fragmented commercial lunar-logistics information. Because the sources
named in the brief are simulated, all records in this local demonstration are
synthetic. The original workbook template and starter attachments were not found;
the local fixtures and completed files are substitutes. These records
validate the engineering approach but do not
support real investment or market conclusions.

The recommended Phase 1 stack is **Requests/BeautifulSoup** for static pages,
**Scrapy** for scheduled crawling, **Playwright** only for JavaScript-dependent pages,
**Docling** for PDF layout/table/OCR extraction, **pandas + SQLite** for the structured
data layer, and **scikit-learn** for transparent baselines. Prophet and Optuna should
be added only after sufficient history and a defensible baseline exist.

## Scraping and document-processing evaluation

The source-linked [tool comparison](TOOL_COMPARISON.md) is part of this report and
compares setup, strengths, limitations, cost drivers and evidence status, including
PyCaret, Prophet, Optuna, Firecrawl and Diffbot. Workbook scores are subjective
Phase 1 suitability judgments, not measured cross-tool benchmarks.

The HTML prototype extracted **8 of 8**
funding announcements, including company, date, round, amount, text, and source file.
Dollar amounts were normalized to numeric USD values. The parser uses stable semantic
selectors and raises an error when no cards are found rather than silently producing
an empty dataset.

The PDF prototype extracted **4 of 4**
table rows from a generated text-based industry-report fixture. Each normalized row
preserves the PDF filename, page number, and extraction method. This verifies the
provenance pattern cheaply; scanned or layout-heavy production reports should be
benchmarked with Docling/OCR and manually labeled tables.

Static HTML should be attempted with Requests and BeautifulSoup first. Scrapy adds
concurrency, retry handling, item pipelines, and feed exports; an external scheduler
can run recurring crawls.
Playwright is appropriate only when the required data genuinely depends on client-side
JavaScript. The system should respect terms of service, robots directives, rate limits,
and access controls; it should not bypass CAPTCHAs or anti-bot protections.

For PDFs, start with direct text extraction on digital documents and use Docling when
layout, OCR, or table structure is required. Every extracted field should retain source
URL/file, page number when applicable, retrieval timestamp, extraction method, and a
confidence or validation status. Raw source files should be stored alongside normalized
records so analysts can audit AI-assisted extraction.

## Predictive analytics results

### Regulatory mention forecasting

A linear trend was trained on the first 12 quarters and evaluated on the final four
quarters. Its chronological holdout MAE was **0.93 mentions**,
compared with **2.25 mentions** for a baseline repeating the
last training observation. Both models use only the first 12 quarters; neither
receives observations from the holdout. This is a fixed-origin four-step backtest.
This comparison is more informative than reporting training fit. Mentions are count
data, so a Poisson or negative-binomial model should also be evaluated when real data
is available. The input is a synthetic, pre-aggregated count series; extracting
mentions from regulatory documents has not been implemented. On real documents,
deduplicate filings, count the phrase under a documented normalization rule, retain
publication dates, and report mentions per document alongside raw counts so changes
in collection volume are not mistaken for regulatory shifts.
Prophet is reasonable only if the series becomes long enough to identify
trend or seasonality.

### Funding sentiment and launch timing

A transparent lexicon baseline assigned scores from -1 to 1 and matched announcements
to each company's first manifest mission. The synthetic sample produced a Spearman
correlation of **-0.880** between sentiment and delay days
(p = **0.004**). This is a pipeline check, not evidence of a
causal relationship: only 8 fictional matched companies are
included, and sentiment, funding, company maturity, mission complexity, and provider
availability are confounded. This join is retrospective, not a prospective forecast:
production analysis must select a mission scheduled after the announcement, retain
the manifest version available on that date, and treat unlaunched missions as
censored rather than inventing actual dates. The lexicon does not understand
negation, financial context, or promotional language.

### Payload baseline

The requested ordinary least-squares model of `Payload_kg` versus `Year` achieved
in-sample R² = **0.819**, with a fitted trend of
**113.1 kg/year**. This descriptive synthetic result verifies
the starter workflow. A production model would need launch vehicle, destination,
mission class, customer type, and schedule status, plus chronological validation.

## Recommended architecture and controls

1. Land immutable raw HTML/PDF/API responses with timestamps and checksums.
2. Extract normalized records through source-specific adapters.
3. Validate types, required fields, duplicates, date logic, and currency units.
4. Store structured data in SQLite initially, then PostgreSQL as volume grows.
5. Create quarterly mention, funding-event, and launch-event analytical tables.
6. Version features and models; evaluate against naive chronological baselines.
7. Publish charts with source links, uncertainty, and data-quality warnings.

The key operational risks are source drift, duplicated announcements, OCR/table errors,
entity-resolution mistakes, revised launch dates, survivorship bias, and overfitting a
very small market. Human review should be required for low-confidence extractions and
all consequential forecasts.

## Phase 1 recommendation

Proceed with the open-source stack above for a four-week prototype. Success should be
defined as extraction accuracy and provenance coverage—not forecast sophistication:
at least 95% required-field completeness on a labeled sample, 100% source traceability,
duplicate rate below 2%, and reproducible chronological backtests. Evaluate managed
services such as Firecrawl or Diffbot only as benchmarks against measured engineering
cost and extraction accuracy.
