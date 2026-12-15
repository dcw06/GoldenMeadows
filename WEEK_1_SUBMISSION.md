# Week 1 Internship Submission

See [WEEKS_1_2_AUDIT.md](WEEKS_1_2_AUDIT.md) for the latest comprehensive check,
compatibility fixes, evidence and remaining limitations.

## Executive summary

Week 1 covered two objectives: building and evaluating a financial
Retrieval-Augmented Generation (RAG) chatbot, and proposing a proof-of-concept
market-intelligence toolchain for the commercial lunar-logistics sector.

Task 1 uses a downloaded S&P 500 financial dataset with 503 companies and 14
fields. The application combines FAISS document retrieval with exact pandas
analysis and a Deep Agents interface. Task 2 implements a synthetic Project
Apollo pipeline for HTML extraction, PDF-table extraction, regulatory-trend
forecasting, funding sentiment, launch-delay analysis, and payload regression.

All synthetic Task 2 records are clearly labeled. They demonstrate the
engineering workflow and must not be interpreted as real lunar-industry evidence.

## Task 1: Financial RAG chatbot

### Implementation

The chatbot loads and validates `constituents-financials.csv`, converts each
company into a citation-ready LangChain document, embeds the documents, and
indexes them in FAISS. Exact ticker resolution runs before semantic search to
avoid identifier ambiguity. A separate pandas tool evaluates the complete table
for rankings, filters, and averages because top-k vector retrieval cannot safely
answer global aggregation questions.

The Deep Agent is instructed to retrieve evidence before responding, preserve
financial units, cite the CSV filename and row number, disclose missing data, and
avoid investment advice. A deterministic offline mode provides reproducible
answers when an OpenAI API account is unavailable.

### Evaluation

| Question | Expected evidence | Result |
|---|---|---|
| Largest market capitalization | Nvidia (NVDA) | Pass |
| Highest reported dividend yield | Conagra Brands (CAG) | Pass |
| Apple price, P/E ratio, and market cap | Apple (AAPL) | Pass |
| Retrieve Apple sector | Technology Hardware, Storage & Peripherals | Pass |

Verified 28 September 2026: **4/4 live answers** returned the expected facts and
CSV citations, including one explicitly requested retrieval-tool question. The
previous quota failure did not recur. Local checks passed **3/3 numerical/citation
cases** and **11/11 structured-tool cases**. Across six ticker/name queries, hash
retrieval hit@5 was **4/6**, improving to **5/6** with exact ticker resolution;
“Nvidia” by name still missed. These small samples do not establish general chatbot
accuracy. Saved responses, tool calls and dataset hashes are in `evaluation/`.

Task 1 artifacts:

- `finance_rag.py`
- `constituents-financials.csv`
- `TASK_1_REPORT.md` and two-page `TASK_1_REPORT.pdf`
- `evaluate_finance.py` and `evaluation/`
- `README.md`

## Task 2: Project Apollo market-intelligence toolchain

### Collection and extraction

The proof of concept extracts eight structured funding announcements from a
synthetic HTML page. Fields include company, announcement date, funding amount,
funding round, text, and source file. It also creates and extracts four rows from
a synthetic PDF table, preserving the filename, page number, and extraction
method for every row.

The recommended production collection stack is:

- Requests and BeautifulSoup for static pages
- Scrapy for scheduled crawling and standardized item pipelines
- Playwright only for content that genuinely requires JavaScript execution
- Docling for complex PDF layouts, tables, and OCR
- pandas and SQLite for validation and normalized storage

Collection must comply with source terms, robots directives, rate limits, and
access controls. The system must not bypass CAPTCHAs or anti-bot protections.

### Predictive analytics

The quarterly regulatory-mention model used the first 12 quarters for training
and the final four for chronological testing. The linear trend achieved an MAE of
**0.93 mentions**, outperforming the last-training-value baseline MAE of **2.25**.
Both models use the same cutoff and forecast all four held-out quarters without observing them. Because mentions are counts, Poisson or negative-binomial models should be
evaluated on real data.

The requested `Payload_kg` versus `Year` regression achieved synthetic R² of
**0.819** and a fitted trend of **113.1 kg/year**. The sentiment-delay experiment
produced Spearman rho of **−0.880** in eight fictional matched records. This
association is intentionally presented as a pipeline check rather than causal or
market evidence.

Task 2 artifacts:

- `project_apollo/TASK_2_REPORT.md`
- `project_apollo/TOOL_COMPARISON.md` (source-linked comparison, including PyCaret)
- `project_apollo/Tool_Evaluation_Completed.xlsx`
- `project_apollo/Project_Apollo_Completed.ipynb`
- `project_apollo/apollo_analysis.py`
- `project_apollo/sample_data/`
- `project_apollo/outputs/`

## Conclusions

The Week 1 work establishes two reusable patterns. The financial chatbot combines
semantic retrieval with structured computation so that narrative lookup and exact
financial analysis use appropriate tools. Project Apollo separates immutable raw
sources, provenance-aware extraction, normalized analytical tables, and
chronologically evaluated models.

The next phase should prioritize labeled real data and extraction quality before
model complexity. Recommended success criteria are at least 95% required-field
completeness, 100% source traceability, duplicate rate below 2%, and documented
performance against naive baselines.

## Reproduction

```bash
# Run from the extracted project directory.
source .venv/bin/activate

# Task 1
python finance_rag.py --test
python evaluate_finance.py
# Optional: repeat the live evaluation (uses API access)
python evaluate_finance.py --live

# Task 2
python project_apollo/apollo_analysis.py
cd project_apollo
../.venv/bin/python -m pytest -q
```

## Submission scope

The original employer workbook template, starter notebook and RAG query attachment
were not present. The local completed workbook/notebook and documented questions
serve as substitutes. Apollo inputs are synthetic; live crawling, complex PDF/OCR,
AutoML, database storage and real-market validation remain proposed. The notebook's
six Python cells were executed in a shared namespace and saved with outputs; a
Jupyter kernel was not used. See the comparison for tested versus researched tools.
