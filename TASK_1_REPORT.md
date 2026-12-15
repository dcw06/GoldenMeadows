# Task 1: Financial GenAI Chatbot with RAG

Week 1 experiment, verified 28 September 2026.

## Objective and data

The prototype uses LangChain, Deep Agents, FAISS and pandas to answer questions
about the local `constituents-financials.csv`: 503 company rows and 14 fields.
Fields cover ticker, company, sector, valuation metrics and SEC links. This is a
local snapshot; its original download URL, observation date and licensing are not
recorded in the workspace. Values are evidence about this file, not current market
quotes. The `Sector` column contains granular industry labels.

Numeric fields are converted with pandas; missing values remain missing. Price is
absent for 18 rows, P/E for 45, and dividend yield for 104. There are 319 missing
numeric cells overall. Calculations exclude only rows missing the requested metric,
and descriptions display “not reported.” Dividend yield is stored as a decimal.

## Retrieval and processing

The design follows the indexing, retrieval and synthesis pattern in the supplied
[LangChain RAG guide](https://docs.langchain.com/oss/python/langchain/rag), now a
Deep Agents tutorial. Each company row becomes one natural-language Document; no
additional splitting is needed for these short records. Metadata retains the CSV
filename, physical row number, ticker, company and SEC link for citations.

Deterministic token-hash vectors are indexed in FAISS for an API-free retrieval
baseline. These capture lexical overlap and hash collisions, not learned semantic
meaning. Exact ticker matches are placed before vector matches. The
`search_company_facts` tool returns retrieved descriptions and source rows.
Optional API embeddings exist in the code but were not tested in this evaluation.

The separate `analyze_financial_data` tool performs full-table lookups, rankings,
filtering and averages. A top-five similarity search cannot determine a global
maximum, so numerical questions must use this structured path. The live
`gpt-4.1-mini` agent selects a tool and generates an answer from its evidence.
The prompt requires citations, units, missing-data disclosure and snapshot context.
Offline mode produces fixed-format answers without any language-model generation.

## Experiments and measured accuracy

Four live questions were checked against the CSV. Saved answers and tool names are
in `evaluation/live_results.json`; the dataset hash identifies the tested snapshot.

- Largest market cap: Nvidia, $5,009,871,732,736, row 352 — correct.
- Highest reported dividend yield: Conagra Brands, 8.52%, row 121 — correct.
- AAPL price, P/E and market cap: $333.02, 38.9042 and $4,891,182,891,008,
  row 41 — correct.
- Retrieve AAPL’s sector: “Technology Hardware, Storage & Peripherals,”
  row 41 — correct, using `search_company_facts` as explicitly requested.

Live answers passed **4/4** checks for expected facts, source filename/row and
evidence-tool use. The three numerical questions used structured analysis; the
fourth exercised retrieval and generation. Numerical grading permits rounding to
two decimal places; company name or ticker is accepted. These simple checks and
manual inspection establish correctness only for these four questions, not general
chatbot accuracy. The retrieval question explicitly names the tool, so it does not
test autonomous tool selection. A previously recorded quota failure did not recur.

Separate offline checks passed **3/3** numerical/citation cases and **11/11**
structured-tool cases covering extrema, missing-value-aware averages, absent
tickers and missing metrics. Six lookup queries used three tickers and three company
names. Pure hash retrieval found the expected company in the top five for **4/6**
queries (66.7%); adding exact ticker resolution improved this to **5/6** (83.3%).
The name-only query “Nvidia” still missed. Results are in
`evaluation/offline_results.json`; this lookup hit rate is separate from answer accuracy.

## Findings and next steps

The prototype demonstrates a working retrieval-to-generation path with auditable
citations and exact numerical analysis. The clearest weakness is name-only hash
retrieval. Next, benchmark learned embeddings and company-name resolution, expand
to at least 20 independently labeled questions, and test ambiguous, unanswerable
and historical requests. Hash lookup, numerical correctness and generated-answer
grounding should remain separate metrics. No historical-price analysis, production
freshness guarantee or broad hallucination evaluation has been demonstrated.

Reproduce with `python evaluate_finance.py` for local checks and
`python evaluate_finance.py --live` for provider-backed evaluation using the
configured API key. Live results can vary and require API access.
