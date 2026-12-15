# Comprehensive audit: Weeks 1 and 2

Audited 28 September 2026 against the assignment text, implementation, supplied files,
generated deliverables and recorded experiments.

## Overall assessment

**Week 1 meets the requested proof-of-concept and research deliverables, with disclosed
data/template limitations. Week 2 has a working end-to-end simulated prototype and
the requested evaluation, but the supplied corpus is incomplete and the RAG answers
are not consistently reliable. The pipeline is not ready for an unattended production
deployment.** These distinctions should remain visible in the submission.

All **12 local audit groups passed**, including **27 regression tests**, fresh Apollo
execution, genuine FinBERT inference in two scheduled cycles, model-file hashes and
SQLite integrity. Passing implementation tests does not mean all model answers are
correct. The saved Week 2 answer review remains **2 satisfactory, 4 partial, 1 failed**.

Evidence: [machine-readable audit results](audit/results.json), [test log](audit/pytest.log),
and [repeatable audit script](audit_week1_week2.py). Live answers from the earlier
evaluation were inspected; no new paid API evaluation was run during this audit.
The audit does not verify current provider quota or availability.

## Week 1 requirement coverage

| Assignment requirement | Assessment | Evidence and qualification |
|---|---|---|
| Experiment with an open-source GenAI/RAG framework | Complete | LangChain/Deep Agents application with FAISS and tool-based evidence retrieval. The framework is open source; the generation model is an API service. |
| Use sample financial data | Complete with provenance limitation | 503-row, 14-column financial snapshot; numeric cleaning and missing values handled. Original download URL, observation date and license are not recorded. |
| Explain retrieval and processing | Complete | [Task 1 report](TASK_1_REPORT.md) describes row documents, hash vectors, exact identifiers, structured calculations and citations. Hash vectors are lexical features, not learned semantic embeddings. |
| Evaluate finance-related answers | Complete, small evaluation | Saved live answers: 4/4 on the selected questions. Fresh local numerical/citation checks: 3/3; structured-tool checks: 11/11. Hash hit@5: 4/6; hybrid hit@5: 5/6. These are separate measures. |
| Brief 1–2-page RAG report | Complete | [Two-page PDF](TASK_1_REPORT.pdf) inspected and currency rendering corrected. |
| Compare static/dynamic scraping and PDF extraction tools | Complete as research | [Tool comparison](project_apollo/TOOL_COMPARISON.md) and [13-tool workbook](project_apollo/Tool_Evaluation_Completed.xlsx). Browser/OCR/vendor capabilities are researched, not measured locally. |
| Address dynamic pages and anti-bot challenges | Complete as design research | Browser fallback, rate limits, permitted APIs/feeds and access restrictions are discussed. No simulated domain was represented as successfully scraped online. |
| Extract funding amount/date from sample HTML | Complete on substitute fixtures | Fresh run extracts eight announcements; normalization, dates and source names are retained. |
| Demonstrate PDF data extraction | Complete on a narrow fixture | Four rows extracted from a generated text PDF. This does not establish accuracy on scanned or complex real-world tables. |
| Forecast quarterly “lunar propellant” mentions | Complete as a modeling simulation | Chronological holdout: linear MAE 0.9324 versus fixed-origin naive MAE 2.25. Counts are supplied synthetic aggregates; a regulatory-document counting pipeline is not implemented. Week 1 asked for tool research, not production collection. |
| Correlate funding sentiment with launch timing | Complete as a retrospective simulation | Eight fictional company matches; Spearman rho -0.8796. The lexicon, small sample and retrospective first-mission matching are disclosed. It is not causal or prospective market evidence. |
| Payload_kg versus Year regression and AutoML discussion | Complete | In-sample R² 0.8191; fitted slope 113.14 kg/year. PyCaret extension is explained but not installed or benchmarked. |
| Recommended Apollo Phase 1 stack | Complete | [Task 2 report](project_apollo/TASK_2_REPORT.md) and comparison give roles, tradeoffs, source links and proposed architecture. Workbook scores are subjective suitability judgments. |
| Workbook, notebook and sample resources | Complete substitute artifacts | Workbook opens; notebook has six executed cells and was regenerated successfully in an isolated copy. Cells execute as ordinary Python, not through a Jupyter kernel. Original employer templates/query attachment were unavailable. |

Week 1 research references were previously checked against official documentation.
This audit checks their presence and how the claims are qualified; it is not a fresh
benchmark of every researched tool or a full external-link availability check.

## Week 2 requirement coverage

| Assignment requirement | Assessment | Evidence and qualification |
|---|---|---|
| Ingest Financial_Corpus_2023 | Implemented; original dataset coverage partial | Three supplied excerpts are byte-for-byte preserved. Four supplemental fictional documents fill missing roles. Full three-company financial statements were not supplied or reconstructed. |
| Clean text/PDFs, chunk by financial context, generate embeddings | Complete on available corpus | TXT/PDF ingestion; section metadata; 190-token narrative windows; repeated Markdown table headers; local 384-dimensional MiniLM embeddings. Three saved vector indexes have valid dimensions, finite values and normalized vectors. |
| Metadata-filtered retrieval and improved prompts | Complete | Filters for company, source type and financial section; dense/TF-IDF rank fusion; structured answers and source IDs. Filters in the seven-query evaluation were explicitly selected, not autonomously inferred. |
| Design/test 5–7 complex prompts | Complete | Seven live analytical questions, source chunks, references, answers and reviews in [Evaluation_Completed.xlsx](week2/outputs/Evaluation_Completed.xlsx). |
| Critically evaluate strengths and failures | Complete and candid | [RAG report](week2/RAG_REPORT.md) records the factual failure, partial answers and correct abstention. Automated phrase/citation checks are not presented as full factual verification. |
| Propose one chunking/retrieval improvement | Complete | Section/hybrid retrieval compared with fixed windows; table headers fixed; parent-section expansion and reranking proposed. Mean reference-phrase coverage: 88.3% to 96.4%; Q5 worsens from 100% to 75%. Multiple changes are combined, so the comparison is not a controlled single-factor experiment. |
| Extract HTML and mixed text/table broker PDF | Complete on substitute fixtures | Six HTML items plus one research note; PDF tables stored separately from sentiment prose. Adapters are source-specific. |
| Use FinBERT through Transformers | Complete; real model verified | Fresh local ProsusAI/finbert inference; all seven authored labels matched. Eleven downloaded model files passed SHA-256 checks. No lexicon or stub was used for this inference result. |
| Score and label each item | Complete | Positive/Neutral/Negative; all probabilities retained. Signed score = P(positive) − P(negative); confidence = largest class probability. Saved long-input check covers 1,208 tokens in three windows. |
| Store headline, date, source, sentiment and entities | Complete | [SQLite database](week2/outputs/market_sentiment.db), JSON and timestamped CSV exports. Page/table provenance, model revision, hashes and processing timestamps are included. Dates are normalized to calendar dates; original publication times/timezones are not retained. |
| Reliable scheduled script | Complete for local simulation | Two actual scheduled cycles reproduced in a temporary database: first scores seven; second skips seven unchanged records. Failure rollback, malformed inputs, updates and concurrent-run lock have tests. Process must remain running; no permanent OS service is installed. |
| Production-ready operation | Not established | Source-specific layouts, no OCR, no independently labeled real validation set, no deployed monitoring, backup/restore qualification or complete revision history. Model-loading failures require host supervision. |
| End-to-end financial analysis integration | Complete | [Saved integrated answer](week2/outputs/end_to_end_answer.json) joins HTML/PDF extraction → FinBERT → SQLite → cited RAG synthesis. Sentiment predictions are distinguished from source facts. |

## Defects found and corrected during this audit

1. **Week 2 dependencies broke Week 1 execution.** Both Week 1 CLI commands aborted
   because LangChain's optional tokenizer import loaded PyTorch alongside FAISS and
   initialized conflicting bundled OpenMP libraries. Week 1 entry points now disable
   the unneeded Transformers PyTorch backend before imports; Week 2 retains its
   normal backend in separate processes. A subprocess regression test exercises the
   actual Week 1 CLI with Week 2 packages installed. No duplicate-runtime override or
   library-file replacement was used. This class of conflict is also documented in
   the [upstream PyTorch issue](https://github.com/pytorch/pytorch/issues/149201).
2. **Offline ticker routing could produce unrelated answers.** “What is a reasonable
   valuation?” resolved the word “a” to Agilent, and a debt question about AAPL returned
   unrelated price/P/E values. Short tickers now require explicit capitalization,
   dollar prefix or a standalone query; unsupported requests receive the limited-mode
   explanation. These cases are regression-tested. This is still a limited offline
   reference responder, not a general natural-language parser.
3. **Manual reviews could silently become stale.** The Week 2 report builder previously
   paired reviews by query ID even after live answers changed. Reviews are now bound
   to the evaluation file hash; report generation refuses to reuse them after a change.
   A mutation test confirms this behavior. A reviewer must still update the summary
   and report interpretation honestly when new answers are evaluated.
4. **Dollar signs rendered incorrectly in the submission PDF.** Matplotlib interpreted
   paired dollar signs as math delimiters, removing currency symbols and changing
   spacing. Math parsing is disabled for report text, the PDF was regenerated, and
   the corrected page was visually checked and text-checked. It remains two pages.

## Remaining findings and priorities

| Priority | Finding | Consequence / next action |
|---|---|---|
| High for deployment | Week 2 Q1 silently replaces FY26 with FY2022 despite evidence and prompt instructions | A cited answer can still be wrong. Add source-date consistency checks and claim-level support validation before treating answers as reliable. Preserve the current failed answer as evaluation evidence. |
| High for exact assignment conformity | Employer attachments are incomplete | Submit with the explicit substitute-data note. When original material is available, replace fixtures, ingest it and rerun evaluations. Do not describe supplemental reports as employer-provided. |
| Medium | Q4/Q5/Q6 omit the required supplemental-data disclosure | Render provenance from metadata in the answer presentation rather than relying only on model wording. These are partial answers even where facts are otherwise correct. |
| Medium | Q7 omits the revenue-precision analysis; Q5 misses the industry limitations chunk | Expand/route retrieval by parent section and evaluate completeness against independently authored references. Revenue/COGS permit deriving roughly 28% and 22% gross margins, but cannot reveal which year the source author intended. |
| Medium | Week 1 hash search misses “Nvidia” by name | Use an explicit company alias map or benchmark learned embeddings. The improvement should be measured on new company-name queries, not only the existing six. |
| Medium for real deployment | Scheduler and parser controls are limited to the local simulated workflow | Add supervised deployment, monitoring, input schema/version management, backups and operational validation before calling it production-ready. `fcntl` locking targets Unix-like platforms. |
| Medium | Financial snapshot provenance is undocumented | Record source URL, observation date and usage terms if obtainable. Current numeric answers refer only to the local file, not live market truth. |
| Low / maintenance | LangChain community integration emits a deprecation notice; direct dependencies are pinned but there is no full portable environment lock | Plan an integration migration and a clean-environment installation check. The audit confirms the current installed environment, not every OS/Python combination. |

The external generation API was not re-run after the audit fixes. Existing saved
live answers remain historical evidence. Week 1's tool calculations and retrieval
were re-run locally; Week 2 model weights, inference and storage were rechecked locally.
Combining FAISS and PyTorch in a single imported Python process remains unsupported;
use the documented separate command entry points.

## Verification details and reproduction

- Fresh tests: **27 passed, zero failed/skipped** (two Week 1 CLI tests, six Apollo
  tests and nineteen Week 2 tests).
- All installed package versions match the direct requirement pins; `pip check` passes.
- Fresh Apollo outputs match the stored metrics; forecast errors and Spearman rho
  were also recalculated independently from exported data.
- Two fresh FinBERT scheduler cycles produced seven records without duplicate inference;
  the submission database and saved live answers were preserved.
- SQLite integrity, probability normalization, signed-score calculation and JSON
  content hashes pass. Three original excerpts and eleven model files pass hash checks.
- Workbook, notebook, two-page report and embedding artifacts are readable and complete
  for their documented scope. The PDF currency issue was checked separately after repair.

Run from the workspace root:

```bash
.venv/bin/python audit_week1_week2.py
```

The script saves logs and results under `audit/`, uses temporary directories for fresh
pipeline runs, and performs no API calls or model downloads. It requires the existing
local model files. It regenerates the local offline evaluation and reviewed reports;
it does not replace saved live model answers.

Submission entry points: [Week 1 overview](WEEK_1_SUBMISSION.md),
[Week 2 overview](WEEK_2_SUBMISSION.md). The implementation and analysis requirements
are documented; missing inputs and model-quality limitations should accompany them.

## Submission preparation follow-up

Two model-restoration regression tests were added, bringing the suite to 27. The
model downloader now restores the exact revisions and hashes in the bundled
manifest instead of resolving current upstream weights. All 12 audit groups were
rerun successfully before packaging. A clean-machine install from the public
package registry remains outside this audit; current installed versions match
the requirements and the package includes reproduction instructions.
