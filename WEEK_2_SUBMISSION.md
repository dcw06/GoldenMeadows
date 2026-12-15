# Week 2 submission: financial analysis prototype

## Deliverables

| Requirement | Implementation and evidence |
|---|---|
| Curated financial knowledge base | [RAG implementation](week2/rag.py), [corpus manifest](week2/data/corpus_manifest.json), section-aware chunks and local MiniLM embeddings |
| Seven complex analytical prompts | [Evaluation workbook](week2/outputs/Evaluation_Completed.xlsx), with questions, references, retrieved sources, generated answers and critical review |
| Evaluate strengths, failures and retrieval improvement | [Task 1 report](week2/RAG_REPORT.md), [saved live answers](week2/outputs/rag_evaluation.json), preserved initial evaluation and fixed-window baseline |
| Extract simulated HTML and mixed text/table PDF | [Pipeline implementation](week2/sentiment_pipeline.py), BeautifulSoup HTML adapter and pdfplumber PDF adapter |
| FinBERT integration | Actual local ProsusAI/finbert inference; [predictions and evaluation](week2/outputs/sentiment_evaluation.json), pinned model revision and file hashes |
| Structured persistent storage | [SQLite database](week2/outputs/market_sentiment.db), [JSON snapshot](week2/outputs/sentiment_latest.json), timestamped CSV exports |
| Reliable scheduled execution | Two completed scheduled cycles; transactions, process lock, deduplication, changed-record updates, rejected-record logging and graceful shutdown |
| End-to-end integration | [Saved answer](week2/outputs/end_to_end_answer.json) generated from scraped news and model-derived sentiment stored in SQLite |
| Reproduction and limitations | [Setup/run instructions](week2/README.md), [Task 2 report](week2/PIPELINE_REPORT.md), [verification evidence](week2/outputs/verification.json) |

## Results

- **27 tests passed** after submission preparation: 19 Week 2 tests, six existing
  Apollo tests and two Week 1 CLI regression tests. See [audit results](audit/results.json).
- **Seven live RAG questions completed.** Source-by-source review found two satisfactory,
  four partial and one failed answer. These are coding-assistant assessments, not an
  independent human benchmark. The principal failure silently changed the source's
  inconsistent FY26 comparison to FY2022; the report preserves and explains it.
- Mean reference-evidence phrase coverage rose from **88.3% to 96.4%** with
  section-aware hybrid retrieval. This is evidence coverage, not answer accuracy;
  the industry question retrieved less complete evidence than the baseline.
- **Seven news/research records extracted and scored**, with FinBERT matching all
  seven authored synthetic labels. This small set does not establish general accuracy.
- The second scheduled cycle retained **seven unique records**, skipped inference
  for all seven unchanged items, and logged no rejected records. Long-text inference
  covered 1,208 tokens across three windows.

## Data availability and scope

The workspace supplied the Vertex and Aether annual excerpts and Vertex Q3 earnings
transcript. They were preserved unchanged. Summit's report, two earnings transcripts,
the industry report and news package were unavailable, so explicitly marked
supplemental synthetic fixtures fill those demonstration roles. The original
implementation guide, evaluation template and sentiment starter were also absent;
the local code and completed workbook are substitutes.

The annual inputs are excerpts, not complete financial statements. All ticker/entity
mappings in Week 2 are fictional. The prototype has production-oriented reliability
controls, but known answer-quality limitations remain. No permanent background
service was installed; the scheduled runner operates while its process is running.

## Quick reproduction

Run from the workspace root; dependencies and model files are already present locally.

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m week2.sentiment_pipeline --interval-seconds 2 --max-runs 2
.venv/bin/python -m week2.rag --include-news --source-type news_article --company Vertex --ask "What do the news items say about Vertex margin pressure?" --retrieve-only
```

The README includes the full setup and live evaluation commands. Repeating live
evaluation uses the configured API and can produce different answers; review new
answers before reusing the prior manual assessments. Report generation now rejects
reviews whose bound evaluation hash no longer matches. See the
[comprehensive audit](WEEKS_1_2_AUDIT.md) for the current findings and fixes.
