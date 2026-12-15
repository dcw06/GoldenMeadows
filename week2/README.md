# Week 2: financial document RAG and FinBERT news pipeline

This is a working prototype for **simulated** financial analysis. It uses the
three supplied excerpts unchanged, plus explicitly labeled supplemental fixtures.
See `data/availability.json` and `data/corpus_manifest.json` for provenance.
The supplied annual reports are excerpts, not complete audited financial statements.
All company/ticker mappings are fictional in this project, including `$VRTX`.

## Setup and reproduce

From the extracted project directory, using Python 3.11. On a new machine, first
create the environment with `python3.11 -m venv .venv`.

```bash
.venv/bin/python -m pip install -r week2/requirements.txt
.venv/bin/python -m week2.prepare_models

# Genuine local neural embeddings; no API is needed for retrieval.
.venv/bin/python -m week2.rag --ask "What caused Vertex margin pressure?" --company Vertex --retrieve-only

# Generate an evidence-grounded answer using the existing .env API key.
.venv/bin/python -m week2.rag --ask "Why did Aether operating margin decline?" --company Aether

# One HTML/PDF extraction, local FinBERT inference and SQLite storage cycle.
.venv/bin/python -m week2.sentiment_pipeline
.venv/bin/python -m week2.evaluate_sentiment

# Connect the stored news and model-derived sentiment to document retrieval.
.venv/bin/python -m week2.rag --include-news --source-type news_article --company Vertex --ask "What do the news items say about Vertex margin pressure?" --retrieve-only

# Tests and reports.
.venv/bin/python -m pytest week2/tests -q
.venv/bin/python -m week2.build_reports

# Optional new live evaluation; review its answers before rebuilding reports.
.venv/bin/python -m week2.evaluate_rag --live
```

Model downloads require network access once and take several hundred MB. Revisions
are recorded in `models/manifest.json`; the downloader restores those exact revisions
and verifies their file hashes, reusing already verified files. Model weights are
excluded from the submission ZIP. The bundled fixtures are ready to use; run
`python -m week2.create_fixtures` only if you intentionally want to regenerate them.
Inference uses local files only. The RAG
generation step uses `gpt-4.1-mini`, incurs provider usage, and requires the existing
API key. Evaluation disables remote tracing and never exports the key. For a
retrieval-only evaluation, omit `--live`; its separate output cannot overwrite
the live evaluation workbook.

Manual reviews are bound to the SHA-256 of `outputs/rag_evaluation.json` in
`outputs/rag_review_summary.json`. After a new live evaluation, review the new
answers and update both review files, the summary counts, and `evaluation_sha256`
before running `week2.build_reports`; otherwise report generation refuses to reuse
the old assessments. The report's narrative interpretation must also be updated
when the findings change.

## Scheduling

The script supports repeated scheduled runs, graceful SIGINT/SIGTERM shutdown,
a process lock, SQLite transactions and unchanged-item caching. A finite two-cycle
run demonstrates scheduling and deduplication:

```bash
.venv/bin/python -m week2.sentiment_pipeline --interval-seconds 2 --max-runs 2
```

For hourly operation, use `--interval-seconds 3600` and leave the process running.
Intervals are measured after the previous cycle completes; this is not a wall-clock
cron schedule. Failures are logged and retried on the next cycle. A zero interval
runs once and returns nonzero for partial/failed processing. No permanent background
service is installed. A production host should supervise this process and alert
on failed runs, including model-loading failures before a cycle begins.

## Outputs

- `RAG_REPORT.md`: processing, seven prompts, results, failures and retrieval improvement.
- `PIPELINE_REPORT.md`: extraction, sentiment results, scheduling and limitations.
- `outputs/Evaluation_Completed.xlsx`: questions, retrieved sources, answers and assessments.
- `outputs/rag_evaluation.json`: complete answer/evidence records.
- `outputs/*_chunks.json`, `*_embeddings.npy`, `*_index_manifest.json`: reproducible indexes.
- `outputs/market_sentiment.db`: news, run history and quarantined records.
- `outputs/sentiment_latest.json` and timestamped CSV files: portable snapshots.
- `outputs/sentiment_evaluation.json`: actual model predictions and label checks.
- `outputs/pipeline.log`: run diagnostics.

The `news` table includes headline, publication date, source, PDF page, article text,
fictional entities, extracted tables, content hash, sentiment label, signed score,
confidence, all class probabilities, model revision and first/last-seen timestamps.
`sentiment_score = P(positive) - P(negative)`, so its range is [-1, 1]. Confidence is
the probability of the selected class, not the signed score and not a calibrated
accuracy guarantee. Long texts are split into nonoverlapping token windows and
probabilities are weighted by their token counts.

## Implementation limits

The adapters target the bundled HTML class names and the broker PDF's labeled
notes and ruled tables. Layout changes are quarantined or fail visibly; arbitrary
websites, scanned PDF OCR and generic broker-document interpretation are not
implemented. Article revisions replace the current stored record; the database
does not keep a complete revision archive. Entity extraction uses explicit tickers
and a small fictional alias map, not a general entity-linking model. For real use,
add source-specific validation sets, monitoring, backup/recovery tests and retention
policies. This prototype demonstrates reliability controls, not production certification.

## Official references

- [FinBERT model card](https://huggingface.co/ProsusAI/finbert): financial sentiment model and its three labels.
- [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2): local 384-dimensional embeddings and mean pooling.
- [LangChain retrieval guide](https://docs.langchain.com/oss/python/deepagents/retrieval): retrieval and grounded generation architecture.
- [Transformers pipeline documentation](https://huggingface.co/docs/transformers/en/main_classes/pipelines): model inference interfaces; this implementation uses the underlying tokenizer/model directly to retain every probability and handle long inputs explicitly.
