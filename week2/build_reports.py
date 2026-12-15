"""Build Week 2 reports from measured artifacts; never manufacture run results."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

from week2.common import OUTPUT, ROOT, utc_now, write_json
from week2.evaluate_rag import workbook


def load_reviewed_results(output):
    """Never attach an old review to newly generated answers or source evidence."""
    evaluation = output / "rag_evaluation.json"
    summary = json.loads((output / "rag_review_summary.json").read_text())
    expected = summary.get("evaluation_sha256")
    actual = hashlib.sha256(evaluation.read_bytes()).hexdigest()
    if expected != actual:
        raise ValueError("RAG evaluation changed or is unbound. Review the current answers and update rag_review_summary.json with their evaluation_sha256 before rebuilding reports.")
    return json.loads(evaluation.read_text()), summary


def main():
    rag, review_summary = load_reviewed_results(OUTPUT)
    sentiment = json.loads((OUTPUT / "sentiment_evaluation.json").read_text())
    results = rag["results"]
    review_path = OUTPUT / "rag_manual_review.json"
    reviews = json.loads(review_path.read_text()) if review_path.exists() else {}
    for result in results:
        if result["id"] in reviews:
            result["manual_review"] = reviews[result["id"]]
    workbook(results)
    coverage = sum(x["assessment"]["evidence_coverage"] for x in results) / len(results)
    baseline = sum(x["baseline_coverage"] for x in results) / len(results)
    rows = "\n".join(f"| {r['id']} | {r['baseline_coverage']:.0%} | {r['assessment']['evidence_coverage']:.0%} | {reviews.get(r['id'], 'Manual review pending')} |" for r in results)
    report = f"""# Week 2 Task 1: specialized financial RAG

## Data and implementation

The corpus contains seven simulated documents: the supplied Vertex and Aether
FY2023 annual excerpts and Vertex Q3 call, plus supplemental Summit annual PDF,
Aether and Summit calls, and a renewable-energy-storage industry PDF. Original
files remain unchanged; manifest hashes and `origin` metadata distinguish supplied
excerpts from authored substitutes. The missing employer guide and evaluation
template are replaced by documented implementation choices and a completed workbook.

Text and PDF pages are normalized without changing financial numbers or dates.
Annual reports are segmented into business, risk factors, MD&A and financial-table
sections. Sentence/list-line windows have a 190-token budget and one-unit overlap;
this fits the 256-token MiniLM input budget. Markdown financial tables are compacted
without changing values, and each table window repeats its period/unit header.
A regression test caught a header separation bug in the first implementation;
the initial evaluation is preserved in `outputs/rag_evaluation_initial.json`.
More complex PDF tables would still need table-specific row and header grouping.
Metadata records company, source type, section, reporting period, file, PDF page,
parent-section line range in normalized page text, origin and stable chunk ID.

Local all-MiniLM-L6-v2 embeddings use attention-masked mean pooling and normalized
cosine similarity. The improved retriever combines dense and TF-IDF rankings through
reciprocal-rank fusion, after optional company/section/source filters. NumPy holds
the small vector index; artifacts and the pinned model revision are saved. Queries
rebuild the small index so edited corpus files cannot silently use stale vectors.

The LangChain generation chain receives only retrieved chunks. It must preserve
financial units/periods, distinguish actuals from guidance, cite chunk IDs, identify
supplemental evidence, flag contradictory source data and abstain when facts are
missing. A schema enforces answer/citations/insufficient-evidence/warnings fields;
citation IDs are checked against retrieved evidence. Valid IDs alone do not prove
that every generated claim is entailed.

## Seven analytical prompts and evaluation

The run used `gpt-4.1-mini` with local embeddings. Full questions, source chunks,
answers and reference assessments appear in [Evaluation_Completed.xlsx](outputs/Evaluation_Completed.xlsx)
and [rag_evaluation.json](outputs/rag_evaluation.json). Evaluated at {rag['evaluated_at']}.
Reference expectations were written from the supplied documents and labeled
supplemental fixtures; they are a small authored test set, not an external benchmark.

Source-by-source review by the coding assistant found **{review_summary['pass']} satisfactory,
{review_summary['partial']} partial and {review_summary['fail']} failed answers** under a strict
rubric covering facts, citations, completeness, provenance and abstention. This is
not independent human adjudication. In particular, Q1 passed every keyword and
citation-ID check yet silently changed FY26 to FY2022; it is factually unreliable.
Q6 correctly abstained, while several otherwise useful answers omitted the required
supplemental-data disclosure. The raw failed answers are preserved, not rewritten.

| Query | Fixed-window dense evidence coverage | Section/hybrid coverage | Critical assessment |
|---|---:|---:|---|
{rows}

Mean reference-phrase coverage at k=6: **{baseline:.1%}** for the baseline and
**{coverage:.1%}** for section-aware hybrid retrieval. This metric checks whether
specific expected evidence phrases occur in the retrieved text; it is not answer
accuracy or recall over an exhaustively labeled corpus. Both modes use the same
company/source filters; only the improved mode can apply risk-section filtering.
The comparison changes chunking, ranking and (Q4) section filtering together, so it
does not isolate which individual change caused a difference. Metadata filters were
chosen explicitly for these prompts; autonomous filter selection was not evaluated.
PDF line wrapping is normalized before matching evidence phrases. Q5 performs worse
than the fixed-window baseline on this metric because its explicit limitations
section is not retrieved; the average gain does not imply every query improved.

## Improvement and limits

The implemented improvement is section-aware sentence windows plus metadata-filtered
hybrid retrieval, compared with fixed word windows and dense similarity. It keeps
financial explanations near supporting figures and makes risk-only questions possible.
A next improvement is parent-section expansion with table-aware reranking: retrieve
small windows, then include the relevant table header and causal narrative without
crossing company or period boundaries. Validate this separately on a larger held-out
question set. Do not tune the strategy on these seven examples and call the resulting
score general accuracy.

Retrieval alone does not fix Q1's factual error. A further generation safeguard
should flag impossible comparison years before prompting and validate date claims
against source spans before displaying an answer. Provenance banners can be rendered
directly from metadata instead of relying on the model to repeat them. These are
proposed safeguards, not implemented or validated in this prototype.

The corpus is small and partly authored. It lacks complete financial statements,
independently verified figures, exact FY2024 outcomes and real market-size estimates.
The FY26 typo is deliberately preserved; reliable behavior is to flag uncertainty.
No claim is made about production hallucination rates, historical coverage or OCR.
Research references and reproduction commands are in [README.md](README.md).
"""
    (ROOT / "RAG_REPORT.md").write_text(report)
    sentiment_rows = "\n".join(f"| {r['headline']} | {r['expected']} | {r['sentiment_label']} | {r['sentiment_score']:.3f} | {'Match' if r['correct'] else 'Mismatch'} |" for r in sentiment["records"])
    pipeline_report = f"""# Week 2 Task 2: scheduled extraction and FinBERT pipeline

## Implemented workflow

BeautifulSoup parses six static HTML articles; pdfplumber extracts one Crestwood
research note and its ruled financial table. Both inputs are labeled supplemental
synthetic substitutes because the employer news ZIP was absent. PDF tables retain
their page and cell structure and are excluded from the prose sentiment input.
Required headlines, stable source IDs, ISO dates and text are validated. Script,
style and navigation content is removed. Malformed records and source failures are
logged to a rejects table; partial or empty runs do not silently report success.

The actual ProsusAI/finbert model runs locally using Transformers and PyTorch, with
its downloaded revision recorded. The headline and article text form the input.
All three softmax probabilities are retained; label = argmax, signed score =
P(positive) - P(negative), and confidence = maximum class probability. Inputs longer
than 480 content tokens use nonoverlapping windows and token-weighted probability
averaging. This avoids silent truncation but can dilute a short negative statement
inside a mostly neutral article. Probabilities are not calibrated confidence bounds.

SQLite stores normalized records, fictional ticker/company entities, provenance,
tables, model version, content hash and timestamps. Stable source/item identifiers
prevent duplicates; unchanged content/model revisions skip inference. Changed items
update their current record while preserving first_seen. Transactions roll back
article changes on inference failure. WAL, a busy timeout and a process lock support
local reliability. Every cycle has a run record; timestamped CSV and JSON exports
make the results reviewable.

## Measured sentiment results

The seven authored labels are a synthetic smoke test, not an independent FinBERT
accuracy benchmark. Agreement was **{sentiment['correct']}/{sentiment['total']}**.
The long-input check processed **{sentiment['long_text_check']['token_count']} tokens**
in **{sentiment['long_text_check']['window_count']} windows**, with normalized probabilities.

| Item | Expected | FinBERT label | Signed score | Assessment |
|---|---|---|---:|---|
{sentiment_rows}

Full probabilities, model revision and outputs are in
[sentiment_evaluation.json](outputs/sentiment_evaluation.json). Review mismatches
for context sensitivity, promotional framing and domain shift; do not replace model
predictions with expected labels. Entity recognition is a small explicit alias map,
not general financial named-entity resolution. `$VRTX` denotes the fictional Vertex
company in this corpus and must not be joined automatically to real market tickers.

## Scheduling and reliability

The CLI supports a single cycle or repeated intervals with graceful shutdown and a
finite-run test option. A deployed host should supervise the process. No permanent
background service was installed. See [verification.json](outputs/verification.json)
for actual test and repeat-run results. Failed cycles can retry at the next interval;
partial source failures are visible in the run status and exit code. Model-loading
errors before a cycle starts require host-level monitoring.

This is a prototype with production-oriented controls, not a certified production
service. Add backup/restore tests, source-access policies, schema migrations,
revision history, calibrated domain validation, alerting and monitored deployment
before real use. Generic layouts, OCR, live web crawling and access-control bypass
are outside the simulated task. See [README.md](README.md) for commands and official
FinBERT/Transformers references.
"""
    (ROOT / "PIPELINE_REPORT.md").write_text(pipeline_report)
    snapshot = json.loads((OUTPUT / "sentiment_latest.json").read_text())
    write_json(OUTPUT / "sample_output.json", snapshot[0] if snapshot else {})
    print("Generated RAG_REPORT.md, PIPELINE_REPORT.md and reviewed evaluation workbook.")


if __name__ == "__main__":
    main()
