# Week 2 Task 1: specialized financial RAG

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
and [rag_evaluation.json](outputs/rag_evaluation.json). Evaluated at 2026-09-28T22:33:57.502083+00:00.
Reference expectations were written from the supplied documents and labeled
supplemental fixtures; they are a small authored test set, not an external benchmark.

Source-by-source review by the coding assistant found **2 satisfactory,
4 partial and 1 failed answers** under a strict
rubric covering facts, citations, completeness, provenance and abstention. This is
not independent human adjudication. In particular, Q1 passed every keyword and
citation-ID check yet silently changed FY26 to FY2022; it is factually unreliable.
Q6 correctly abstained, while several otherwise useful answers omitted the required
supplemental-data disclosure. The raw failed answers are preserved, not rewritten.

| Query | Fixed-window dense evidence coverage | Section/hybrid coverage | Critical assessment |
|---|---:|---:|---|
| Q1 | 60% | 100% | FAIL: Operating-margin arithmetic and management actions are correct, but the answer silently replaces the source's FY26 gross-margin comparison with FY2022 and treats the unsupported 4 pp bridge as established. It omits the required inconsistency warning. Valid citation IDs and keyword checks did not catch this factual error. |
| Q2 | 100% | 100% | PASS: Correct 11.2% to 8.5% change (-2.7 pp), 3% revenue growth, $45M markdown impact, logistics pressures and matching management initiatives; supported citation. |
| Q3 | 83% | 100% | PASS: Correct guidance revision (9–10% to 7–8%), annual 7.6% within that range, supplier fire/premium, and management's transitory/structural distinction with supporting sources. |
| Q4 | 100% | 100% | PARTIAL: Correct concentration figures, denominators and risk comparison, but it omits the required disclosure that Summit figures are supplemental synthetic assumptions. |
| Q5 | 100% | 75% | PARTIAL: Qualitative synthesis and citations are supported, and the answer avoids inventing market size. It omits the required supplemental-data disclosure. Retrieval also misses the explicit industry limitations section (3/4 evidence checks), although the answer correctly acknowledges that no numerical market size/share is supplied. |
| Q6 | 100% | 100% | PARTIAL: Correctly abstains from inventing an exact FY2024 margin and cites the explicit absence of guidance. It does not disclose that the quoted Aether Q3 excerpt is supplemental synthetic data. |
| Q7 | 75% | 100% | PARTIAL: Correctly quotes and flags FY26 without repairing it, but omits the requested $845M versus $845.2M precision discussion. The table can support deriving gross margins (~28% to ~22%); it cannot establish what year the author intended. |

Mean reference-phrase coverage at k=6: **88.3%** for the baseline and
**96.4%** for section-aware hybrid retrieval. This metric checks whether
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
