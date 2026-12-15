# Week 2 Task 2: scheduled extraction and FinBERT pipeline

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
accuracy benchmark. Agreement was **7/7**.
The long-input check processed **1208 tokens**
in **3 windows**, with normalized probabilities.

| Item | Expected | FinBERT label | Signed score | Assessment |
|---|---|---|---:|---|
| Aether outlines inventory initiative | Neutral | Neutral | -0.005 | Match |
| Aether warns of falling profit | Negative | Negative | -0.968 | Match |
| Vertex profitability under pressure despite revenue growth | Negative | Negative | -0.940 | Match |
| Summit announces earnings call date | Neutral | Neutral | -0.016 | Match |
| Summit reports improved fee income | Positive | Positive | 0.939 | Match |
| Vertex faces higher material costs | Negative | Negative | -0.963 | Match |
| Vertex wins major storage contract | Positive | Positive | 0.941 | Match |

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
