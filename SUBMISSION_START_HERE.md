# Alan — Weeks 1 and 2 Internship Submission

## Read this first

This package contains the Week 1 financial RAG experiment and Project Apollo tool
evaluation, followed by the Week 2 document RAG and scheduled FinBERT sentiment
prototype. All saved reports, workbooks, notebook outputs and model responses can
be reviewed without an API key or software installation.

Open `START_HERE.html` in a browser for a navigable version of this guide. Browser
versions of the reports sit alongside their editable Markdown originals. The code,
source fixtures, SQLite database and audit logs are included for technical review.

## Recommended review order

| Deliverable | Main file | Supporting evidence |
|---|---|---|
| Week 1 summary | [Week 1 submission](WEEK_1_SUBMISSION.md) | [Checklist](SUBMISSION_CHECKLIST.md) |
| Week 1 Task 1 — financial RAG | [Two-page report PDF](TASK_1_REPORT.pdf) | [Saved live answers](evaluation/live_results.json) and `finance_rag.py` |
| Week 1 Task 2 — Apollo | [Analysis](project_apollo/TASK_2_REPORT.md) and [tool comparison](project_apollo/TOOL_COMPARISON.md) | [Tool workbook](project_apollo/Tool_Evaluation_Completed.xlsx) and [executed notebook](project_apollo/Project_Apollo_Completed.ipynb) |
| Week 2 summary | [Week 2 submission](WEEK_2_SUBMISSION.md) | [Setup and implementation guide](week2/README.md) |
| Week 2 Task 1 — specialized RAG | [RAG report](week2/RAG_REPORT.md) | [Evaluation workbook](week2/outputs/Evaluation_Completed.xlsx) and [saved answers](week2/outputs/rag_evaluation.json) |
| Week 2 Task 2 — news and sentiment | [Pipeline report](week2/PIPELINE_REPORT.md) | [Structured JSON](week2/outputs/sentiment_latest.json), [SQLite database](week2/outputs/market_sentiment.db), and [sample output](week2/outputs/sample_output.json) |
| Cross-week verification | [Comprehensive audit](WEEKS_1_2_AUDIT.md) | [Audit results](audit/results.json) and `audit/` logs |

The package includes both the final and initial Week 2 evaluations to preserve
observed failures and the table-chunking improvement. The files named
`Evaluation_Completed.xlsx` and `rag_evaluation.json` are the final evaluation.

## Scope and results

Week 1's saved live evaluation passed four selected questions. Apollo's synthetic
forecast achieved MAE 0.93 versus 2.25 for its baseline. Week 2's real FinBERT
inference matched seven authored labels, and scheduled repeat runs avoided duplicate
inference. These small tests do not establish general model accuracy.

The Week 2 RAG review deliberately records **two satisfactory, four partial and one
failed answer**. The failure silently repairs an inconsistent year in the source;
partial answers include missing provenance disclosures or incomplete analysis.
The requested critical evaluation and proposed improvements are included. This is
an internship prototype with documented limitations, not a production service.

Three supplied Week 2 excerpts are preserved unchanged. Missing corpus/news files
are replaced by explicitly labeled supplemental fictional fixtures. Original
employer templates and guides were unavailable. The reports distinguish substitutes
from supplied material; they do not claim full employer-corpus coverage. The Week 1
financial snapshot's original download source/date/license remain undocumented.

## Optional technical reproduction

The archive excludes `.env`, API credentials, the virtual environment, caches and
downloaded model weights. It includes a placeholder `.env.example` and model
revision/hash manifest. The SQLite file is a consistent standalone backup, so no
WAL/SHM sidecar is required.

The implementation was tested on macOS with Python 3.11; the scheduler's file lock
uses `fcntl`. Linux/macOS are the intended runtime platforms. Windows users need
WSL or a compatible locking adaptation.

From the extracted `Week_1_and_2_Alan` directory:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r week2/requirements.txt
.venv/bin/python -m week2.prepare_models
.venv/bin/python audit_week1_week2.py
```

Model restoration downloads the evaluated public revisions and verifies hashes.
The audit uses local models and saved generation results; it does not call a paid
generation API. It creates fresh pipeline outputs in temporary directories and
regenerates local offline checks/reviewed reports.

For new generated answers, create `.env` from `.env.example` and supply your own
API key, then follow the Week 2 README. New live answers may differ. Review files
are bound to the evaluation hash, so a new live evaluation requires a new review
before reports can be regenerated. Run Week 1 and Week 2 entry points as separate
processes to avoid conflicting native OpenMP runtimes.

## Package integrity

`PACKAGE_MANIFEST.json` lists every packaged file and its SHA-256 hash, except
itself. `PACKAGE_VERIFICATION.json` records packaging checks. The ZIP's SHA-256 is
provided in the adjacent `.sha256` file. No email or external upload is part of this
package preparation.
