# S&P 500 Financial RAG — Internship Task 1

Week 2 work is documented in [WEEK_2_SUBMISSION.md](WEEK_2_SUBMISSION.md), including
the document RAG evaluation, scheduled FinBERT pipeline and reproducible results.

See [WEEKS_1_2_AUDIT.md](WEEKS_1_2_AUDIT.md) for the comprehensive requirements
check. Run `.venv/bin/python audit_week1_week2.py` to reproduce the local audit.

Run the Week 1 and Week 2 CLIs in separate processes. Week 1's entry points disable
the optional Transformers PyTorch backend (`USE_TORCH=0`) because they use hash/API
embeddings; this avoids loading conflicting FAISS/PyTorch OpenMP libraries on macOS.
Week 2 retains normal PyTorch inference. Importing and initializing both native
stacks in one Python process is not a supported workflow here.

This project implements a financial-data chatbot with LangChain, Deep Agents,
pandas, and FAISS. It uses the downloaded `constituents-financials.csv`, which
contains 503 S&P 500 constituents and 14 company and valuation fields.

## Run

```bash
source .venv/bin/activate
pip install -r requirements.txt
python finance_rag.py --test
python evaluate_finance.py
python finance_rag.py --offline
```

For the live Deep Agents chatbot:

```bash
# Only if .env does not already exist:
cp -n .env.example .env
# Edit .env and replace the OPENAI_API_KEY placeholder.
python finance_rag.py --ask "Which company has the largest market cap?"
```

Add `--openai-embeddings` for OpenAI semantic embeddings. Without that flag,
the index uses deterministic local hash embeddings and has no embedding cost.
The `.env` file is excluded from Git and must never be committed or shared.
`finance_rag.py` loads the `.env` located beside the script, so it works even
when launched from a different directory. `OPENAI_API_KEY` is passed directly to
the OpenAI chat and embeddings clients. When tracing is enabled, LangChain reads
`LANGSMITH_API_KEY`, `LANGSMITH_TRACING`, `LANGSMITH_PROJECT`, and the optional
`LANGSMITH_WORKSPACE_ID` from the same environment.

## RAG and analytics design

1. pandas validates and cleans numeric columns.
2. Every company becomes a citation-ready LangChain `Document`.
3. FAISS indexes the documents for company and sector fact retrieval.
4. `search_company_facts` exposes semantic retrieval to the Deep Agent.
5. `analyze_financial_data` performs exact filtering, ranking, and aggregation.
6. The Deep Agent chooses a tool, synthesizes the evidence, and cites CSV rows.

Rankings cannot safely be computed from the nearest few vector-search results.
The structured pandas tool evaluates the full table, while FAISS handles semantic
fact lookup. Missing values are excluded only from calculations involving the
missing metric.

The data is a downloaded snapshot, not a live feed. Outputs are educational and
not investment advice.

## Week 1 deliverables and evidence

Start with [WEEK_1_SUBMISSION.md](WEEK_1_SUBMISSION.md). The required reports are
[TASK_1_REPORT.pdf](TASK_1_REPORT.pdf) (two pages) and
[Project Apollo analysis](project_apollo/TASK_2_REPORT.md), with its
[source-linked tool comparison](project_apollo/TOOL_COMPARISON.md).

`python evaluate_finance.py` saves offline numerical, tool and retrieval results.
`python evaluate_finance.py --live` additionally runs four live questions; it uses
the configured API key and saves generated answers and tool names in `evaluation/`.
The latest run passed 4/4 live checks; hash retrieval remains limited (4/6 hit@5,
5/6 with ticker resolution). Evaluation disables remote tracing.

Run `python export_task1_report.py` to regenerate the two-page PDF from Markdown.
Run `python -m pytest -q` for the Apollo regression tests.
