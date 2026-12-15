# Project Apollo — Internship Task 2

This directory contains a completed proof of concept for the Task 2 research
component. The named sites and all bundled observations are simulated; no result
should be treated as real market intelligence.

## Run the complete pipeline

From the repository root:

```bash
source .venv/bin/activate
python project_apollo/apollo_analysis.py
```

The command parses the mock funding HTML, generates and extracts a synthetic PDF
table with page-level provenance, scores announcement sentiment, joins funding
events to the launch manifest, backtests quarterly regulatory mentions, fits the
requested payload-versus-year regression, and regenerates all outputs.

## Deliverables

- `TASK_2_REPORT.md`: experiment results and Phase 1 recommendation
- `TOOL_COMPARISON.md`: official sources, tradeoffs and tested/researched status
- `Tool_Evaluation_Completed.xlsx`: scored tool matrix, POC results, data dictionary
- `Project_Apollo_Completed.ipynb`: completed technical evaluation notebook
- `outputs/`: extracted datasets, model results, metrics, and charts
- `sample_data/`: transparent synthetic source fixtures
- `test_apollo_analysis.py`: functional tests

## Evaluation principles

- Preserve source provenance for every extracted record.
- Compare forecasts with a naive chronological baseline.
- Treat correlations as associations, not causal evidence.
- Never bypass CAPTCHAs, access controls, or source terms.
- Require labeled real data before making production accuracy claims.

The pipeline also executes the notebook's ordinary Python cells in a shared
namespace and saves their outputs (without launching a Jupyter kernel). You can
rerun the notebook in your IDE from either the workspace or project directory.
The original employer attachments were not available; these are local substitutes.
