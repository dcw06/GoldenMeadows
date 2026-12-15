"""Project Apollo Task 2 proof-of-concept.

Runs HTML extraction, deterministic sentiment scoring, launch analysis,
regulatory-mention forecasting, chart generation, and workbook generation.
All bundled inputs are synthetic and exist only to demonstrate the pipeline.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib-cache")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from pypdf import PdfReader
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "sample_data"
OUTPUT = ROOT / "outputs"

POSITIVE_WORDS = {
    "accelerates",
    "accelerated",
    "confidence",
    "growth",
    "improve",
    "major",
    "on-time",
    "partnership",
    "promising",
    "reliable",
    "strong",
    "successful",
    "supports",
    "win",
}
NEGATIVE_WORDS = {
    "costly",
    "delay",
    "delays",
    "failed",
    "pressure",
    "risk",
    "setback",
    "uncertain",
    "uncertainty",
}


def create_mock_pdf_report(path: Path) -> None:
    """Create a small text-based PDF table that simulates an industry report."""
    rows = [
        "Lunar Industry Alliance — Synthetic Logistics Outlook",
        "Company | Mission | Payload_kg | Planned_Launch",
        "LunaHaul | LH Cargo-2 | 350 | 2026-08-08",
        "Polar Depot | ColdStore-2 | 510 | 2027-01-24",
        "MoonBridge | Bridge Relay-2 | 580 | 2027-06-14",
        "Cislunar Express | CX Logistics-4 | 720 | 2028-04-03",
        "",
        "Synthetic training fixture. Not an actual industry report.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    figure = plt.figure(figsize=(11, 8.5))
    figure.patch.set_facecolor("white")
    plt.axis("off")
    for index, line in enumerate(rows):
        figure.text(
            0.08,
            0.9 - index * 0.075,
            line,
            family="monospace",
            fontsize=15 if index == 0 else 11,
        )
    figure.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(figure)


def extract_pdf_manifest(path: Path) -> pd.DataFrame:
    """Extract the pipe-delimited table from the synthetic PDF with provenance."""
    reader = PdfReader(path)
    records = []
    for page_number, page in enumerate(reader.pages, start=1):
        for line in (page.extract_text() or "").splitlines():
            parts = [part.strip() for part in line.split("|")]
            if len(parts) != 4 or parts[0] in {"Company", ""}:
                continue
            if not parts[2].isdigit():
                continue
            records.append(
                {
                    "company": parts[0],
                    "mission": parts[1],
                    "payload_kg": int(parts[2]),
                    "planned_launch": parts[3],
                    "source_file": path.name,
                    "page": page_number,
                    "extraction_method": "pypdf_text_table",
                }
            )
    if not records:
        raise ValueError(f"No table rows extracted from {path}")
    frame = pd.DataFrame(records)
    frame["planned_launch"] = pd.to_datetime(frame["planned_launch"])
    return frame


def parse_money(text: str) -> float:
    """Extract a USD amount and normalize it to dollars."""
    match = re.search(
        r"\$(\d+(?:\.\d+)?)\s*(million|billion|m|b)\b", text, flags=re.I
    )
    if not match:
        raise ValueError(f"No funding amount found in: {text!r}")
    multiplier = 1_000_000_000 if match.group(2).lower() in {"b", "billion"} else 1_000_000
    return float(match.group(1)) * multiplier


def extract_funding_announcements(path: Path) -> pd.DataFrame:
    """Extract normalized funding records from the supplied HTML."""
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    records = []
    for card in soup.select("article.funding-card"):
        title = card.select_one("h2").get_text(" ", strip=True)
        records.append(
            {
                "company": card.select_one(".company").get_text(strip=True),
                "announcement_date": card.select_one("time")["datetime"],
                "funding_amount_usd": parse_money(title),
                "funding_round": card.select_one(".round").get_text(strip=True),
                "headline": title,
                "announcement_text": card.select_one("p").get_text(" ", strip=True),
                "source_file": path.name,
            }
        )
    if not records:
        raise ValueError(f"No funding cards found in {path}")
    frame = pd.DataFrame(records)
    frame["announcement_date"] = pd.to_datetime(frame["announcement_date"])
    return frame


def score_sentiment(text: str) -> float:
    """Transparent lexicon baseline in the interval [-1, 1]."""
    tokens = re.findall(r"[a-z]+(?:-[a-z]+)?", text.lower())
    positive = sum(token in POSITIVE_WORDS for token in tokens)
    negative = sum(token in NEGATIVE_WORDS for token in tokens)
    matched = positive + negative
    return 0.0 if matched == 0 else (positive - negative) / matched


def funding_launch_analysis(funding: pd.DataFrame, manifest: pd.DataFrame) -> dict:
    funding = funding.copy()
    funding["sentiment_score"] = funding["announcement_text"].map(score_sentiment)
    manifest = manifest.copy()
    manifest["Planned_Launch_Date"] = pd.to_datetime(manifest["Planned_Launch_Date"])
    manifest["Actual_Launch_Date"] = pd.to_datetime(manifest["Actual_Launch_Date"])
    manifest["delay_days"] = (
        manifest["Actual_Launch_Date"] - manifest["Planned_Launch_Date"]
    ).dt.days
    first_mission = (
        manifest.sort_values("Planned_Launch_Date").groupby("Company", as_index=False).first()
    )
    merged = funding.merge(first_mission, left_on="company", right_on="Company", how="inner")
    correlation, p_value = spearmanr(merged["sentiment_score"], merged["delay_days"])
    merged.to_csv(OUTPUT / "funding_launch_analysis.csv", index=False)
    return {
        "records": len(merged),
        "spearman_correlation": float(correlation),
        "p_value": float(p_value),
        "data": merged,
    }


def regulatory_forecast(regulatory: pd.DataFrame) -> dict:
    """Forecast four held-out quarters from one shared training cutoff."""
    frame = regulatory.copy()
    frame = frame.sort_values("quarter").reset_index(drop=True)
    if len(frame) < 6 or frame["quarter"].duplicated().any():
        raise ValueError("Need at least six unique chronological quarters.")
    frame["time_index"] = np.arange(len(frame))
    train, test = frame.iloc[:-4], frame.iloc[-4:]
    model = LinearRegression().fit(
        train[["time_index"]], train["lunar_propellant_mentions"]
    )
    predictions = model.predict(test[["time_index"]])
    naive = np.repeat(train["lunar_propellant_mentions"].iloc[-1], len(test))
    result = test[["quarter", "lunar_propellant_mentions"]].copy()
    result["linear_prediction"] = predictions
    result["naive_prediction"] = naive
    result.to_csv(OUTPUT / "regulatory_forecast_backtest.csv", index=False)
    return {
        "linear_mae": float(mean_absolute_error(test["lunar_propellant_mentions"], predictions)),
        "naive_mae": float(mean_absolute_error(test["lunar_propellant_mentions"], naive)),
        "linear_r2": float(r2_score(test["lunar_propellant_mentions"], predictions)),
        "coefficient_per_quarter": float(model.coef_[0]),
        "data": result,
    }


def payload_regression(manifest: pd.DataFrame) -> dict:
    """Complete the brief's Payload_kg versus Year regression."""
    model = LinearRegression().fit(manifest[["Year"]], manifest["Payload_kg"])
    predictions = model.predict(manifest[["Year"]])
    output = manifest[["Company", "Mission", "Year", "Payload_kg"]].copy()
    output["predicted_payload_kg"] = predictions
    output.to_csv(OUTPUT / "payload_regression.csv", index=False)
    return {
        "slope_kg_per_year": float(model.coef_[0]),
        "intercept": float(model.intercept_),
        "r2": float(r2_score(manifest["Payload_kg"], predictions)),
        "data": output,
    }


def create_charts(regulatory: pd.DataFrame, forecast: dict, funding_result: dict, payload: dict) -> None:
    plt.figure(figsize=(8, 4.5))
    plt.plot(regulatory["quarter"], regulatory["lunar_propellant_mentions"], marker="o")
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Mentions")
    plt.title('Synthetic quarterly mentions of "lunar propellant"')
    plt.tight_layout()
    plt.savefig(OUTPUT / "regulatory_mentions.png", dpi=160)
    plt.close()

    merged = funding_result["data"]
    plt.figure(figsize=(7, 4.5))
    plt.scatter(merged["sentiment_score"], merged["delay_days"], s=70)
    for _, row in merged.iterrows():
        plt.annotate(row["company"], (row["sentiment_score"], row["delay_days"]), fontsize=7)
    plt.axhline(0, color="gray", linewidth=1)
    plt.xlabel("Lexicon sentiment score")
    plt.ylabel("Launch delay (days)")
    plt.title("Synthetic funding sentiment vs. launch delay")
    plt.tight_layout()
    plt.savefig(OUTPUT / "sentiment_vs_delay.png", dpi=160)
    plt.close()

    data = payload["data"]
    ordered = data.sort_values("Year")
    plt.figure(figsize=(7, 4.5))
    plt.scatter(ordered["Year"], ordered["Payload_kg"], label="Observed")
    plt.plot(ordered["Year"], ordered["predicted_payload_kg"], color="tab:orange", label="OLS fit")
    plt.xlabel("Year")
    plt.ylabel("Payload (kg)")
    plt.title("Synthetic payload growth baseline")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT / "payload_regression.png", dpi=160)
    plt.close()


TOOLS = [
    ["Requests + BeautifulSoup", "Static HTML", "Low", "High", "High", "Open source", 5, "Week 1 HTML baseline"],
    ["Scrapy", "Large recurring crawls", "Medium", "High", "High", "Open source", 5, "Phase 1 production crawler"],
    ["Playwright", "JavaScript-rendered pages", "Medium", "Medium", "Medium", "Open source", 4, "Fallback only"],
    ["Docling", "PDF layout, OCR, tables", "Medium", "High", "High", "Open source", 5, "Preferred PDF processor"],
    ["Unstructured", "Mixed document types", "Medium", "High", "High", "Open/core + hosted", 4, "Alternative benchmark"],
    ["Firecrawl", "Managed web extraction", "Low", "Medium", "Medium", "Usage based", 3, "Optional vendor benchmark"],
    ["Diffbot", "Managed structured web extraction", "Low", "High", "Medium", "Commercial service", 3, "Optional vendor benchmark"],
    ["Selenium", "Browser automation", "Medium", "Medium", "Medium", "Open source", 3, "Alternative when already deployed"],
    ["pandas", "Cleaning and feature engineering", "Low", "High", "High", "Open source", 5, "Core structured layer"],
    ["scikit-learn", "Transparent baseline models", "Low", "High", "High", "Open source", 5, "Modeling baseline"],
    ["Prophet", "Trend/seasonality forecasting", "Medium", "High", "High", "Open source", 4, "Only with enough history"],
    ["PyCaret", "AutoML model comparison", "Medium", "Medium", "Medium", "Open source", 3, "Later isolated-environment benchmark"],
    ["Optuna", "Hyperparameter optimization", "Medium", "High", "High", "Open source", 3, "Phase 2 after baseline"],
]


def create_workbook(metrics: dict) -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Tool Evaluation"
    headers = ["Tool", "Best For", "Setup", "Scalability", "Auditability", "Cost", "Score / 5", "Recommendation"]
    sheet.append(headers)
    for row in TOOLS:
        sheet.append(row)
    results = workbook.create_sheet("POC Results")
    results.append(["Metric", "Value", "Interpretation"])
    result_rows = [
        ["Funding announcements extracted", metrics["funding_records"], "All synthetic HTML cards parsed"],
        ["PDF table rows extracted", metrics["pdf_records"], "All synthetic PDF rows parsed with page provenance"],
        ["Sentiment-delay Spearman rho", metrics["sentiment_rho"], "Association only; not causal"],
        ["Sentiment-delay p-value", metrics["sentiment_p"], "Small synthetic sample; not inferential evidence"],
        ["Regulatory linear MAE", metrics["linear_mae"], "Four-quarter chronological holdout"],
        ["Regulatory naive MAE", metrics["naive_mae"], "Last training value repeated for four quarters"],
        ["Payload regression R²", metrics["payload_r2"], "Fit on synthetic manifest"],
        ["Payload trend kg/year", metrics["payload_slope"], "Descriptive baseline"],
    ]
    for row in result_rows:
        results.append(row)
    methodology = workbook.create_sheet("Methodology")
    methodology.append(["Item", "Definition"])
    methodology.append(["Scores", "Subjective Phase 1 suitability, not measured performance. 5: core fit; 4: conditional fit; 3: optional benchmark; 2: weak fit; 1: unsuitable."])
    methodology.append(["Tested", "BeautifulSoup, pypdf on a generated pipe-delimited PDF, pandas, scikit-learn, and a lexicon sentiment baseline."])
    methodology.append(["Research only", "All other tools; no cross-vendor speed, price, or accuracy benchmark was run. Open-source software still requires compute and maintenance."])
    methodology.append(["References", "See TOOL_COMPARISON.md for official links, limitations and evidence status; reviewed 2026-09-28."])
    dictionary = workbook.create_sheet("Data Dictionary")
    dictionary.append(["Dataset", "Field", "Meaning"])
    for row in [
        ["Funding", "funding_amount_usd", "Normalized announced funding amount"],
        ["Funding", "sentiment_score", "Transparent lexicon score from -1 to 1"],
        ["Launch", "delay_days", "Actual minus planned launch date"],
        ["Launch", "Payload_kg", "Manifest payload mass in kilograms"],
        ["Regulatory", "lunar_propellant_mentions", "Quarterly exact/validated mention count"],
        ["All", "source_file", "Local provenance for extracted evidence"],
    ]:
        dictionary.append(row)
    for ws in workbook.worksheets:
        ws.freeze_panes = "A2"
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F4E78")
            cell.alignment = Alignment(wrap_text=True)
        for column in ws.columns:
            width = min(45, max(len(str(cell.value or "")) for cell in column) + 2)
            ws.column_dimensions[column[0].column_letter].width = width
    workbook.save(ROOT / "Tool_Evaluation_Completed.xlsx")


def create_notebook() -> None:
    import ast
    import contextlib
    import io
    import nbformat as nbf

    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        nbf.v4.new_markdown_cell(
            "# Project Apollo — Completed Technical Evaluation\n"
            "All included organizations and observations are synthetic. Run cells from the "
            "`project_apollo` directory."
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\nimport sys\nimport pandas as pd\n"
            "PROJECT = Path.cwd() if Path('apollo_analysis.py').exists() else Path.cwd() / 'project_apollo'\n"
            "sys.path.insert(0, str(PROJECT.resolve()))\n"
            "from apollo_analysis import (extract_funding_announcements, score_sentiment, "
            "create_mock_pdf_report, extract_pdf_manifest, funding_launch_analysis, regulatory_forecast, "
            "payload_regression, SAMPLE, OUTPUT)\n"
            "OUTPUT.mkdir(exist_ok=True)\n"
            "create_mock_pdf_report(SAMPLE / 'lunar_industry_report_sample.pdf')"
        ),
        nbf.v4.new_markdown_cell("## 1. HTML scraping simulation"),
        nbf.v4.new_code_cell(
            "funding = extract_funding_announcements(SAMPLE / 'newspace_news_sample.html')\n"
            "funding['sentiment_score'] = funding['announcement_text'].map(score_sentiment)\n"
            "funding"
        ),
        nbf.v4.new_markdown_cell("## 2. PDF table extraction simulation"),
        nbf.v4.new_code_cell(
            "pdf_manifest = extract_pdf_manifest(SAMPLE / 'lunar_industry_report_sample.pdf')\n"
            "pdf_manifest"
        ),
        nbf.v4.new_markdown_cell("## 3. Payload versus year baseline"),
        nbf.v4.new_code_cell(
            "manifest = pd.read_csv(SAMPLE / 'lunar_launch_manifest_2023.csv')\n"
            "payload_result = payload_regression(manifest)\n"
            "{k: v for k, v in payload_result.items() if k != 'data'}"
        ),
        nbf.v4.new_markdown_cell("## 4. Regulatory trend backtest"),
        nbf.v4.new_code_cell(
            "regulatory = pd.read_csv(SAMPLE / 'regulatory_mentions_quarterly.csv')\n"
            "forecast_result = regulatory_forecast(regulatory)\n"
            "{k: v for k, v in forecast_result.items() if k != 'data'}"
        ),
        nbf.v4.new_markdown_cell("## 5. Funding sentiment and launch delay"),
        nbf.v4.new_code_cell(
            "sentiment_result = funding_launch_analysis(funding, manifest)\n"
            "{k: v for k, v in sentiment_result.items() if k != 'data'}"
        ),
        nbf.v4.new_markdown_cell(
            "## Optional AutoML extension (research only)\n"
            "In a separate compatible PyCaret environment, use TSForecastingExperiment.setup "
            "on the training-only quarterly series with fh=4, fold_strategy='expanding', "
            "and a fixed session_id; compare_models(sort='MAE') then predict_model on the "
            "untouched final four quarters. Do not tune on that holdout. For the payload "
            "exercise use pycaret.regression.RegressionExperiment with Year as a predictor "
            "and Payload_kg as target, chronological train/test data and shuffled folds disabled. "
            "The 16-quarter synthetic sample cannot establish that AutoML improves forecasting.\n\n"
            "See [PyCaret time-series API](https://pycaret.readthedocs.io/en/latest/api/time_series.html) "
            "and TOOL_COMPARISON.md. This extension has not been executed."
        ),
        nbf.v4.new_markdown_cell(
            "## Interpretation\nThe sample is too small and synthetic for market conclusions. "
            "The purpose is to verify extraction, provenance, feature engineering, chronological "
            "evaluation, and reproducibility before connecting approved real sources."
        ),
    ]
    # These generated cells are ordinary Python (no IPython magics). Execute them
    # in one shared namespace and retain real outputs without requiring a kernel.
    namespace = {"__name__": "__notebook__"}
    execution_count = 0
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        execution_count += 1
        tree = ast.parse(cell.source)
        final_expression = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            exec(compile(tree, "<apollo-notebook>", "exec"), namespace)
            value = eval(compile(ast.Expression(final_expression.value), "<apollo-notebook>", "eval"), namespace) if final_expression else None
        cell.execution_count = execution_count
        cell.outputs = []
        if stream.getvalue():
            cell.outputs.append(nbf.v4.new_output("stream", name="stdout", text=stream.getvalue()))
        if value is not None:
            cell.outputs.append(nbf.v4.new_output("execute_result", execution_count=execution_count,
                                                data={"text/plain": repr(value)}))
    nb.metadata["execution_method"] = "Generated Python cells executed in a shared namespace; no Jupyter kernel used."
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nbf.validate(nb)
    nbf.write(nb, ROOT / "Project_Apollo_Completed.ipynb")


def write_report(metrics: dict) -> None:
    report = f"""# Project Apollo Phase 1 — Task 2 Comparative Analysis

## Executive summary

This proof of concept demonstrates a reproducible pipeline for collecting, structuring,
and analyzing fragmented commercial lunar-logistics information. Because the sources
named in the brief are simulated, all records in this local demonstration are
synthetic. The original workbook template and starter attachments were not found;
the local fixtures and completed files are substitutes. These records
validate the engineering approach but do not
support real investment or market conclusions.

The recommended Phase 1 stack is **Requests/BeautifulSoup** for static pages,
**Scrapy** for scheduled crawling, **Playwright** only for JavaScript-dependent pages,
**Docling** for PDF layout/table/OCR extraction, **pandas + SQLite** for the structured
data layer, and **scikit-learn** for transparent baselines. Prophet and Optuna should
be added only after sufficient history and a defensible baseline exist.

## Scraping and document-processing evaluation

The source-linked [tool comparison](TOOL_COMPARISON.md) is part of this report and
compares setup, strengths, limitations, cost drivers and evidence status, including
PyCaret, Prophet, Optuna, Firecrawl and Diffbot. Workbook scores are subjective
Phase 1 suitability judgments, not measured cross-tool benchmarks.

The HTML prototype extracted **{metrics['funding_records']} of 8**
funding announcements, including company, date, round, amount, text, and source file.
Dollar amounts were normalized to numeric USD values. The parser uses stable semantic
selectors and raises an error when no cards are found rather than silently producing
an empty dataset.

The PDF prototype extracted **{metrics['pdf_records']} of 4**
table rows from a generated text-based industry-report fixture. Each normalized row
preserves the PDF filename, page number, and extraction method. This verifies the
provenance pattern cheaply; scanned or layout-heavy production reports should be
benchmarked with Docling/OCR and manually labeled tables.

Static HTML should be attempted with Requests and BeautifulSoup first. Scrapy adds
concurrency, retry handling, item pipelines, and feed exports; an external scheduler
can run recurring crawls.
Playwright is appropriate only when the required data genuinely depends on client-side
JavaScript. The system should respect terms of service, robots directives, rate limits,
and access controls; it should not bypass CAPTCHAs or anti-bot protections.

For PDFs, start with direct text extraction on digital documents and use Docling when
layout, OCR, or table structure is required. Every extracted field should retain source
URL/file, page number when applicable, retrieval timestamp, extraction method, and a
confidence or validation status. Raw source files should be stored alongside normalized
records so analysts can audit AI-assisted extraction.

## Predictive analytics results

### Regulatory mention forecasting

A linear trend was trained on the first 12 quarters and evaluated on the final four
quarters. Its chronological holdout MAE was **{metrics['linear_mae']:.2f} mentions**,
compared with **{metrics['naive_mae']:.2f} mentions** for a baseline repeating the
last training observation. Both models use only the first 12 quarters; neither
receives observations from the holdout. This is a fixed-origin four-step backtest.
This comparison is more informative than reporting training fit. Mentions are count
data, so a Poisson or negative-binomial model should also be evaluated when real data
is available. The input is a synthetic, pre-aggregated count series; extracting
mentions from regulatory documents has not been implemented. On real documents,
deduplicate filings, count the phrase under a documented normalization rule, retain
publication dates, and report mentions per document alongside raw counts so changes
in collection volume are not mistaken for regulatory shifts.
Prophet is reasonable only if the series becomes long enough to identify
trend or seasonality.

### Funding sentiment and launch timing

A transparent lexicon baseline assigned scores from -1 to 1 and matched announcements
to each company's first manifest mission. The synthetic sample produced a Spearman
correlation of **{metrics['sentiment_rho']:.3f}** between sentiment and delay days
(p = **{metrics['sentiment_p']:.3f}**). This is a pipeline check, not evidence of a
causal relationship: only {metrics['funding_records']} fictional matched companies are
included, and sentiment, funding, company maturity, mission complexity, and provider
availability are confounded. This join is retrospective, not a prospective forecast:
production analysis must select a mission scheduled after the announcement, retain
the manifest version available on that date, and treat unlaunched missions as
censored rather than inventing actual dates. The lexicon does not understand
negation, financial context, or promotional language.

### Payload baseline

The requested ordinary least-squares model of `Payload_kg` versus `Year` achieved
in-sample R² = **{metrics['payload_r2']:.3f}**, with a fitted trend of
**{metrics['payload_slope']:.1f} kg/year**. This descriptive synthetic result verifies
the starter workflow. A production model would need launch vehicle, destination,
mission class, customer type, and schedule status, plus chronological validation.

## Recommended architecture and controls

1. Land immutable raw HTML/PDF/API responses with timestamps and checksums.
2. Extract normalized records through source-specific adapters.
3. Validate types, required fields, duplicates, date logic, and currency units.
4. Store structured data in SQLite initially, then PostgreSQL as volume grows.
5. Create quarterly mention, funding-event, and launch-event analytical tables.
6. Version features and models; evaluate against naive chronological baselines.
7. Publish charts with source links, uncertainty, and data-quality warnings.

The key operational risks are source drift, duplicated announcements, OCR/table errors,
entity-resolution mistakes, revised launch dates, survivorship bias, and overfitting a
very small market. Human review should be required for low-confidence extractions and
all consequential forecasts.

## Phase 1 recommendation

Proceed with the open-source stack above for a four-week prototype. Success should be
defined as extraction accuracy and provenance coverage—not forecast sophistication:
at least 95% required-field completeness on a labeled sample, 100% source traceability,
duplicate rate below 2%, and reproducible chronological backtests. Evaluate managed
services such as Firecrawl or Diffbot only as benchmarks against measured engineering
cost and extraction accuracy.
"""
    (ROOT / "TASK_2_REPORT.md").write_text(report, encoding="utf-8")


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)
    pdf_path = SAMPLE / "lunar_industry_report_sample.pdf"
    create_mock_pdf_report(pdf_path)
    pdf_manifest = extract_pdf_manifest(pdf_path)
    pdf_manifest.to_csv(OUTPUT / "pdf_manifest_extracted.csv", index=False)
    funding = extract_funding_announcements(SAMPLE / "newspace_news_sample.html")
    funding["sentiment_score"] = funding["announcement_text"].map(score_sentiment)
    funding.to_csv(OUTPUT / "funding_announcements.csv", index=False)
    regulatory = pd.read_csv(SAMPLE / "regulatory_mentions_quarterly.csv")
    manifest = pd.read_csv(SAMPLE / "lunar_launch_manifest_2023.csv")
    funding_result = funding_launch_analysis(funding, manifest)
    forecast = regulatory_forecast(regulatory)
    payload = payload_regression(manifest)
    metrics = {
        "funding_records": len(funding),
        "pdf_records": len(pdf_manifest),
        "sentiment_rho": funding_result["spearman_correlation"],
        "sentiment_p": funding_result["p_value"],
        "linear_mae": forecast["linear_mae"],
        "naive_mae": forecast["naive_mae"],
        "payload_r2": payload["r2"],
        "payload_slope": payload["slope_kg_per_year"],
    }
    create_charts(regulatory, forecast, funding_result, payload)
    create_workbook(metrics)
    create_notebook()
    write_report(metrics)
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
