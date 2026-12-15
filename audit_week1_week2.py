"""Reproducible local audit; preserves saved live answers and submission databases.

Run from the workspace: .venv/bin/python audit_week1_week2.py
No provider calls or model downloads are performed. Fresh pipeline runs use a
temporary directory; reviewed live answers are checked as historical evidence.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / "audit"


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main():
    AUDIT.mkdir(exist_ok=True)
    results = {"audited_at": datetime.now(timezone.utc).isoformat(), "checks": [],
               "scope": "Fresh local checks plus inspection of saved live answers; no new API evaluations."}

    def check(name, function):
        try:
            detail = function()
            result = {"name": name, "passed": True, "details": detail}
        except Exception as exc:
            result = {"name": name, "passed": False, "error": f"{type(exc).__name__}: {exc}"}
        results["checks"].append(result)
        (AUDIT / "results.json").write_text(json.dumps(results, indent=2))
        print(f"{'PASS' if result['passed'] else 'FAIL'}: {name}", flush=True)

    def command(name, args, cwd=ROOT):
        run = subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True, timeout=180)
        (AUDIT / f"{name}.log").write_text(run.stdout + run.stderr)
        assert run.returncode == 0, f"Exit {run.returncode}; see audit/{name}.log"
        return {"exit_code": run.returncode, "log": f"audit/{name}.log"}

    check("Regression suite", lambda: command("pytest", ["-m", "pytest", "-q"]))
    check("Week 1 CLI", lambda: command("week1_cli", ["finance_rag.py", "--test"]))
    check("Week 1 offline/tool/retrieval evaluation", lambda: command("week1_evaluation", ["evaluate_finance.py"]))
    check("Dependency compatibility", lambda: command("dependencies", ["-m", "pip", "check"]))

    def requirements():
        checked = {}
        for file in [ROOT / "requirements.txt", ROOT / "week2/requirements.txt"]:
            for line in file.read_text().splitlines():
                if "==" in line:
                    name, expected = line.split("==")
                    assert version(name) == expected, name
                    checked[name] = expected
        return checked
    check("Installed package pins", requirements)

    def provenance():
        records = json.loads((ROOT / "week2/data/corpus_manifest.json").read_text())
        supplied = 0
        for record in records:
            path = ROOT / "week2/data" / record["path"]
            assert sha(path) == record["sha256"], str(path)
            if record["origin"] == "supplied_excerpt":
                supplied += 1
                folder = "10K_Reports" if record["source_type"] == "annual_report" else "Earnings_Transcripts"
                assert path.read_bytes() == (ROOT / folder / path.name).read_bytes()
        manifest = json.loads((ROOT / "week2/models/manifest.json").read_text())
        files = 0
        for spec in manifest.values():
            for file in spec["files"]:
                assert sha(ROOT / "week2/models" / spec["directory"] / file["filename"]) == file["sha256"]
                files += 1
        return {"documents": len(records), "supplied_unchanged": supplied,
                "supplemental": len(records) - supplied, "model_hashes_verified": files}
    check("Corpus and model provenance", provenance)

    def artifacts():
        import nbformat
        import numpy as np
        from openpyxl import load_workbook
        from pypdf import PdfReader
        pdf = PdfReader(ROOT / "TASK_1_REPORT.pdf")
        assert len(pdf.pages) == 2
        pdf_text = "\n".join(page.extract_text() for page in pdf.pages)
        assert "$333.02" in pdf_text and "$4,891,182,891,008" in pdf_text
        notebook = nbformat.read(ROOT / "project_apollo/Project_Apollo_Completed.ipynb", as_version=4)
        nbformat.validate(notebook)
        cells = [c for c in notebook.cells if c.cell_type == "code"]
        assert len(cells) == 6 and all(c.execution_count for c in cells)
        assert not any(o.output_type == "error" for c in cells for o in c.outputs)
        week1 = load_workbook(ROOT / "project_apollo/Tool_Evaluation_Completed.xlsx", read_only=True)
        week2 = load_workbook(ROOT / "week2/outputs/Evaluation_Completed.xlsx", read_only=True)
        rows = list(week2["RAG Evaluation"].values)[1:]
        assert len(rows) == 7 and all(r[4] and r[9] for r in rows)
        for name in ["fixed", "sections", "sections_with_news"]:
            chunks = json.loads((ROOT / f"week2/outputs/{name}_chunks.json").read_text())
            vectors = np.load(ROOT / f"week2/outputs/{name}_embeddings.npy")
            assert vectors.shape == (len(chunks), 384)
            assert np.isfinite(vectors).all()
            assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
        return {"pdf_pages": 2, "executed_notebook_cells": 6,
                "week1_workbook_tools": week1["Tool Evaluation"].max_row - 1,
                "week2_workbook_answers_and_reviews": len(rows), "indexes": 3}
    check("Reports, workbook, notebook and vector artifacts", artifacts)

    def saved_evaluations():
        financial = json.loads((ROOT / "evaluation/live_results.json").read_text())
        assert financial["dataset_sha256"] == sha(ROOT / "constituents-financials.csv")
        assert len(financial["results"]) == 4 and all(r["passed"] for r in financial["results"])
        rag_path = ROOT / "week2/outputs/rag_evaluation.json"
        rag = json.loads(rag_path.read_text())
        summary = json.loads((ROOT / "week2/outputs/rag_review_summary.json").read_text())
        reviews = json.loads((ROOT / "week2/outputs/rag_manual_review.json").read_text())
        assert summary["evaluation_sha256"] == sha(rag_path)
        assert len(rag["results"]) == 7
        for row in rag["results"]:
            assert row["answer"] and row["id"] in reviews
            assert set(row["answer"]["citations"]).issubset({d["chunk_id"] for d in row["evidence"]})
        integrated = json.loads((ROOT / "week2/outputs/end_to_end_answer.json").read_text())
        assert integrated["answer"]["citations"]
        assert all(d["source_type"] == "news_article" for d in integrated["evidence"])
        return {"week1_saved_live_passes": 4, "week2_saved_live_answers": 7,
                "week2_review": {k: summary[k] for k in ["pass", "partial", "fail"]},
                "baseline_phrase_coverage": sum(r["baseline_coverage"] for r in rag["results"]) / 7,
                "hybrid_phrase_coverage": sum(r["assessment"]["evidence_coverage"] for r in rag["results"]) / 7,
                "note": "Artifact validity is not a fresh API run or proof of answer correctness."}
    check("Saved live evaluation integrity", saved_evaluations)

    def database():
        path = ROOT / "week2/outputs/market_sentiment.db"
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
            conn.row_factory = sqlite3.Row
            assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            records = [dict(r) for r in conn.execute("SELECT * FROM news")]
            assert len(records) == 7
            snapshots = {r["item_id"]: r for r in json.loads((ROOT / "week2/outputs/sentiment_latest.json").read_text())}
            for row in records:
                probabilities = json.loads(row["probabilities"])
                assert math.isclose(sum(probabilities.values()), 1, abs_tol=1e-5)
                assert math.isclose(probabilities["positive"] - probabilities["negative"], row["sentiment_score"], abs_tol=1e-6)
                assert row["sentiment_label"].lower() == max(probabilities, key=probabilities.get)
                assert row["content_hash"] == snapshots[row["item_id"]]["content_hash"]
            return {"integrity": "ok", "unique_items": len(records), "probability_and_export_checks": "passed"}
    check("Submission SQLite and sentiment export integrity", database)

    with tempfile.TemporaryDirectory(prefix="internship-audit-") as temporary:
        temp = Path(temporary)
        def apollo():
            import numpy as np
            import pandas as pd
            from scipy.stats import spearmanr
            target = temp / "apollo"
            shutil.copytree(ROOT / "project_apollo", target, ignore=shutil.ignore_patterns("__pycache__", ".matplotlib-cache", ".pytest_cache"))
            command("apollo_reproduction", [str(target / "apollo_analysis.py")], target)
            actual = json.loads((target / "outputs/metrics.json").read_text())
            stored = json.loads((ROOT / "project_apollo/outputs/metrics.json").read_text())
            assert actual == stored
            frame = pd.read_csv(target / "outputs/regulatory_forecast_backtest.csv")
            for model in ["linear", "naive"]:
                mae = float(np.mean(np.abs(frame["lunar_propellant_mentions"] - frame[f"{model}_prediction"])))
                assert math.isclose(mae, stored[f"{model}_mae"])
            assert frame["naive_prediction"].tolist() == [14] * 4
            matched = pd.read_csv(target / "outputs/funding_launch_analysis.csv")
            assert math.isclose(spearmanr(matched.sentiment_score, matched.delay_days).statistic, stored["sentiment_rho"])
            return stored
        check("Fresh Apollo run and independently recalculated metrics", apollo)

        def fresh_sentiment():
            scratch = temp / "sentiment"
            # Use the genuine scheduler and model, changing only output paths.
            script = """import sys
from pathlib import Path
import week2.sentiment_pipeline as p
p.OUTPUT=Path(sys.argv[1])
sys.argv=['sentiment_pipeline','--database',str(p.OUTPUT/'market_sentiment.db'),'--interval-seconds','0.1','--max-runs','2']
p.main()
"""
            command("fresh_finbert_schedule", ["-c", script, str(scratch)])
            with sqlite3.connect(scratch / "market_sentiment.db") as conn:
                cycles = conn.execute("SELECT status,scored,unchanged FROM runs ORDER BY started_at").fetchall()
                assert cycles == [("success", 7, 0), ("success", 0, 7)]
                predictions = dict(conn.execute("SELECT external_id,sentiment_label FROM news"))
            gold = json.loads((ROOT / "week2/data/news/expected_labels.json").read_text())["labels"]
            agreement = sum(predictions[k] == v for k, v in gold.items())
            assert agreement == 7
            return {"cycles": cycles, "synthetic_label_agreement": f"{agreement}/7", "submission_database_unchanged": True}
        check("Fresh FinBERT scheduled end-to-end run", fresh_sentiment)

    check("Reviewed report generation", lambda: command("report_generation", ["-m", "week2.build_reports"]))
    results["passed"] = sum(c["passed"] for c in results["checks"])
    results["total"] = len(results["checks"])
    (AUDIT / "results.json").write_text(json.dumps(results, indent=2))
    print(f"Audit verification: {results['passed']}/{results['total']} checks passed.")
    raise SystemExit(0 if results["passed"] == results["total"] else 1)


if __name__ == "__main__":
    main()
