import hashlib
import json

import pytest

from week2.common import DATA, MODELS, WORKSPACE
from week2.rag import FinancialRAG, financial_windows, heading_type


def test_section_types():
    assert heading_type("ITEM 1A. RISK FACTORS") == "risk_factors"
    assert heading_type("MD&A - Performance Drivers:") == "mda"
    assert heading_type("(Table: Selected Financial Data)") == "financial_statements"


def test_supplied_files_remain_unchanged():
    manifest = json.loads((DATA / "corpus_manifest.json").read_text())
    for entry in manifest:
        assert hashlib.sha256((DATA / entry["path"]).read_bytes()).hexdigest() == entry["sha256"]
        if entry["origin"] == "supplied_excerpt":
            folder = "10K_Reports" if entry["source_type"] == "annual_report" else "Earnings_Transcripts"
            original = WORKSPACE / folder / entry["path"].split("/")[-1]
            assert original.read_bytes() == (DATA / entry["path"]).read_bytes()


@pytest.fixture(scope="module")
def rag():
    if not (MODELS / "manifest.json").exists():
        pytest.skip("Run python -m week2.prepare_models for local model integration tests")
    return FinancialRAG()


def test_chunk_budget_and_financial_table_integrity(rag):
    for doc in rag.documents:
        assert len(rag.embedder.tokenizer.encode(doc.page_content, add_special_tokens=False)) <= 190
    statements = [d for d in rag.documents if d.metadata["company"] == "Vertex" and d.metadata["section"] == "financial_statements"]
    assert any("FY2023" in d.page_content and "13.8%" in d.page_content for d in statements)


def test_metadata_filters_apply_before_ranking(rag):
    hits = rag.retrieve("Compare supplier and deposit concentration", companies=["Vertex", "Summit"], section="risk_factors")
    assert {d["company"] for d in hits} == {"Vertex", "Summit"}
    assert all(d["section"] == "risk_factors" for d in hits)
    assert rag.retrieve("anything", companies=["Missing"]) == []


def test_every_table_window_repeats_period_headers(rag):
    text = "Selected Financial Data (USD millions)\n| Metric | FY2023 | FY2022 |\n|---|---|---|\n"
    text += "\n".join(f"| Metric{i} | {i + 100}.5 | {i + 80}.2 |" for i in range(30))
    windows = list(financial_windows(text, rag.embedder.tokenizer))
    assert len(windows) > 1
    assert all("FY2023" in window and "FY2022" in window and "USD millions" in window for window in windows)
    for i in range(30):
        assert sum(f"Metric{i} |" in window for window in windows) == 1


def test_original_period_error_survives_ingestion(rag):
    hits = rag.retrieve("Vertex gross margin FY26 comparison", companies=["Vertex"], section="mda")
    assert any("FY26" in d["text"] for d in hits)
