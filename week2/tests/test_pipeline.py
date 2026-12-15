import json
import sqlite3
from pathlib import Path

import pytest

from week2.common import DATA
from week2.sentiment_pipeline import entities, make_item, parse_html, parse_pdf, run_lock, run_once


class StubScorer:
    """Storage tests isolate inference; the real model is exercised separately."""
    version = "test-only"

    def __init__(self):
        self.calls = 0

    def score(self, text):
        self.calls += 1
        return {"sentiment_label": "Neutral", "sentiment_score": 0.0, "confidence": 1.0,
                "probabilities": {"positive": 0.0, "negative": 0.0, "neutral": 1.0},
                "token_count": 10, "window_count": 1, "model_version": self.version}


def test_html_fields_entities_and_invalid_record(tmp_path):
    source = (DATA / "news/simulated_market_news.html").read_text()
    source += '<article class="news-item"><h2>Broken</h2></article>'
    path = tmp_path / "news.html"
    path.write_text(source)
    records, rejects = parse_html(path)
    assert len(records) == 6 and len(rejects) == 1
    assert records[0]["published_date"] == "2023-11-03"
    assert records[0]["entities"][0]["ticker"] == "VRTX"
    assert all(x["simulated"] for x in records)


def test_layout_drift_fails_loudly(tmp_path):
    path = tmp_path / "news.html"
    path.write_text("<p>A changed site without article cards</p>")
    with pytest.raises(ValueError, match="layout"):
        parse_html(path)


def test_iso_timestamp_and_invalid_calendar_date():
    assert make_item("1", "headline", "2023-11-03T10:30:00Z", "test", "body")["published_date"] == "2023-11-03"
    with pytest.raises(ValueError):
        make_item("1", "headline", "2023-02-30", "test", "body")


def test_pdf_preserves_tables_and_excludes_them_from_sentiment():
    records, errors = parse_pdf(DATA / "news/broker_research.pdf")
    assert not errors and len(records) == 1
    assert records[0]["page"] == 1
    assert records[0]["tables"][0][1] == ["Revenue", "845.2", "716.5"]
    assert "716.5" not in records[0]["text"]


def test_fictional_entities_not_real_company_resolution():
    result = entities("$VRTX met Aether Retail Group and $UNKNOWN.")
    assert {x["ticker"] for x in result} == {"VRTX", "AETH", "UNKNOWN"}
    assert all(x["namespace"] == "fictional_week2" for x in result)


def test_idempotence_and_updated_content(tmp_path):
    import shutil
    news = tmp_path / "news"
    shutil.copytree(DATA / "news", news)
    database = tmp_path / "test.db"
    scorer = StubScorer()
    first = run_once(news, database, scorer)
    second = run_once(news, database, scorer)
    assert first["scored"] == 7 and second["unchanged"] == 7
    assert scorer.calls == 7
    html = news / "simulated_market_news.html"
    html.write_text(html.read_text().replace("strong order growth", "very strong order growth"))
    third = run_once(news, database, scorer)
    assert third["scored"] == 1 and third["unchanged"] == 6
    with sqlite3.connect(database) as conn:
        assert conn.execute("SELECT count(*) FROM news").fetchone()[0] == 7
        assert conn.execute("SELECT count(*) FROM runs WHERE status='success'").fetchone()[0] == 3


def test_model_failure_rolls_back_articles_and_records_failed_run(tmp_path):
    class BrokenScorer(StubScorer):
        def score(self, text):
            if self.calls:
                raise RuntimeError("model failed")
            return super().score(text)
    database = tmp_path / "test.db"
    with pytest.raises(RuntimeError, match="model failed"):
        run_once(DATA / "news", database, BrokenScorer())
    with sqlite3.connect(database) as conn:
        assert conn.execute("SELECT count(*) FROM news").fetchone()[0] == 0
        assert conn.execute("SELECT status FROM runs").fetchone()[0] == "failed"


def test_missing_pdf_records_partial_failure(tmp_path):
    import shutil
    shutil.copyfile(DATA / "news/simulated_market_news.html", tmp_path / "simulated_market_news.html")
    database = tmp_path / "test.db"
    result = run_once(tmp_path, database, StubScorer())
    assert result["status"] == "partial" and result["scored"] == 6 and result["rejected"] == 1
    with sqlite3.connect(database) as conn:
        assert conn.execute("SELECT source FROM rejects").fetchone()[0] == "broker_research.pdf"


def test_empty_inputs_are_failure(tmp_path):
    result = run_once(tmp_path, tmp_path / "test.db", StubScorer())
    assert result["status"] == "failed" and result["extracted"] == 0


def test_concurrent_process_lock(tmp_path):
    path = tmp_path / "pipeline.lock"
    with run_lock(path):
        with pytest.raises(RuntimeError, match="Another pipeline"):
            with run_lock(path):
                pytest.fail("Concurrent run should have been refused")
