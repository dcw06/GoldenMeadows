"""Scheduled local HTML/PDF -> FinBERT -> SQLite pipeline for simulated news."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import logging
import re
import signal
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path

from bs4 import BeautifulSoup

from week2.common import DATA, MODELS, OUTPUT, digest, model_spec, utc_now, write_json

LOG = logging.getLogger("week2.sentiment")
ALIASES = {"VRTX": "Vertex Energy Solutions", "AETH": "Aether Retail Group", "SMTB": "Summit Bank Corp"}


def normalize(text):
    return re.sub(r"\s+", " ", text).strip()


def entities(text):
    symbols = set(re.findall(r"\$([A-Z][A-Z0-9.]{0,9})\b", text))
    symbols.update(symbol for symbol, name in ALIASES.items() if name.casefold() in text.casefold())
    return [{"ticker": symbol, "company": ALIASES.get(symbol), "namespace": "fictional_week2"}
            for symbol in sorted(symbols)]


def make_item(identifier, headline, published, source, body, page=None, tables=None):
    headline, body = normalize(headline), normalize(body)
    if not headline or not body:
        raise ValueError("Headline and article text are required.")
    published = datetime.fromisoformat(published.replace("Z", "+00:00")).date().isoformat()
    payload = {"headline": headline, "published_date": published, "source": source,
               "text": body, "page": page, "entities": entities(headline + " " + body),
               "tables": tables or [], "simulated": True,
               "fixture_origin": "supplemental_synthetic"}
    payload["content_hash"] = digest(json.dumps(payload, sort_keys=True))
    payload["item_id"] = digest(source + ":" + identifier)
    payload["external_id"] = identifier
    return payload


def parse_html(path):
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    for unwanted in soup(["script", "style", "nav"]):
        unwanted.decompose()
    cards = soup.select("article.news-item")
    if not cards:
        raise ValueError("No article.news-item elements; source layout may have changed.")
    items, errors = [], []
    for index, card in enumerate(cards):
        try:
            title, timestamp, body = card.select_one("h2"), card.select_one("time"), card.select_one(".body")
            if title is None or timestamp is None or body is None:
                raise ValueError("Required headline, time or body element missing.")
            identifier = card.get("data-id")
            if not identifier:
                raise ValueError("Stable data-id required.")
            items.append(make_item(identifier, title.get_text(" ", strip=True), timestamp["datetime"],
                                   path.name, body.get_text(" ", strip=True)))
        except (ValueError, KeyError) as exc:
            errors.append({"source": path.name, "record": index, "error": str(exc)})
    return items, errors


def parse_pdf(path):
    import pdfplumber
    items, errors = [], []
    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, 1):
            try:
                # Preserve ruled tables separately and exclude their text from sentiment.
                tables = page.find_tables()
                def outside_tables(obj):
                    return not any(table.bbox[0] <= obj.get("x0", -1) <= table.bbox[2]
                                   and table.bbox[1] <= obj.get("top", -1) <= table.bbox[3]
                                   for table in tables)
                text = page.filter(outside_tables).extract_text() or ""
                headline = re.search(r"^Headline:\s*(.+)$", text, re.M)
                published = re.search(r"^Date:\s*(\d{4}-\d{2}-\d{2})\s*$", text, re.M)
                body = re.search(r"Research:\s*(.*?)(?:Selected metrics|SUPPLEMENTAL SYNTHETIC|\Z)", text, re.S)
                if not all([headline, published, body]):
                    raise ValueError("PDF note metadata/text missing; scanned PDFs need OCR.")
                ticker_line = re.search(r"^Tickers:.*$", text, re.M)
                article = (ticker_line.group(0) + " " if ticker_line else "") + body.group(1)
                items.append(make_item(f"{path.name}:{number}", headline.group(1), published.group(1),
                                       path.name, article, page=number, tables=[table.extract() for table in tables]))
            except ValueError as exc:
                errors.append({"source": path.name, "record": number, "error": str(exc)})
    if not items and not errors:
        raise ValueError("PDF has no pages or research notes.")
    return items, errors


class FinBERT:
    def __init__(self):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        spec = model_spec("finbert")
        self.version = spec["repo"] + "@" + spec["revision"]
        path = MODELS / spec["directory"]
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).eval()
        self.labels = {int(i): label.lower() for i, label in self.model.config.id2label.items()}
        if set(self.labels.values()) != {"positive", "negative", "neutral"}:
            raise ValueError("Unexpected FinBERT label mapping.")
        torch.set_num_threads(2)

    def score(self, text):
        import torch
        ids = self.tokenizer.encode(text, add_special_tokens=False, truncation=False)
        if not ids:
            raise ValueError("Cannot score empty text.")
        # Non-overlapping windows cover the whole article rather than truncating it.
        windows = [ids[i:i + 480] for i in range(0, len(ids), 480)]
        probabilities = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}
        for window in windows:
            encoded = self.tokenizer.prepare_for_model(window, return_tensors="pt")
            encoded = {k: v.unsqueeze(0) for k, v in encoded.items()}
            with torch.inference_mode():
                distribution = torch.softmax(self.model(**encoded).logits, dim=-1)[0].tolist()
            for index, value in enumerate(distribution):
                probabilities[self.labels[index]] += value * len(window) / len(ids)
        label = max(probabilities, key=probabilities.get)
        return {"sentiment_label": label.title(), "sentiment_score": probabilities["positive"] - probabilities["negative"],
                "confidence": probabilities[label], "probabilities": probabilities,
                "token_count": len(ids), "window_count": len(windows), "model_version": self.version}


def connect(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS news (
            item_id TEXT PRIMARY KEY, external_id TEXT NOT NULL, headline TEXT NOT NULL,
            published_date TEXT NOT NULL, source TEXT NOT NULL, page INTEGER,
            text TEXT NOT NULL, entities TEXT NOT NULL, tables_json TEXT NOT NULL,
            content_hash TEXT NOT NULL, sentiment_label TEXT NOT NULL
                CHECK(sentiment_label IN ('Positive','Neutral','Negative')),
            sentiment_score REAL NOT NULL CHECK(sentiment_score BETWEEN -1 AND 1),
            confidence REAL NOT NULL CHECK(confidence BETWEEN 0 AND 1),
            probabilities TEXT NOT NULL, token_count INTEGER NOT NULL, window_count INTEGER NOT NULL,
            model_version TEXT NOT NULL, simulated INTEGER NOT NULL,
            fixture_origin TEXT NOT NULL, first_seen TEXT NOT NULL, last_seen TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY, started_at TEXT NOT NULL, finished_at TEXT,
            status TEXT NOT NULL, extracted INTEGER DEFAULT 0, scored INTEGER DEFAULT 0,
            unchanged INTEGER DEFAULT 0, rejected INTEGER DEFAULT 0, error TEXT
        );
        CREATE TABLE IF NOT EXISTS rejects (
            run_id TEXT REFERENCES runs(run_id), source TEXT, record TEXT, error TEXT
        );
        CREATE INDEX IF NOT EXISTS news_published_date ON news(published_date);
    """)
    return connection


@contextmanager
def run_lock(path):
    with path.open("a") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another pipeline process holds the database lock.") from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def run_once(news_dir, database, scorer, export_dir=None):
    database.parent.mkdir(parents=True, exist_ok=True)
    with run_lock(database.with_suffix(".lock")):
        conn = connect(database)
        run_id, started = str(uuid.uuid4()), utc_now()
        try:
            with conn:
                conn.execute("INSERT INTO runs(run_id,started_at,status) VALUES(?,?,'running')", (run_id, started))
            items, errors = [], []
            for name, parser in [("simulated_market_news.html", parse_html), ("broker_research.pdf", parse_pdf)]:
                try:
                    extracted, rejected = parser(news_dir / name)
                    items.extend(extracted)
                    errors.extend(rejected)
                except Exception as exc:
                    errors.append({"source": name, "record": "file", "error": f"{type(exc).__name__}: {exc}"})
            # Reject conflicting duplicate source IDs instead of silently overwriting.
            unique = {}
            for item in items:
                prior = unique.get(item["item_id"])
                if prior and prior["content_hash"] != item["content_hash"]:
                    raise ValueError("Conflicting content for the same source item ID.")
                unique[item["item_id"]] = item
            scored, unchanged = 0, 0
            with conn:
                for error in errors:
                    conn.execute("INSERT INTO rejects VALUES(?,?,?,?)", (run_id, error["source"], str(error["record"]), error["error"]))
                for item in unique.values():
                    existing = conn.execute("SELECT content_hash,model_version FROM news WHERE item_id=?", (item["item_id"],)).fetchone()
                    if existing and existing["content_hash"] == item["content_hash"] and existing["model_version"] == scorer.version:
                        conn.execute("UPDATE news SET last_seen=? WHERE item_id=?", (started, item["item_id"]))
                        unchanged += 1
                        continue
                    result = scorer.score(item["headline"] + ". " + item["text"])
                    record = {**item, **result, "first_seen": started, "last_seen": started}
                    record["tables_json"] = json.dumps(record.pop("tables"))
                    for field in ["entities", "probabilities"]:
                        record[field] = json.dumps(record[field])
                    columns = list(record)
                    update = ",".join(f"{c}=excluded.{c}" for c in columns if c not in {"item_id", "first_seen"})
                    conn.execute(f"INSERT INTO news ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)}) "
                                 f"ON CONFLICT(item_id) DO UPDATE SET {update}", list(record.values()))
                    scored += 1
                status = "failed" if not unique else "partial" if errors else "success"
                conn.execute("UPDATE runs SET finished_at=?,status=?,extracted=?,scored=?,unchanged=?,rejected=? WHERE run_id=?",
                             (utc_now(), status, len(unique), scored, unchanged, len(errors), run_id))
            summary = {"run_id": run_id, "status": status, "extracted": len(unique), "scored": scored,
                       "unchanged": unchanged, "rejected": len(errors)}
            if export_dir:
                export_dir.mkdir(parents=True, exist_ok=True)
                records = [dict(row) for row in conn.execute("SELECT * FROM news ORDER BY published_date,item_id")]
                for record in records:
                    for field in ["entities", "probabilities", "tables_json"]:
                        record[field] = json.loads(record[field])
                write_json(export_dir / "sentiment_latest.json", records)
                write_json(export_dir / "pipeline_latest_run.json", summary)
                if records:
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                    with (export_dir / f"sentiment_{stamp}.csv").open("w", newline="") as handle:
                        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
                        writer.writeheader()
                        writer.writerows({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()} for row in records)
            LOG.info(json.dumps(summary))
            return summary
        except Exception as exc:
            with conn:
                conn.execute("UPDATE runs SET finished_at=?,status='failed',error=? WHERE run_id=?",
                             (utc_now(), f"{type(exc).__name__}: {exc}", run_id))
            raise
        finally:
            conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--news-dir", type=Path, default=DATA / "news")
    parser.add_argument("--database", type=Path, default=OUTPUT / "market_sentiment.db")
    parser.add_argument("--interval-seconds", type=float, default=0, help="0 runs once; positive values schedule repeats after each run")
    parser.add_argument("--max-runs", type=int, default=0, help="0 repeats until interrupted when an interval is set")
    args = parser.parse_args()
    if args.interval_seconds < 0 or args.max_runs < 0:
        parser.error("Interval and max-runs must be nonnegative.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(OUTPUT / "pipeline.log")])
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    scorer = FinBERT()
    count, failed = 0, False
    while not stop.is_set():
        try:
            result = run_once(args.news_dir, args.database, scorer, OUTPUT)
            failed = result["status"] != "success" or failed
        except Exception:
            LOG.exception("Pipeline cycle failed")
            failed = True
        count += 1
        if not args.interval_seconds or (args.max_runs and count >= args.max_runs):
            break
        stop.wait(args.interval_seconds)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
