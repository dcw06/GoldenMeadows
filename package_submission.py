"""Build and validate a credential-free, allowlisted Weeks 1 and 2 submission ZIP."""
from __future__ import annotations

import hashlib
import html
import json
import re
import shutil
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
DESTINATION = ROOT / "submission"
PACKAGE = "Week_1_and_2_Alan"
ROOT_FILES = ["README.md", "SUBMISSION_CHECKLIST.md", "TASK_1_REPORT.md", "TASK_1_REPORT.pdf",
              "WEEK_1_SUBMISSION.md", "WEEK_2_SUBMISSION.md", "WEEKS_1_2_AUDIT.md",
              "SUBMISSION_START_HERE.md", "requirements.txt", ".env.example", ".gitignore",
              "constituents-financials.csv", "finance_rag.py", "evaluate_finance.py",
              "export_task1_report.py", "test_finance_cli.py", "audit_week1_week2.py",
              "package_submission.py"]
FOLDERS = ["10K_Reports", "Earnings_Transcripts", "evaluation", "project_apollo", "week2", "audit"]
SUFFIXES = {".py", ".md", ".txt", ".json", ".csv", ".html", ".pdf", ".png", ".xlsx", ".ipynb", ".npy", ".log"}
EXCLUDED_PARTS = {"__pycache__", ".pytest_cache", ".matplotlib-cache", ".cache", "cache"}


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inline(text):
    """Render the simple Markdown subset used in these report files."""
    text = html.escape(text)
    def link(match):
        target = match.group(2)
        if target.endswith(".md") and not target.startswith("http"):
            target = target[:-3] + ".html"
        return f'<a href="{target}">{match.group(1)}</a>'
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    return re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)


def render_markdown(source, destination):
    lines = source.read_text().splitlines()
    blocks, index = [], 0
    while index < len(lines):
        line = lines[index]
        if not line.strip():
            index += 1
            continue
        if line.startswith("```"):
            index += 1
            code = []
            while index < len(lines) and not lines[index].startswith("```"):
                code.append(lines[index])
                index += 1
            blocks.append("<pre><code>" + html.escape("\n".join(code)) + "</code></pre>")
            index += 1
            continue
        heading = re.match(r"^(#{1,6})\s+(.*)", line)
        if heading:
            level = len(heading.group(1))
            blocks.append(f"<h{level}>{inline(heading.group(2))}</h{level}>")
            index += 1
            continue
        if line.startswith("|"):
            rows = []
            while index < len(lines) and lines[index].startswith("|"):
                row = lines[index]
                if not re.fullmatch(r"[\s|:-]+", row):
                    tag = "th" if not rows else "td"
                    rows.append("<tr>" + "".join(f"<{tag}>{inline(c.strip())}</{tag}>" for c in row.strip("|").split("|")) + "</tr>")
                index += 1
            blocks.append('<div class="table-wrap"><table>' + "\n".join(rows) + "</table></div>")
            continue
        bullet = re.match(r"^(- |\d+\. )(.+)", line)
        if bullet:
            ordered = bullet.group(1) != "- "
            tag = "ol" if ordered else "ul"
            items = []
            while index < len(lines):
                found = re.match(r"^(?:- |\d+\. )(.+)", lines[index])
                if not found:
                    break
                parts = [found.group(1)]
                index += 1
                while index < len(lines) and lines[index].strip() and lines[index].startswith("  "):
                    parts.append(lines[index].strip())
                    index += 1
                items.append("<li>" + inline(" ".join(parts)) + "</li>")
            blocks.append(f"<{tag}>" + "\n".join(items) + f"</{tag}>")
            continue
        paragraph = [line]
        index += 1
        while index < len(lines) and lines[index].strip() and not re.match(r"^(#|\||```|- |\d+\. )", lines[index]):
            paragraph.append(lines[index])
            index += 1
        blocks.append("<p>" + inline(" ".join(paragraph)) + "</p>")
    title = next((line.lstrip("# ") for line in lines if line.startswith("# ")), source.stem)
    page = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>""" + html.escape(title) + """</title><style>
body{font:16px/1.6 system-ui,sans-serif;color:#183044;background:#f3f5f7;margin:0}
main{max-width:1100px;margin:32px auto;padding:40px;background:white;border:1px solid #d9e2e9}
h1{font-size:30px;line-height:1.2}h2{margin-top:32px;font-size:22px}a{color:#126199}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:12px;border:1px solid #d9e2e9;text-align:left;vertical-align:top}th{background:#edf3f7}
.table-wrap{overflow-x:auto}pre{padding:18px;background:#eef3f6;overflow:auto}code{font-size:13px}li{margin:8px 0}
@media print{body{background:white}main{border:0;margin:0;padding:0}h2{break-after:avoid}tr{break-inside:avoid}a{color:inherit}}
</style></head><body><main>""" + "\n".join(blocks) + "</main></body></html>"
    destination.write_text(page)


def selected_paths():
    paths = [ROOT / filename for filename in ROOT_FILES]
    for folder in FOLDERS:
        for path in sorted((ROOT / folder).rglob("*")):
            relative = path.relative_to(ROOT)
            if not path.is_file() or path.is_symlink() or any(part in EXCLUDED_PARTS for part in relative.parts):
                continue
            if "models" in relative.parts and relative.as_posix() != "week2/models/manifest.json":
                continue
            if path.suffix in SUFFIXES:
                paths.append(path)
    return sorted(set(paths))


def scan_credentials(stage):
    # Compare against configured secret values without printing or packaging them.
    from dotenv import dotenv_values
    secrets = [v.encode() for k, v in dotenv_values(ROOT / ".env").items()
               if v and len(v) >= 12 and any(word in k.upper() for word in ["KEY", "TOKEN", "SECRET", "PASSWORD"])]
    count = 0
    for path in stage.rglob("*"):
        if not path.is_file():
            continue
        count += 1
        data = path.read_bytes()
        blobs = [data]
        if path.suffix in {".xlsx", ".docx", ".zip"}:
            with ZipFile(path) as archive:
                blobs.extend(archive.read(name) for name in archive.namelist())
        if any(secret in blob for secret in secrets for blob in blobs):
            raise ValueError(f"Configured credential detected in {path.relative_to(stage)}; packaging stopped")
    return count


def main():
    from bs4 import BeautifulSoup
    from openpyxl import load_workbook
    from pypdf import PdfReader
    DESTINATION.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="submission-build-") as temporary:
        stage = Path(temporary) / PACKAGE
        for path in selected_paths():
            target = stage / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            if target.suffix == ".log":
                target.write_text(target.read_text().replace(str(ROOT), "<project>"))
        shutil.copyfile(stage / "SUBMISSION_START_HERE.md", stage / "START_HERE.md")
        source_db = ROOT / "week2/outputs/market_sentiment.db"
        with sqlite3.connect(f"file:{source_db}?mode=ro", uri=True) as source:
            with sqlite3.connect(stage / "week2/outputs/market_sentiment.db") as target:
                source.backup(target)
                assert target.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
                assert target.execute("SELECT count(*) FROM news").fetchone()[0] == 7
        for markdown in stage.rglob("*.md"):
            render_markdown(markdown, markdown.with_suffix(".html"))
        links = 0
        for page in stage.rglob("*.html"):
            soup = BeautifulSoup(page.read_text(), "html.parser")
            for anchor in soup.find_all("a", href=True):
                target = anchor["href"]
                if target.startswith(("https:", "http:", "#", "mailto:")):
                    continue
                assert (page.parent / target.split("#")[0]).exists(), (str(page.relative_to(stage)), target)
                links += 1
        assert len(PdfReader(stage / "TASK_1_REPORT.pdf").pages) == 2
        assert load_workbook(stage / "week2/outputs/Evaluation_Completed.xlsx", read_only=True)["RAG Evaluation"].max_row == 8
        assert load_workbook(stage / "project_apollo/Tool_Evaluation_Completed.xlsx", read_only=True)["Tool Evaluation"].max_row == 14
        audit = json.loads((stage / "audit/results.json").read_text())
        assert audit["passed"] == audit["total"] == 12
        scanned = scan_credentials(stage)
        verification = {"prepared_at": datetime.now(timezone.utc).isoformat(),
                        "credential_scan": "No configured secrets found in allowlisted files or workbook contents",
                        "files_scanned": scanned, "html_local_links_checked": links,
                        "database": "consistent backup; integrity ok; seven records",
                        "reports_and_workbooks": "two-page RAG PDF and both workbooks validated",
                        "audit": "12/12 checks passed; see audit/pytest.log for test count",
                        "excluded": [".env", "virtual environment", "model weights", "caches", "SQLite sidecars"],
                        "qualification": "Ready for prototype submission with disclosed substitute data and RAG limitations; not production certification"}
        (stage / "PACKAGE_VERIFICATION.json").write_text(json.dumps(verification, indent=2))
        manifest = {str(path.relative_to(stage)): {"sha256": checksum(path), "bytes": path.stat().st_size}
                    for path in sorted(stage.rglob("*")) if path.is_file()}
        (stage / "PACKAGE_MANIFEST.json").write_text(json.dumps(manifest, indent=2))
        archive_path = DESTINATION / f"{PACKAGE}.zip"
        with ZipFile(archive_path, "w", ZIP_DEFLATED) as archive:
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    archive.write(path, str(path.relative_to(stage.parent)))
        with ZipFile(archive_path) as archive:
            assert archive.testzip() is None
            for name, item in manifest.items():
                assert hashlib.sha256(archive.read(PACKAGE + "/" + name)).hexdigest() == item["sha256"]
            assert not any(Path(name).name == ".env" for name in archive.namelist())
        zip_sha = checksum(archive_path)
        (DESTINATION / f"{PACKAGE}.zip.sha256").write_text(f"{zip_sha}  {archive_path.name}\n")
        (DESTINATION / "PACKAGE_VERIFICATION.json").write_text(json.dumps({**verification, "archive_sha256": zip_sha,
                                                                         "archive_integrity": "CRC and all manifest hashes verified"}, indent=2))
        print(f"Prepared {archive_path.relative_to(ROOT)}: {len(manifest) + 1} files; {archive_path.stat().st_size:,} bytes; {links} local browser links verified")


if __name__ == "__main__":
    main()
