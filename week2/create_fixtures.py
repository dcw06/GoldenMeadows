"""Preserve supplied excerpts and add explicitly marked supplemental simulation data."""
from __future__ import annotations

import shutil
import textwrap
from pathlib import Path

from week2.common import DATA, WORKSPACE, digest, write_json


def make_pdf(path, title, paragraphs, table=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(.08, .95, title, fontsize=13, weight="bold", va="top")
    y = .90
    for paragraph in paragraphs:
        for line in textwrap.wrap(paragraph, 91):
            fig.text(.08, y, line, fontsize=9, va="top")
            y -= .022
        y -= .013
    if table:
        ax = fig.add_axes([.08, .10, .84, .20])
        ax.axis("off")
        grid = ax.table(cellText=table[1:], colLabels=table[0], loc="center", cellLoc="left")
        grid.auto_set_font_size(False)
        grid.set_fontsize(9)
        grid.scale(1, 1.7)
    fig.text(.08, .045, "SUPPLEMENTAL SYNTHETIC FIXTURE - not an employer-supplied report", fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main():
    corpus = DATA / "corpus"
    news = DATA / "news"
    corpus.mkdir(parents=True, exist_ok=True)
    news.mkdir(parents=True, exist_ok=True)
    manifest = []

    def record(path, company, kind, origin, period):
        manifest.append({"path": str(path.relative_to(DATA)), "company": company,
                         "source_type": kind, "origin": origin, "period": period,
                         "simulated": True, "sha256": __import__('hashlib').sha256(path.read_bytes()).hexdigest()})

    supplied = [("10K_Reports/Vertex_Energy_Solutions_FY2023_10K.txt", "Vertex", "annual_report", "FY2023"),
                ("10K_Reports/Aether_Retail_Group_FY2023_10K.txt", "Aether", "annual_report", "FY2023"),
                ("Earnings_Transcripts/Vertex_Energy_Solutions_Q3_2023_Earnings_Call.txt", "Vertex", "earnings_call", "Q3 2023")]
    for relative, company, kind, period in supplied:
        source = WORKSPACE / relative
        if not source.exists():
            raise FileNotFoundError(f"Required supplied excerpt missing: {source}")
        destination = corpus / source.name
        shutil.copyfile(source, destination)
        record(destination, company, kind, "supplied_excerpt", period)

    summit = corpus / "Summit_Bank_Corp_FY2023_10K.pdf"
    make_pdf(summit, "SUMMIT BANK CORP - FY2023 SIMULATED ANNUAL EXCERPT", [
        "ITEM 1. BUSINESS",
        "Summit Bank Corp (SMTB) is a fictional regional bank serving commercial and retail customers.",
        "ITEM 1A. RISK FACTORS",
        "Commercial real estate represents 28% of the loan portfolio. Uninsured deposits represent 34% of deposits. Higher deposit rates and borrower refinancing risk could pressure earnings.",
        "ITEM 7. MANAGEMENT'S DISCUSSION & ANALYSIS",
        "FY2023 net interest margin declined to 2.9% from 3.4% in FY2022 as deposit funding costs repriced faster than fixed-rate assets. Management plans to expand relationship deposits and shorten securities duration. Loan-loss provisions rose to $90 million from $55 million. These figures are supplemental synthetic assumptions.",
        "Selected Financial Data (USD millions except ratios):"
    ], [["Metric", "FY2023", "FY2022"], ["Net interest income", "580", "612"],
        ["Net interest margin", "2.9%", "3.4%"], ["Loan-loss provision", "90", "55"],
        ["Net income", "150", "192"]])
    record(summit, "Summit", "annual_report", "supplemental_synthetic", "FY2023")
    transcripts = {
        "Aether": """AETHER RETAIL GROUP - Q3 2023 EARNINGS CALL
DATE: November 9, 2023
SUPPLEMENTAL SYNTHETIC FIXTURE
CEO:
Comparable store sales fell 2%. E-commerce remains a strategic priority. We expect holiday promotions to clear seasonal inventory, with pressure on margins.
CFO:
We are piloting demand forecasting and regional fulfillment partnerships. We have not published a quantified FY2024 operating margin target in this excerpt.
""",
        "Summit": """SUMMIT BANK CORP - Q3 2023 EARNINGS CALL
DATE: October 26, 2023
SUPPLEMENTAL SYNTHETIC FIXTURE
CEO:
Relationship deposits are our priority as customers seek higher yields. Deposit funding costs continue to rise.
CFO:
We are increasing credit monitoring for commercial real estate borrowers. No FY2024 net interest margin guidance is supplied here.
"""}
    for company, text in transcripts.items():
        path = corpus / f"{company}_Q3_2023_Earnings_Call.txt"
        path.write_text(text)
        record(path, company, "earnings_call", "supplemental_synthetic", "Q3 2023")
    industry = corpus / "Renewable_Energy_Storage_2023.pdf"
    make_pdf(industry, "RENEWABLE ENERGY STORAGE - 2023 MARKET LANDSCAPE", [
        "MARKET OVERVIEW",
        "This supplemental fictional industry report identifies grid resilience, renewable integration and industrial electrification as demand drivers for modular energy storage.",
        "RISKS AND TECHNOLOGY",
        "Mineral supply concentration, incentive uncertainty and emerging solid-state batteries create execution risks. Lithium-iron-phosphate systems emphasize safety and lifetime; changing battery chemistry may alter supply needs.",
        "LIMITATIONS",
        "This fixture supplies no market-size estimate, market-share ranking or FY2024 revenue forecast. It is qualitative context only."
    ])
    record(industry, "Industry", "industry_report", "supplemental_synthetic", "2023")

    articles = [
        ("vertex-win", "2023-11-03", "Vertex wins major storage contract", "$VRTX Vertex Energy Solutions reported strong order growth and a profitable new storage contract. Management expects higher earnings.", "Positive"),
        ("aether-warning", "2023-11-10", "Aether warns of falling profit", "$AETH Aether Retail Group warned that weak demand and inventory markdowns will reduce operating profit. Earnings fell sharply.", "Negative"),
        ("summit-calendar", "2023-10-20", "Summit announces earnings call date", "$SMTB Summit Bank Corp will hold its quarterly earnings conference call on October 26 at 10 a.m. The presentation will be available on its website.", "Neutral"),
        ("vertex-cost", "2023-11-04", "Vertex faces higher material costs", "$VRTX Vertex Energy Solutions lowered its margin forecast following a supplier disruption and higher input costs. Profitability is under pressure.", "Negative"),
        ("aether-plan", "2023-11-11", "Aether outlines inventory initiative", "$AETH Aether Retail Group plans to pilot a new inventory planning system. Management did not provide earnings guidance for the pilot.", "Neutral"),
        ("summit-growth", "2023-10-27", "Summit reports improved fee income", "$SMTB Summit Bank Corp reported a 15% increase in fee income, exceeding expectations and supporting higher profits.", "Positive"),
    ]
    import html
    cards = []
    labels = {}
    for identifier, date, headline, body, label in articles:
        cards.append(f'<article class="news-item" data-id="{identifier}"><h2>{html.escape(headline)}</h2><time datetime="{date}">{date}</time><div class="body">{html.escape(body)}</div></article>')
        labels[identifier] = label
    (news / "simulated_market_news.html").write_text('<!doctype html><html><head><title>Supplemental simulated market news</title></head><body><h1>SUPPLEMENTAL SYNTHETIC NEWS</h1>' + "\n".join(cards) + '</body></html>')
    make_pdf(news / "broker_research.pdf", "CRESTWOOD CAPITAL - SIMULATED RESEARCH NOTE", [
        "Headline: Vertex profitability under pressure despite revenue growth",
        "Date: 2024-02-15",
        "Source: Crestwood Capital (fictional)",
        "Tickers: $VRTX",
        "Research: Vertex Energy Solutions faces deteriorating profitability due to rising raw material costs. Operating income fell despite higher revenue. We see significant downside risk to near-term earnings. These are supplemental fictional research opinions.",
        "Selected metrics (USD millions):"
    ], [["Metric", "FY2023", "FY2022"], ["Revenue", "845.2", "716.5"],
        ["Operating income", "64.1", "98.7"], ["Operating margin", "7.6%", "13.8%"]])
    labels["broker_research.pdf:1"] = "Negative"
    write_json(news / "expected_labels.json", {"purpose": "Small author-labeled synthetic smoke set; not an independent sentiment benchmark", "labels": labels})
    write_json(DATA / "corpus_manifest.json", manifest)
    write_json(DATA / "availability.json", {"supplied": [x[0] for x in supplied],
               "missing": ["Summit employer report", "Aether and Summit employer transcripts", "Industry report", "Advanced_RAG_Implementation_Guide.md", "Evaluation_Template.xlsx", "Simulated_News_Data_Package.zip", "Sentiment_Analysis_Starter_Code.py"],
               "policy": "Supplied excerpts are unchanged; missing data supplemented with explicitly labeled fictional fixtures."})
    print(f"Prepared {len(manifest)} corpus documents and seven news/research items.")


if __name__ == "__main__":
    main()
