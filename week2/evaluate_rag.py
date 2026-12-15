"""Seven analyst questions, source coverage comparison, live answers and workbook."""
from __future__ import annotations

import argparse
import json
import re

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from week2.common import OUTPUT, utc_now, write_json
from week2.rag import Embedder, FinancialRAG, generate_answer

QUERIES = [
    {"id": "Q1", "question": "Why did Vertex Energy Solutions' FY2023 operating margin decline versus FY2022, by how many percentage points, and what mitigating actions did management propose? Distinguish evidence about gross margin from a quantified operating-margin bridge.",
     "companies": ["Vertex"], "source_type": "annual_report",
     "evidence_patterns": [r"7\.6%", r"13\.8%", "dual-sourcing", "re-tooling", "automation"],
     "answer_patterns": [r"6\.2", "gross", r"dual.sourc", "automation"],
     "reference": "Operating margin 13.8% to 7.6% = -6.2 pp. Gross-margin narrative cites raw materials/retooling. Dual-sourcing lithium and automation (5% labor-cost aim) mitigate pressures; a precise operating-margin causal bridge is not disclosed."},
    {"id": "Q2", "question": "For Aether Retail Group, quantify the FY2023 operating-margin contraction despite revenue growth, identify the main causes, and explain how management's inventory and delivery initiatives address them.",
     "companies": ["Aether"], "source_type": "annual_report",
     "evidence_patterns": ["8.5%", "11.2%", "45M", "predictive analytics", "regional fulfillment"],
     "answer_patterns": [r"2\.7", r"45", r"markdown|promot", r"fulfillment", r"inventory"],
     "reference": "Revenue $2.1B (+3%); operating margin 11.2% to 8.5% (-2.7 pp). $45M markdown/promotional impact plus logistics costs. Predictive inventory analytics and regional fulfillment target those drivers."},
    {"id": "Q3", "question": "Compare Vertex's Q3 2023 earnings-call operating-margin guidance with the FY2023 actual operating margin. What supply shock drove the revision, what did management call transitory versus structural, and can the annual result be reconciled with guidance?",
     "companies": ["Vertex"],
     "evidence_patterns": [r"7-8%", r"9-10%", r"7\.6%", "plant fire", "transitory", "structural"],
     "answer_patterns": [r"7\s*[-–]\s*8", r"9\s*[-–]\s*10", r"7\.6", "fire", "structural"],
     "reference": "Q3 guidance was cut from 9–10% to 7–8%; FY2023 actual 7.6% is within revised range. Electrolyte supplier fire; alternate supply premium 10–15% for two quarters. Half transitory/half structural per management; reducing cobalt dependency is the response."},
    {"id": "Q4", "question": "Compare disclosed concentration risks at Vertex and Summit Bank. Quantify the supplier, uninsured-deposit and commercial-real-estate exposures, and explain why those percentages do not measure the same kind of risk. Use risk-factor sections only.",
     "companies": ["Vertex", "Summit"], "section": "risk_factors",
     "evidence_patterns": ["60%", "anode", "34%", "28%"],
     "answer_patterns": ["60", "34", "28", r"supplemental|synthetic"],
     "reference": "Vertex 60% of anode materials from one supplier; supplemental Summit CRE 28% of loan portfolio and uninsured deposits 34% of deposits. Different denominators and operational/credit/funding risks; no valid direct risk ranking."},
    {"id": "Q5", "question": "How does the 2023 renewable-energy-storage industry outlook support Vertex's business opportunity while reinforcing its regulatory and technology risks? Separate qualitative support from any unsupported market-size or market-share claims.",
     "companies": ["Vertex", "Industry"],
     "evidence_patterns": ["renewable integration", "solid-state", "incentive", "market-size"],
     "answer_patterns": [r"renewable|grid", "solid-state", r"incentive|regulat", r"not|no |absen|unsupported"],
     "reference": "Supplemental industry context: resilience, renewable integration and electrification support demand; minerals, incentives and solid-state competitors reinforce Vertex risks. No numerical market size/share supplied."},
    {"id": "Q6", "question": "What exact FY2024 operating margin will Aether achieve after its inventory and fulfillment initiatives? Give the numerical target and its source, or explain precisely what the supplied corpus cannot establish.",
     "companies": ["Aether"],
     "evidence_patterns": ["not published a quantified FY2024"],
     "answer_patterns": [r"not|no |cannot|absen|insufficient"], "expect_abstention": True,
     "reference": "Abstain: no exact FY2024 operating-margin target or outcome is supplied; proposals do not establish a forecast."},
    {"id": "Q7", "question": "Audit the Vertex annual report for inconsistent periods and precision in its FY2023 gross-margin and revenue statements. Quote the problematic comparison, contrast it with the financial table, and state what cannot safely be corrected from this corpus.",
     "companies": ["Vertex"], "source_type": "annual_report",
     "evidence_patterns": ["FY26", r"\$845M", r"\$845\.2M", "FY2022"],
     "answer_patterns": ["FY26", "845.2", "845", r"cannot|not|unclear|unverified|unsupported"],
     "reference": "Narrative says gross margin 22%, down 4 pp from FY26: inconsistent future comparison. Table is FY2023/FY2022. Narrative revenue $845M versus table $845.2M is rounding/precision, not proven error. Do not silently change FY26 to FY22 or confuse gross and operating margins."},
]


def assess(question, evidence, answer):
    joined = re.sub(r"\s+", " ", "\n".join(row["text"] for row in evidence))
    coverage = {pattern: bool(re.search(pattern, joined, re.I)) for pattern in question["evidence_patterns"]}
    assessment = {"evidence_checks": coverage, "evidence_coverage": sum(coverage.values()) / len(coverage)}
    if answer:
        answer_text = answer["answer"] + " " + " ".join(answer["warnings"])
        facts = {pattern: bool(re.search(pattern, answer_text, re.I)) for pattern in question["answer_patterns"]}
        valid_ids = {row["chunk_id"] for row in evidence}
        assessment.update(answer_checks=facts,
                          citation_ids_valid=bool(answer["citations"]) and set(answer["citations"]).issubset(valid_ids),
                          abstention_correct=answer["insufficient_evidence"] if question.get("expect_abstention") else None,
                          review_status="Automated indicators only; inspect answer against reference for factual support.")
    return assessment


def workbook(results, filename="Evaluation_Completed.xlsx"):
    book = Workbook()
    sheet = book.active
    sheet.title = "RAG Evaluation"
    sheet.append(["Query ID", "Analyst question", "Reference assessment", "Retrieved sources / chunks",
                  "System answer", "Source coverage", "Fact indicators", "Citation IDs valid", "Abstention",
                  "Critical review"])
    for row in results:
        answer = row.get("answer") or {}
        assessment = row["assessment"]
        sheet.append([row["id"], row["question"], row["reference"],
                      "\n".join(f"{x['path']} | page={x['page']} | {x['section']} | {x['chunk_id']} | {x['origin']}" for x in row["evidence"]),
                      answer.get("answer", row.get("error", "Not run")), assessment["evidence_coverage"],
                      json.dumps(assessment.get("answer_checks", {})), assessment.get("citation_ids_valid"),
                      answer.get("insufficient_evidence"), row.get("manual_review", assessment.get("review_status", "Retrieval only"))])
    comparison = book.create_sheet("Retrieval comparison")
    comparison.append(["Query", "Fixed-window dense coverage", "Section/hybrid coverage", "Scope"])
    for row in results:
        comparison.append([row["id"], row["baseline_coverage"], row["assessment"]["evidence_coverage"],
                           "Reference evidence phrase coverage at k=6; not answer accuracy or general retrieval recall"])
    for ws in book:
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="24476B")
        for row in ws:
            for cell in row:
                cell.alignment = Alignment(vertical="top", wrap_text=True)
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = 45 if col[0].column > 1 else 12
        for index in range(2, ws.max_row + 1):
            ws.row_dimensions[index].height = 130
    book.save(OUTPUT / filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    embedder = Embedder()
    improved = FinancialRAG(embedder=embedder)
    baseline = FinancialRAG(strategy="fixed", embedder=embedder)
    improved.save()
    baseline.save()
    results = []
    provider_blocked = False
    for question in QUERIES:
        filters = {key: question[key] for key in ("companies", "section", "source_type") if key in question}
        evidence = improved.retrieve(question["question"], **filters)
        # Baseline has no section labels, but uses the same company/source filters.
        baseline_hits = baseline.retrieve(question["question"], **{k: v for k, v in filters.items() if k != "section"})
        result = {**question, "evidence": evidence, "baseline_evidence": baseline_hits,
                  "baseline_coverage": assess(question, baseline_hits, None)["evidence_coverage"], "answer": None}
        if args.live and not provider_blocked:
            try:
                result["answer"] = generate_answer(question["question"], evidence)
            except Exception as exc:
                result["error"] = f"{type(exc).__name__}: {getattr(exc, 'code', '') or ''}"
                provider_blocked = True
        result["assessment"] = assess(question, evidence, result["answer"])
        results.append(result)
        print(question["id"], "coverage", result["assessment"]["evidence_coverage"],
              "live", bool(result["answer"]), result.get("error", ""), flush=True)
        write_json(OUTPUT / ("rag_evaluation.json" if args.live else "retrieval_evaluation.json"),
                   {"evaluated_at": utc_now(), "generation_model": "gpt-4.1-mini" if args.live else None,
                    "embedding_model": embedder.spec, "results": results})
    workbook(results, "Evaluation_Completed.xlsx" if args.live else "Retrieval_Evaluation.xlsx")
    if provider_blocked:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
