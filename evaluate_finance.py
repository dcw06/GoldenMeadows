"""Save numerical/tool/retrieval evidence; optionally evaluate four live answers.

Run: python evaluate_finance.py [--live]
The live run stops on the first provider failure and records a sanitized error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path

# Evaluation artifacts are local; do not publish traces from the user's .env.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
if __name__ == "__main__":
    os.environ["USE_TORCH"] = "0"

import finance_rag as rag

OUTPUT = Path(__file__).with_name("evaluation")
CASES = [
    {"question": "Which company has the largest market cap? Give the exact USD amount and CSV row.",
     "symbol": "NVDA", "company": "Nvidia", "values": [5009871732736], "row": 352},
    {"question": "Which company has the highest reported dividend yield? Give the percentage and CSV row.",
     "symbol": "CAG", "company": "Conagra Brands", "values": [8.52], "row": 121},
    {"question": "What are AAPL's price, P/E ratio, and market cap? Give exact values and CSV row.",
     "symbol": "AAPL", "company": "Apple", "values": [333.02, 38.90, 4891182891008], "row": 41},
]
LIVE_CASES = CASES + [
    {"question": "Use search_company_facts to retrieve AAPL's company description. Which sector is it in? Cite the CSV row.",
     "symbol": "AAPL", "company": "Apple", "values": [], "row": 41,
     "required_text": "Technology Hardware, Storage & Peripherals", "required_tool": "search_company_facts"}
]


def grade_answer(answer: str, case: dict) -> dict:
    numbers = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", answer.replace(",", ""))]
    return {
        "company": any(name.casefold() in answer.casefold() for name in [case["symbol"], case["company"]]),
        "numbers": all(any(math.isclose(value, n, rel_tol=1e-8, abs_tol=0.005)
                           for n in numbers) for value in case["values"]),
        "citation": rag.DATA_PATH.name in answer and bool(
            re.search(rf"row\s*[:#]?\s*{case['row']}\b", answer, re.I)),
        "required_text": case.get("required_text", "").casefold() in answer.casefold(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    frame = rag.load_financial_data()
    store = rag.build_vector_store(frame)
    _, analyze = rag.make_tools(frame, store)
    checks = []
    for case in CASES:
        answer = rag.offline_answer(case["question"], frame)
        grades = grade_answer(answer, case)
        checks.append({"question": case["question"], "answer": answer,
                       "checks": grades, "passed": all(grades.values())})

    tool_checks = []
    for metric in ["Market Cap", "Price/Earnings", "Dividend Yield"]:
        reported = frame.dropna(subset=[metric])
        for operation, ascending in [("largest", False), ("smallest", True)]:
            actual = json.loads(analyze.invoke({"operation": operation, "metric": metric, "limit": 3}))
            expected = reported.sort_values(metric, ascending=ascending, kind="stable").head(3)
            passed = [x["symbol"] for x in actual] == expected["Symbol"].tolist()
            passed = passed and all(x["value"] == frame.loc[x["row"] - 2, metric] for x in actual)
            tool_checks.append({"operation": operation, "metric": metric, "passed": bool(passed)})
        actual = json.loads(analyze.invoke({"operation": "average", "metric": metric}))
        tool_checks.append({"operation": "average", "metric": metric,
                            "passed": actual["companies_used"] == len(reported) and
                            math.isclose(actual["average"], sum(reported[metric]) / len(reported))})
    for ticker, metric in [("NOT_A_TICKER", "Price"),
                           (frame.loc[frame["Price/Earnings"].isna(), "Symbol"].iloc[0], "Price/Earnings")]:
        result = analyze.invoke({"operation": "lookup", "metric": metric, "ticker": ticker})
        tool_checks.append({"operation": "missing lookup", "ticker": ticker,
                            "passed": result == "No matching rows with a reported value."})

    retrieval = []
    for query, symbol in [("NVDA", "NVDA"), ("CAG", "CAG"), ("AAPL", "AAPL"),
                          ("Apple", "AAPL"), ("Nvidia", "NVDA"), ("Conagra Brands", "CAG")]:
        pure = [d.metadata["symbol"] for d in store.similarity_search(query, k=5)]
        hybrid = [d.metadata["symbol"] for d in rag.retrieve_company_facts(query, frame, store)]
        retrieval.append({"query": query, "expected": symbol, "hash_top5": pure,
                          "hybrid_top5": hybrid, "hash_hit": symbol in pure, "hybrid_hit": symbol in hybrid})

    evidence = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "dataset_sha256": hashlib.sha256(rag.DATA_PATH.read_bytes()).hexdigest(),
                "rows": len(frame), "offline_answers": checks, "structured_tools": tool_checks,
                "retrieval": retrieval,
                "scope": "Offline and tool tests do not measure generated chatbot accuracy."}
    (OUTPUT / "offline_results.json").write_text(json.dumps(evidence, indent=2))
    print(f"Offline numerical/citation checks: {sum(x['passed'] for x in checks)}/{len(checks)}")
    print(f"Structured tool checks: {sum(x['passed'] for x in tool_checks)}/{len(tool_checks)}")
    print(f"Hash retrieval hit@5: {sum(x['hash_hit'] for x in retrieval)}/{len(retrieval)}")
    print(f"Hybrid retrieval hit@5: {sum(x['hybrid_hit'] for x in retrieval)}/{len(retrieval)}")
    if args.live:
        live = {"timestamp_utc": evidence["timestamp_utc"], "model": "gpt-4.1-mini",
                "dataset_sha256": evidence["dataset_sha256"], "results": [], "status": "completed"}
        try:
            agent = rag.build_agent(frame, store)
            for case in LIVE_CASES:
                result = agent.invoke({"messages": [{"role": "user", "content": case["question"]}]},
                                      config={"recursion_limit": 12})
                answer = result["messages"][-1].text
                grades = grade_answer(answer, case)
                calls = [c["name"] for m in result["messages"] for c in getattr(m, "tool_calls", [])]
                grades["used_evidence_tool"] = any(c in {"search_company_facts", "analyze_financial_data"} for c in calls)
                if "required_tool" in case:
                    grades["required_tool"] = case["required_tool"] in calls
                live["results"].append({"question": case["question"], "answer": answer,
                                        "checks": grades, "tool_calls": calls, "passed": all(grades.values())})
        except Exception as exc:
            live.update(status="blocked", error_type=type(exc).__name__,
                        error_code=str(getattr(exc, "code", "") or ""),
                        http_status=getattr(exc, "status_code", None))
        (OUTPUT / "live_results.json").write_text(json.dumps(live, indent=2))
        print("Live evaluation:", live["status"], live.get("error_type", ""), live.get("error_code", ""))
    if not all(x["passed"] for x in checks + tool_checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
