"""S&P 500 financial RAG chatbot using LangChain, FAISS, and Deep Agents.

Examples:
    python finance_rag.py --test
    python finance_rag.py --offline
    python finance_rag.py --ask "Which company has the largest market cap?"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

# Week 1 uses hash/API embeddings, never a local PyTorch model. LangChain's
# optional Transformers tokenizer import otherwise loads PyTorch alongside FAISS,
# whose bundled OpenMP runtime conflicts on macOS. Limit this setting to this CLI;
# Week 2 keeps its normal PyTorch backend in a separate command process.
if __name__ == "__main__":
    os.environ["USE_TORCH"] = "0"

import numpy as np
import pandas as pd
from deepagents import create_deep_agent
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from dotenv import load_dotenv

DATA_PATH = Path(__file__).with_name("constituents-financials.csv")
ENV_PATH = Path(__file__).with_name(".env")

# Always load the .env beside this script, even when the command is launched
# from another working directory. Existing shell variables take precedence.
load_dotenv(dotenv_path=ENV_PATH, override=False)

REQUIRED_COLUMNS = {
    "Symbol",
    "Name",
    "Sector",
    "Price",
    "Price/Earnings",
    "Dividend Yield",
    "Earnings/Share",
    "52 Week Low",
    "52 Week High",
    "Market Cap",
    "EBITDA",
    "Price/Sales",
    "Price/Book",
    "SEC Filings",
}
NUMERIC_COLUMNS = [
    "Price",
    "Price/Earnings",
    "Dividend Yield",
    "Earnings/Share",
    "52 Week Low",
    "52 Week High",
    "Market Cap",
    "EBITDA",
    "Price/Sales",
    "Price/Book",
]


def get_openai_api_key() -> str:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key or key == "your-openai-api-key-here":
        raise RuntimeError(
            f"Set OPENAI_API_KEY in {ENV_PATH} before using OpenAI."
        )
    return key


def has_openai_key() -> bool:
    try:
        get_openai_api_key()
    except RuntimeError:
        return False
    return True


class HashEmbeddings(Embeddings):
    """Deterministic local embeddings for an API-free demonstration."""

    def __init__(self, size: int = 768) -> None:
        self.size = size

    def _embed(self, text: str) -> list[float]:
        vector = np.zeros(self.size, dtype=np.float32)
        for token in re.findall(r"[a-z0-9.&'-]+", text.lower()):
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            vector[int.from_bytes(digest, "big") % self.size] += 1
        norm = np.linalg.norm(vector)
        return (vector / norm if norm else vector).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def load_financial_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the downloaded S&P 500 data and validate its schema."""
    frame = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {', '.join(sorted(missing))}")
    frame[NUMERIC_COLUMNS] = frame[NUMERIC_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    )
    if frame.empty:
        raise ValueError("The financial dataset is empty.")
    return frame


def display_number(value: float, style: str = "number") -> str:
    if pd.isna(value):
        return "not reported"
    if style == "usd":
        return f"${value:,.2f}"
    if style == "usd_large":
        return f"${value:,.0f}"
    if style == "percent":
        return f"{100 * value:.2f}%"
    return f"{value:,.2f}"


def rows_to_documents(frame: pd.DataFrame) -> list[Document]:
    """Convert company rows into natural-language, citation-ready documents."""
    documents = []
    for index, row in frame.iterrows():
        content = (
            f"{row['Name']} ({row['Symbol']}) is an S&P 500 company in the "
            f"{row['Sector']} sector. Price: {display_number(row['Price'], 'usd')}; "
            f"P/E ratio: {display_number(row['Price/Earnings'])}; dividend yield: "
            f"{display_number(row['Dividend Yield'], 'percent')}; earnings per share: "
            f"{display_number(row['Earnings/Share'], 'usd')}; 52-week low: "
            f"{display_number(row['52 Week Low'], 'usd')}; 52-week high: "
            f"{display_number(row['52 Week High'], 'usd')}; market capitalization: "
            f"{display_number(row['Market Cap'], 'usd_large')}; EBITDA: "
            f"{display_number(row['EBITDA'], 'usd_large')}; price/sales: "
            f"{display_number(row['Price/Sales'])}; price/book: "
            f"{display_number(row['Price/Book'])}."
        )
        documents.append(
            Document(
                page_content=content,
                metadata={
                    "source": DATA_PATH.name,
                    "row": index + 2,
                    "symbol": row["Symbol"],
                    "company": row["Name"],
                    "sec_filings": row["SEC Filings"],
                },
            )
        )
    return documents


def select_embeddings(use_openai: bool) -> Embeddings:
    if not use_openai:
        return HashEmbeddings()
    return OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=get_openai_api_key(),
    )


def build_vector_store(frame: pd.DataFrame, use_openai: bool = False) -> FAISS:
    return FAISS.from_documents(rows_to_documents(frame), select_embeddings(use_openai))


def format_documents(documents: list[Document]) -> str:
    return "\n\n".join(
        f"{doc.page_content}\n[Source: {doc.metadata['source']}, "
        f"row {doc.metadata['row']}]"
        for doc in documents
    )


def retrieve_company_facts(
    query: str, frame: pd.DataFrame, vector_store: FAISS, k: int = 5
) -> list[Document]:
    """Resolve exact identifiers first, then fill remaining slots semantically."""
    k = max(1, min(k, 10))
    exact_symbols = set(match_tickers(query, frame))
    semantic_hits = vector_store.similarity_search(query, k=k + len(exact_symbols))
    exact_documents = [
        doc
        for doc in rows_to_documents(frame[frame["Symbol"].isin(exact_symbols)])
    ]
    # Rebuild the correct original CSV row because a filtered frame retains its index.
    combined = exact_documents + semantic_hits
    unique: list[Document] = []
    seen = set()
    for doc in combined:
        symbol = doc.metadata["symbol"]
        if symbol not in seen:
            unique.append(doc)
            seen.add(symbol)
        if len(unique) == k:
            break
    return unique


def make_tools(frame: pd.DataFrame, vector_store: FAISS):
    @tool
    def search_company_facts(query: str, k: int = 5) -> str:
        """Retrieve company facts by company, ticker, sector, or financial concept."""
        return format_documents(retrieve_company_facts(query, frame, vector_store, k))

    @tool
    def analyze_financial_data(
        operation: str,
        metric: str,
        ticker: str = "",
        sector: str = "",
        limit: int = 5,
    ) -> str:
        """Run exact tabular analysis.

        operation must be one of: lookup, largest, smallest, average.
        metric must exactly match a CSV numeric column, for example Market Cap,
        Price/Earnings, Dividend Yield, Earnings/Share, Price, or EBITDA.
        ticker and sector are optional filters.
        """
        if metric not in NUMERIC_COLUMNS:
            return f"Invalid metric. Choose one of: {', '.join(NUMERIC_COLUMNS)}"
        subset = frame.copy()
        if ticker:
            subset = subset[subset["Symbol"].str.casefold() == ticker.casefold()]
        if sector:
            subset = subset[
                subset["Sector"].str.contains(sector, case=False, na=False, regex=False)
            ]
        subset = subset.dropna(subset=[metric])
        if subset.empty:
            return "No matching rows with a reported value."
        if operation == "average":
            return json.dumps(
                {
                    "metric": metric,
                    "average": float(subset[metric].mean()),
                    "companies_used": len(subset),
                    "source": DATA_PATH.name,
                }
            )
        if operation == "largest":
            result = subset.nlargest(max(1, min(limit, 10)), metric)
        elif operation == "smallest":
            result = subset.nsmallest(max(1, min(limit, 10)), metric)
        elif operation == "lookup":
            result = subset.head(max(1, min(limit, 10)))
        else:
            return "Invalid operation. Use lookup, largest, smallest, or average."
        records = []
        for index, row in result.iterrows():
            records.append(
                {
                    "symbol": row["Symbol"],
                    "company": row["Name"],
                    "sector": row["Sector"],
                    "metric": metric,
                    "value": float(row[metric]),
                    "source": DATA_PATH.name,
                    "row": int(index + 2),
                }
            )
        return json.dumps(records)

    return search_company_facts, analyze_financial_data


def build_agent(frame: pd.DataFrame, vector_store: FAISS):
    api_key = get_openai_api_key()
    tools = make_tools(frame, vector_store)
    return create_deep_agent(
        model=ChatOpenAI(
            model="gpt-4.1-mini",
            temperature=0,
            api_key=api_key,
            timeout=30,
            max_retries=0,
        ),
        tools=list(tools),
        system_prompt=(
            "You are a careful S&P 500 financial-data analyst. Use "
            "search_company_facts for qualitative or company-specific questions and "
            "analyze_financial_data for exact lookup, ranking, filtering, or averages. "
            "Never infer a ranking from semantic search. Use only tool evidence, cite "
            "the CSV filename and row, explain calculations, preserve units, and say "
            "when data is missing. Dividend Yield is stored as a decimal. The dataset "
            "is a snapshot, not live market data. Do not give investment advice."
        ),
    )


def match_tickers(query: str, frame: pd.DataFrame) -> list[str]:
    """Short tickers must be uppercase, dollar-prefixed, or the whole query.

    This prevents ordinary words such as 'a', 'on' and 'it' from resolving to
    company symbols while allowing an explicit query like 'A' or '$a'.
    """
    found = []
    for symbol in sorted(frame["Symbol"], key=len, reverse=True):
        escaped = re.escape(symbol)
        explicit = query.strip().casefold() == symbol.casefold() or re.search(rf"\${escaped}\b", query, re.I)
        flags = 0 if len(symbol) <= 3 else re.I
        if explicit or re.search(rf"\b{escaped}\b", query, flags):
            found.append(symbol)
    return found


def offline_answer(question: str, frame: pd.DataFrame) -> str:
    """Deterministic reference answers for representative questions."""
    query = question.lower()
    if any(term in query for term in ["debt", "tomorrow", "next year", "forecast", "predict", "historical"]):
        return "Offline mode supports snapshot price, P/E and market-cap profiles, plus two rankings. This request needs evidence or analysis outside that mode."
    if "largest" in query and "market cap" in query:
        row = frame.loc[frame["Market Cap"].idxmax()]
        return (
            f"{row['Name']} ({row['Symbol']}) has the largest reported market cap at "
            f"{display_number(row['Market Cap'], 'usd_large')} "
            f"[Source: {DATA_PATH.name}, row {row.name + 2}]."
        )
    if ("highest" in query or "largest" in query) and "dividend" in query:
        row = frame.loc[frame["Dividend Yield"].idxmax()]
        return (
            f"{row['Name']} ({row['Symbol']}) has the highest reported dividend yield "
            f"at {display_number(row['Dividend Yield'], 'percent')} "
            f"[Source: {DATA_PATH.name}, row {row.name + 2}]."
        )
    tickers = match_tickers(question, frame)
    ticker = tickers[0] if len(tickers) == 1 else None
    supported_profile = ticker and (
        question.strip().lstrip("$").casefold() == ticker.casefold()
        or any(term in query for term in ["price", "p/e", "market cap"])
    )
    if supported_profile:
        row = frame[frame["Symbol"] == ticker].iloc[0]
        return (
            f"{row['Name']} ({ticker}) has a price of "
            f"{display_number(row['Price'], 'usd')}, P/E ratio of "
            f"{display_number(row['Price/Earnings'])}, and market cap of "
            f"{display_number(row['Market Cap'], 'usd_large')} "
            f"[Source: {DATA_PATH.name}, row {row.name + 2}]."
        )
    return (
        "Offline mode supports company/ticker lookups, largest-market-cap, and "
        "highest-dividend-yield questions. Use --ask for open-ended analysis."
    )


TEST_CASES = [
    ("Which company has the largest market cap?", "NVDA"),
    ("Which company has the highest dividend yield?", "CAG"),
    ("What are AAPL's price, P/E ratio, and market cap?", "AAPL"),
]


def run_tests(frame: pd.DataFrame, vector_store: FAISS) -> bool:
    passed = 0
    print(f"Dataset: {len(frame)} companies, {len(frame.columns)} columns")
    print(f"Missing numeric values: {int(frame[NUMERIC_COLUMNS].isna().sum().sum())}")
    for question, expected in TEST_CASES:
        answer = offline_answer(question, frame)
        answer_ok = expected in answer
        # Targeted fact lookup is the appropriate retrieval-recall test. Rankings
        # are calculated over the complete table instead of semantic top-k results.
        retrieval_query = expected
        hits = retrieve_company_facts(retrieval_query, frame, vector_store, k=5)
        retrieval_ok = any(doc.metadata["symbol"] == expected for doc in hits)
        ok = answer_ok and retrieval_ok
        passed += int(ok)
        print(f"\nQuestion: {question}\nAnswer: {answer}")
        print(f"Expected company retrieved by ticker: {retrieval_ok}")
        print(f"Result: {'PASS' if ok else 'FAIL'}")
    print(f"\nOffline smoke checks: {passed}/{len(TEST_CASES)} ({passed / len(TEST_CASES):.0%})")
    print("This checks expected tickers, not numerical or generated-answer accuracy.")
    return passed == len(TEST_CASES)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--ask", metavar="QUESTION")
    modes.add_argument("--offline", action="store_true")
    modes.add_argument("--test", action="store_true")
    parser.add_argument("--openai-embeddings", action="store_true")
    args = parser.parse_args()

    frame = load_financial_data()
    store = build_vector_store(frame, args.openai_embeddings)
    if args.test:
        raise SystemExit(0 if run_tests(frame, store) else 1)
    if args.ask:
        result = build_agent(frame, store).invoke(
            {"messages": [{"role": "user", "content": args.ask}]}
        )
        print(result["messages"][-1].text)
        return
    print("Offline S&P 500 chatbot. Type 'quit' to exit.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"quit", "exit"}:
            break
        print(f"Bot: {offline_answer(question, frame)}")


if __name__ == "__main__":
    main()
