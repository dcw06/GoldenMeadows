"""Evaluate saved FinBERT output on explicitly synthetic author-labeled examples."""
import json
import sqlite3

from week2.common import DATA, OUTPUT, utc_now, write_json
from week2.sentiment_pipeline import FinBERT


def main():
    expected = json.loads((DATA / "news/expected_labels.json").read_text())
    with sqlite3.connect(OUTPUT / "market_sentiment.db") as conn:
        conn.row_factory = sqlite3.Row
        rows = [dict(row) for row in conn.execute("SELECT external_id,headline,sentiment_label,sentiment_score,confidence,probabilities,model_version FROM news ORDER BY external_id")]
    for row in rows:
        row["expected"] = expected["labels"][row["external_id"]]
        row["correct"] = row["sentiment_label"] == row["expected"]
        row["probabilities"] = json.loads(row["probabilities"])
    model = FinBERT()
    long_text = "The company announced its quarterly reporting date. " * 150 + " Profit fell sharply due to higher costs."
    long_result = model.score(long_text)
    assert long_result["window_count"] > 1
    assert abs(sum(long_result["probabilities"].values()) - 1) < 1e-5
    result = {"evaluated_at": utc_now(), "correct": sum(x["correct"] for x in rows), "total": len(rows),
              "scope": expected["purpose"], "records": rows, "long_text_check": long_result,
              "long_text_note": "Verifies complete token coverage and probability normalization, not label accuracy."}
    write_json(OUTPUT / "sentiment_evaluation.json", result)
    print(f"Synthetic sentiment label agreement: {result['correct']}/{result['total']}; long input: {long_result['window_count']} windows, {long_result['token_count']} tokens")


if __name__ == "__main__":
    main()
