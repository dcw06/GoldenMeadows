import hashlib
import json

import pytest

from week2.build_reports import load_reviewed_results


def test_changed_answers_cannot_reuse_old_review(tmp_path):
    path = tmp_path / "rag_evaluation.json"
    path.write_text(json.dumps({"results": [{"answer": "first response"}]}))
    (tmp_path / "rag_review_summary.json").write_text(json.dumps({
        "evaluation_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}))
    assert load_reviewed_results(tmp_path)[0]["results"][0]["answer"] == "first response"
    path.write_text(json.dumps({"results": [{"answer": "different response"}]}))
    with pytest.raises(ValueError, match="Review the current answers"):
        load_reviewed_results(tmp_path)
