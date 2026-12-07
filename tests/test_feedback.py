"""Roadmap item 9: thumbs-down feedback -> review queue -> regression set. Langfuse is never called: the trace
data below has the shape Langfuse returns for a `rag-chat` span (checked against a live trace, 2026-12-05)."""

import csv
import json
import sys

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from app.api import routes
from app.api.main import create_app
from evals import eval_data, feedback, run_experiment

TRACE = "0123456789abcdef0123456789abcdef"
SPAN_INPUT = json.dumps(
    {
        "args": ["What was 3M's operating income in 2022?", []],
        "kwargs": {"user_id": "key:5f69c36b", "session_id": None, "tags": ["api"], "use_cache": True},
    }
)
SPAN_OUTPUT = json.dumps(
    {
        "answer": "3M's operating income in 2022 was $6,539 million [1].",
        "sources": [{"text": "...", "doc_name": "3M_2022_10K", "page": 50, "score": 0.83, "company": "3M"}],
        "status": "ok",
        "cache_hit": False,
    }
)
KNOWN = {
    "what was 3m's fy2018 capital expenditure": {"split": "test", "id": "financebench_id_0001"},
    "what is nike's fy2019 current ratio": {"split": "dev", "id": "financebench_id_0002"},
    "what was amd's 2022 revenue": {"split": "regression", "id": "fb-aaaaaaaaaaaa"},
}


def _fb(trace_id: str, comment: str = "") -> dict:
    return {"trace_id": trace_id, "date": "2026-12-05", "environment": "development", "comment": comment}


def _chat(question: str, history_turns: int = 0, cache_hit: bool = False) -> dict:
    return {
        "question": question,
        "history_turns": history_turns,
        "answer": "An answer [1].",
        "status": "ok",
        "cache_hit": cache_hit,
        "sources": [{"doc": "3M_2022_10K", "page": 51}],
    }


# --------------------------------------------------------------------------- reading feedback and traces


@pytest.mark.parametrize(
    ("value", "down"), [(False, True), (0.0, True), (0, True), (True, False), (1.0, False), (None, False)]
)
def test_thumbs_down_detection_handles_boolean_and_numeric_scores(value, down):
    assert feedback._is_thumbs_down(value) is down


def test_parse_chat_span_reads_question_answer_and_1_based_sources():
    chat = feedback.parse_chat_span(SPAN_INPUT, SPAN_OUTPUT)
    assert chat["question"] == "What was 3M's operating income in 2022?"
    assert chat["answer"].startswith("3M's operating income")
    assert chat["status"] == "ok" and chat["history_turns"] == 0 and not chat["cache_hit"]
    assert chat["sources"] == [{"doc": "3M_2022_10K", "page": 51}]  # stored 0-based, shown 1-based


def test_parse_chat_span_counts_history_turns():
    span = json.dumps({"args": ["And in 2023?", [{"role": "user"}, {"role": "assistant"}]], "kwargs": {}})
    assert feedback.parse_chat_span(span, "{}")["history_turns"] == 1


# --------------------------------------------------------------------------- the review queue


def test_queue_drops_test_questions_and_duplicates_and_flags_the_rest():
    fbs = [_fb(f"{i:032x}") for i in range(7)]
    chats = {
        fbs[0]["trace_id"]: _chat("What was 3M's FY2018 capital expenditure?"),  # held-out test: never queued
        fbs[1]["trace_id"]: _chat("What is Nike's FY2019 current ratio?"),  # dev duplicate: flagged
        fbs[2]["trace_id"]: _chat("And how did that compare to 2021?", history_turns=2),
        fbs[3]["trace_id"]: _chat("and how did that compare to 2021"),  # same question again
        fbs[4]["trace_id"]: None,  # trace not found
        fbs[5]["trace_id"]: _chat("What was AMD's 2022 revenue?", cache_hit=True),
        fbs[6]["trace_id"]: _chat("Email me at jane.doe@example.com: what was Pfizer's 2021 R&D?"),
    }
    rows, skipped = feedback.build_queue(fbs, chats, KNOWN)
    assert [r["question"][:20] for r in rows] == [
        "What is Nike's FY201",
        "And how did that com",
        "What was AMD's 2022 ",
        "Email me at <EMAIL>:",  # PII masked before it reaches the sheet
    ]
    assert skipped == {
        "held-out test question (never queued)": 1,
        "same question already in this queue": 1,
        "trace not found": 1,
    }
    flags = [r["flags"] for r in rows]
    assert "dev question financebench_id_0002" in flags[0]
    assert "rewrite as a standalone question" in flags[1]
    assert "already a regression case" in flags[2] and "served from cache" in flags[2]
    assert rows[0]["case_id"] == f"fb-{fbs[1]['trace_id'][:12]}" and rows[0]["sources"] == "3M_2022_10K p.51"
    assert all(r["decision"] == "" and r["gold_answer"] == "" for r in rows)  # a human fills these in


# --------------------------------------------------------------------------- reviewed rows -> regression items


def _row(**kw) -> dict:
    base = {
        "case_id": "fb-0123456789ab",
        "trace_id": TRACE,
        "question": "What was 3M's operating income in 2022?",
        "decision": "add",
        "kind": "answerable",
        "gold_answer": "$6,539 million",
        "gold_doc": "3M_2022_10K",
        "gold_page": "51",
        "notes": "Consolidated Statement of Income",
    }
    return {**base, **kw}


def test_to_item_matches_the_eval_item_shape():
    item = feedback.to_item(_row(), "2026-12-05")
    assert item["input"] == {"question": "What was 3M's operating income in 2022?"}
    assert item["expected_output"] == {
        "answer": "$6,539 million",
        "justification": "Consolidated Statement of Income",
        "evidence": [{"doc_name": "3M_2022_10K", "page": 50}],  # 0-based, like the FinanceBench evidence
        "should_abstain": False,
    }
    assert item["metadata"] == {
        "id": "fb-0123456789ab",
        "kind": "answerable",
        "source": "user_feedback",
        "trace_id": TRACE,
        "added": "2026-12-05",
    }
    unanswerable = feedback.to_item(_row(kind="unanswerable", gold_answer="", gold_doc=""), "2026-12-05")
    assert unanswerable["expected_output"]["should_abstain"] and unanswerable["expected_output"]["answer"] is None


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"kind": "maybe"}, "kind must be one of"),
        ({"gold_answer": ""}, "needs gold_answer"),
        ({"gold_page": "0"}, "1-based"),
        ({"gold_page": "p51"}, "1-based"),
        ({"question": " "}, "question is empty"),
    ],
)
def test_to_item_rejects_incomplete_reviews(override, message):
    with pytest.raises(ValueError, match=message):
        feedback.to_item(_row(**override), "2026-12-05")


def test_reviewed_items_counts_every_row_and_masks_gold_answers():
    rows = [
        _row(case_id="fb-1", gold_answer="$6,539 million; ask bob@corp.com"),
        _row(case_id="fb-2", decision=""),
        _row(case_id="fb-3", decision="skip"),
        _row(case_id="fb-4", question="What was AMD's 2022 revenue?"),  # already collected
        _row(case_id="fb-5", decision="maybe"),
        _row(case_id=""),  # blank line in the sheet
    ]
    items, counts = feedback.reviewed_items(rows, KNOWN, "2026-12-05")
    assert [i["metadata"]["id"] for i in items] == ["fb-1"]
    assert items[0]["expected_output"]["answer"] == "$6,539 million; ask <EMAIL>"
    assert counts == {
        "added": 1,
        "not reviewed yet": 1,
        "skipped by the reviewer": 1,
        "already in the regression set": 1,
        "unknown decision 'maybe'": 1,
    }


def test_a_held_out_test_question_can_never_be_added():
    """The reviewer could paste a test question into the sheet; the regression set runs next to tuning runs."""
    with pytest.raises(ValueError, match="held-out test question"):
        feedback.reviewed_items([_row(question="What was 3M's FY2018 capital expenditure?")], KNOWN, "2026-12-05")


def test_add_appends_new_cases_once_and_the_split_loads_them(tmp_path, monkeypatch):
    path = tmp_path / "regression.jsonl"
    monkeypatch.setattr(eval_data, "REGRESSION_PATH", path)
    monkeypatch.setattr(feedback, "REGRESSION_PATH", path)
    monkeypatch.setattr(feedback, "known_questions", lambda: dict(KNOWN))
    sheet = tmp_path / "review.csv"
    with sheet.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=feedback.SHEET_COLUMNS)
        writer.writeheader()
        writer.writerow({c: _row(case_id="fb-b").get(c, "") for c in feedback.SHEET_COLUMNS})
        writer.writerow({c: _row(case_id="fb-a", question="Q two?").get(c, "") for c in feedback.SHEET_COLUMNS})

    assert feedback.add(sheet)["added"] == 2
    again = feedback.add(sheet)  # re-running the same sheet must not duplicate cases
    assert again["added"] == 0 and again["already in the regression set"] == 2
    items = eval_data.load_items("regression")
    assert [i["metadata"]["id"] for i in items] == ["fb-a", "fb-b"]  # sorted, like dev and test
    assert path.read_text(encoding="utf-8").count("\n") == 2


def test_regression_split_is_empty_without_reviewed_cases(tmp_path, monkeypatch):
    monkeypatch.setattr(eval_data, "REGRESSION_PATH", tmp_path / "missing.jsonl")
    assert eval_data.load_items("regression") == []
    with pytest.raises(ValueError):
        eval_data.load_items("train")


def test_run_experiment_exits_cleanly_on_an_empty_regression_split(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(eval_data, "REGRESSION_PATH", tmp_path / "missing.jsonl")
    monkeypatch.setattr(sys, "argv", ["run_experiment", "--split", "regression", "--local"])
    s = run_experiment.get_settings()
    monkeypatch.setattr(s, "fallback_provider", s.fallback_provider)  # main() disables the fallback: restore it
    assert run_experiment.main() == 0
    assert "no reviewed feedback yet" in capsys.readouterr().out


# --------------------------------------------------------------------------- the API side


def test_feedback_endpoint_counts_thumbs_up_and_down(monkeypatch):
    monkeypatch.setattr(routes, "init_langfuse", lambda: type("LF", (), {"create_score": lambda self, **kw: None})())

    def count(value):
        return REGISTRY.get_sample_value("rag_feedback_total", {"value": value}) or 0.0

    from app.api import trace_owner
    from app.api.security import key_fingerprint

    trace_owner.remember(TRACE, key_fingerprint("test-key"))  # feedback only rates the caller's own answers
    up, down = count("up"), count("down")
    with TestClient(create_app()) as client:
        for value in (0, 0, 1):
            r = client.post("/v1/feedback", headers={"X-API-Key": "test-key"}, json={"trace_id": TRACE, "value": value})
            assert r.status_code == 204
    assert count("down") == down + 2 and count("up") == up + 1
