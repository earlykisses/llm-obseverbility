"""Multi-turn and robustness eval (roadmap item 5): the set itself, the per-turn checks, and both run modes with the
pipeline and retrieval faked (no LLM, no Qdrant)."""

import json
from pathlib import Path

import pytest

from app.rag.pipeline import RagResult
from app.rag.query_understanding import QueryInfo
from app.rag.retrieval import RetrievalResult
from app.rag.vectorstore import Hit
from evals import run_conversations as rc

MANIFEST = Path(__file__).resolve().parents[1] / "data" / "manifest.json"


def test_the_set_is_well_formed():
    convs = rc.load_conversations()
    companies = {d["company"] for d in json.loads(MANIFEST.read_text(encoding="utf-8"))["documents"].values()}
    assert len({c["id"] for c in convs}) == len(convs) == 18
    assert sum(len(c["turns"]) for c in convs) == 28
    assert {c["category"] for c in convs} == set(rc.CATEGORIES)
    for c in convs:
        for t in c["turns"]:
            exp = t["expect"]
            assert exp and set(exp) <= {"company", "number", "no_guess"}, c["id"]
            assert exp.get("company", "3M") in companies, c["id"]  # only companies the corpus has
            assert ("number" in exp) <= ("company" in exp), c["id"]  # a gold number belongs to a company
    multi = [c for c in convs if c["category"] in ("follow_up", "topic_switch")]
    assert all(len(c["turns"]) >= 2 for c in multi)


def test_test_questions_are_refused():
    convs = [{"id": "x", "turns": [{"question": "What was 3M's capex?", "expect": {}}]}]
    assert rc.leaked_questions(convs, {"what was 3m's capex"}) == ["x: What was 3M's capex?"]
    assert rc.leaked_questions(convs, set()) == []


@pytest.mark.parametrize(
    "expect, kwargs, checks",
    [
        (
            {"company": "3M"},
            {"companies": ["3M"], "sources": ["3M", "Amazon"]},
            {"understood": True, "retrieved": True},
        ),
        ({"company": "3M"}, {"companies": [], "sources": ["3M"]}, {"understood": False, "retrieved": True}),
        ({"company": "3M"}, {"companies": ["3M", "Nike"], "sources": []}, {"understood": False, "retrieved": False}),
        (
            {"company": "3M", "number": 1373},
            {"companies": ["3M"], "sources": ["3M"], "answer": "FY2017 capex was $1,373 million [1].", "status": "ok"},
            {"understood": True, "retrieved": True, "answer": True},
        ),
        (
            {"company": "3M", "number": 1373},
            {"companies": ["3M"], "sources": ["3M"], "answer": "It was $1,577 million [1].", "status": "ok"},
            {"understood": True, "retrieved": True, "answer": False},
        ),
        (
            {"no_guess": True},
            {"companies": [], "sources": [], "answer": "Which company do you mean?"},
            {"no_guess": True},
        ),
        (
            {"no_guess": True},
            {"companies": [], "sources": [], "answer": "Revenue was $5.2 billion."},
            {"no_guess": False},
        ),
        (
            {"no_guess": True},
            {"companies": [], "sources": [], "status": "no_context", "answer": rc.NO_ANSWER},
            {"no_guess": True},
        ),
        ({"no_guess": True}, {"companies": [], "sources": []}, {}),  # retrieval mode: nothing to check
    ],
)
def test_check_turn(expect, kwargs, checks):
    assert rc.check_turn(expect, **kwargs) == checks


def test_summary_counts_turns_and_checks():
    rows = [
        {"category": "follow_up", "checks": {"understood": True, "retrieved": True}},
        {"category": "follow_up", "checks": {"understood": False, "retrieved": True}},
        {"category": "ambiguous", "checks": {}},  # retrieval mode: not counted
    ]
    s = rc.summarize(rows)
    assert s["overall"] == {"turns": 2, "passed": 1, "understood": "1/2", "retrieved": "2/2"}
    assert s["ambiguous"]["turns"] == 0 and "| follow_up | 1/2 | 1/2 | 2/2 | - | - |" in rc.render(s)


CONV = [
    {
        "id": "c1",
        "category": "follow_up",
        "turns": [
            {"question": "What was 3M's capital expenditure in FY2018?", "expect": {"company": "3M", "number": 1577}},
            {"question": "And in FY2017?", "expect": {"company": "3M", "number": 1373}},
        ],
    }
]


def _hit(company="3M"):
    return Hit(text="Purchases of PP&E (1,577) (1,373)", doc_name="3M_2018_10K", page=59, score=0.8, company=company)


def test_retrieval_mode_feeds_reference_answers_as_history(monkeypatch):
    seen = []

    def fake_retrieve(question, history=None):
        seen.append([m["content"] for m in history or []])
        return RetrievalResult(hits=[_hit()], gate_score=0.7, query=QueryInfo(), filter_used="company")

    monkeypatch.setattr("app.rag.retrieval.retrieve", fake_retrieve)
    monkeypatch.setattr(
        "app.rag.query_understanding.contextualize", lambda q, h: (q, QueryInfo(companies=["3M"], years=[2018]))
    )
    out = rc.run(CONV, "retrieval", "t")
    assert seen[1] == ["What was 3M's capital expenditure in FY2018?", "1577 [1]."]  # the gold, not a model answer
    assert [r["checks"] for r in out["rows"]] == [{"understood": True, "retrieved": True}] * 2


def test_full_mode_replays_the_bots_answers_and_stops_a_conversation_on_an_outage(monkeypatch):
    calls = []
    answers = iter(
        [
            RagResult(answer="3M spent $1,577 million [1].", sources=[_hit()], trace_id="t1", model="groq/m"),
            RagResult(answer="unavailable", status="llm_error"),
        ]
    )

    def fake_answer(question, history, **kw):
        calls.append((question, [m["content"] for m in history], kw))
        return next(answers)

    monkeypatch.setattr("app.rag.pipeline.answer", fake_answer)
    out = rc.run(CONV, "full", "lbl")
    assert calls[1][1] == ["What was 3M's capital expenditure in FY2018?", "3M spent $1,577 million [1]."]
    assert calls[0][2]["use_cache"] is False and calls[0][2]["session_id"] == "eval-mt-lbl-c1"
    assert out["errors"] == 1 and out["rows"][0]["checks"]["answer"] is True and out["rows"][1]["error"] is True
    assert out["models"] == ["groq/m"]
