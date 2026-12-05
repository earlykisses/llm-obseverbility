"""The judge rubric fix: versioned judge prompts, and evals/rejudge.py (passages from the trace, resumable runs,
agreement with the human labels). No network and no LLM: the judge and Langfuse are faked."""

import csv
import json

import pytest

from app.core.config import get_settings
from app.rag.llm import LLMResponse
from app.rag.prompts import JUDGE_PROMPTS
from evals import budget, evaluators, rejudge

USER_MESSAGE = (
    "[1] (source: 3M_2022_10K p.48)\nNet sales $ 34,229\n\nResearch, development 1,862\n\n"
    "[2] (source: 3M_2022_10K p.27)\nSecond passage.\n\nQuestion: How much did 3M spend on R&D in 2022?"
)


# --------------------------------------------------------------------------- versioned judge prompts


def test_v2_adds_the_two_audit_rules_and_keeps_the_output_format():
    v1, v2 = JUDGE_PROMPTS["v1"], JUDGE_PROMPTS["v2"]
    assert "every part is answered" in v2 and "at most 0.5" in v2  # completeness (judge was lenient)
    assert "1.2 and 1.17" in v2  # rounding at the less precise number (judge was strict)
    for prompt in (v1, v2):
        assert '{{"correctness": 1 | 0.5 | 0, "faithfulness": 1 | 0' in prompt
        prompt.format(question="q", reference="r", justification="j", context="c", answer="a")  # no stray braces


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_judge_answer_uses_the_requested_prompt(monkeypatch, version):
    seen = []

    def fake_complete(messages, **kw):
        seen.append(messages[0]["content"])
        return LLMResponse('{"correctness": 0.5, "faithfulness": 1, "reason": "missing FY2021"}', "groq", "m", False)

    monkeypatch.setattr(evaluators, "complete", fake_complete)
    verdict = evaluators.judge_answer("q?", "ref", "", ["passage one", "passage two"], "ans", version=version)
    assert verdict["correctness"] == 0.5 and verdict["faithfulness"] == 1.0 and verdict["reason"] == "missing FY2021"
    assert seen[0].startswith(JUDGE_PROMPTS[version][:60])
    assert "[1] passage one\n\n[2] passage two" in seen[0]


def test_judge_answer_defaults_to_the_configured_version(monkeypatch):
    seen = []
    monkeypatch.setattr(
        evaluators, "complete", lambda m, **k: seen.append(m[0]["content"]) or LLMResponse("{}", "g", "m", False)
    )
    monkeypatch.setattr(get_settings(), "judge_prompt_version", "v2")
    evaluators.judge_answer("q", "r", "j", [], "a")
    assert "every part is answered" in seen[0]


def test_parse_judge_clamps_and_ignores_non_numbers():
    out = evaluators.parse_judge('ok {"correctness": 2, "faithfulness": true, "reason": "x"}')
    assert out == {"reason": "x", "correctness": 1.0}


# --------------------------------------------------------------------------- pure helpers of rejudge


def test_split_passages_recovers_the_judge_context():
    assert rejudge.split_passages(USER_MESSAGE) == [
        "Net sales $ 34,229\n\nResearch, development 1,862",  # a blank line inside a passage stays in it
        "Second passage.",
    ]


def _case(i: int, judge: float) -> dict:
    return {
        "id": f"q{i}",
        "judge_score": judge,
        "question": f"Question {i}?",
        "gold_answer": "g",
        "gold_explanation": "",
        "answer": "a",
        "trace_id": f"t{i}",
    }


CASES = [_case(3, 1.0), _case(1, 0.5), _case(2, 1.0), _case(4, 0.0), {**_case(5, 1.0), "judge_score": None}]
LABELS = {f"q{i}": {"human_score": h} for i, h in ((1, 1.0), (2, 0.5), (3, 1.0), (4, 0.0), (5, 1.0))}


def test_labelled_cases_and_shards_are_stable():
    targets = rejudge.labelled_cases(CASES, LABELS)
    assert [c["id"] for c in targets] == ["q1", "q2", "q3", "q4"]  # sorted; q5 was never judged
    assert [c["id"] for c in rejudge.select_shard(targets, "1/2")] == ["q1", "q3"]
    assert [c["id"] for c in rejudge.select_shard(targets, "2/2")] == ["q2", "q4"]
    with pytest.raises(ValueError):
        rejudge.select_shard(targets, "3/2")


def test_compare_counts_agreement_changes_and_mcnemar():
    # v1 agrees with the human on q3, q4; v2 fixes q1 (strict) and q2 (lenient), and keeps q3, q4.
    verdicts = {"q1": {"correctness": 1.0}, "q2": {"correctness": 0.5}, "q3": {"correctness": 1.0}, "q4": {}}
    with pytest.raises(ValueError, match="not re-judged yet"):
        rejudge.compare(CASES, LABELS, verdicts, "v2")
    verdicts["q4"] = {"correctness": 0.0, "reason": "wrong"}
    report = rejudge.compare(CASES, LABELS, verdicts, "v2")
    assert report["same_grade_as_human"] == {"v1": 2, "v2": 4}
    assert report["mcnemar"]["only_v1_agrees"] == 0 and report["mcnemar"]["only_v2_agrees"] == 2
    assert [c["id"] for c in report["changed_verdicts"]] == ["q1", "q2"]
    assert report["v1"]["judge_stricter"] == ["q1"] and report["v1"]["judge_more_lenient"] == ["q2"]
    assert report["v2"]["judge_stricter"] == [] and report["in_sample"] is True
    text = rejudge.render(report)
    assert "| Same grade | 50.0% | 100.0% |" in text and "only v2 agrees 2" in text


# --------------------------------------------------------------------------- the resumable run


@pytest.fixture
def audit_files(tmp_path):
    sheet = tmp_path / "2026-12-04_test_v2-final_labels.csv"
    with sheet.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "human_score", "error_category", "notes"])
        writer.writeheader()
        for i, lab in LABELS.items():
            writer.writerow({"id": i, "human_score": lab["human_score"], "error_category": "", "notes": ""})
    rejudge.cases_file_for(sheet).write_text(json.dumps({"cases": CASES}), encoding="utf-8")
    return sheet


def test_run_resumes_and_stops_on_repeated_errors(audit_files, monkeypatch):
    calls = []
    monkeypatch.setattr(budget, "used_last_24h", lambda: {})
    monkeypatch.setattr(rejudge, "fetch_passages", lambda trace_id: [f"passage of {trace_id}"])

    def fake_judge(question, reference, justification, passages, answer, version=None):
        calls.append(question)
        if len(calls) == 2:
            raise evaluators.LLMUnavailableError("quota")
        return {"correctness": 1.0, "faithfulness": 1.0, "reason": "ok", "usage": {"input": 10}}

    monkeypatch.setattr(evaluators, "judge_answer", fake_judge)
    assert rejudge.run(audit_files, "v2", None, dry_run=False, ignore_budget=False) == 0
    store = json.loads(rejudge.verdicts_file_for(audit_files, "v2").read_text(encoding="utf-8"))
    assert sorted(store["verdicts"]) == ["q1", "q3", "q4"]  # q2 failed once and is retried on the next run
    assert store["verdicts"]["q1"]["passages"] == 1

    calls.clear()
    assert rejudge.run(audit_files, "v2", None, dry_run=False, ignore_budget=False) == 0
    assert calls == ["Question 2?"]  # resumed: only the missing answer was judged again


def test_run_refuses_to_exceed_the_judge_budget(audit_files, monkeypatch):
    monkeypatch.setattr(budget, "used_last_24h", lambda: {get_settings().judge_model: 179_000})
    monkeypatch.setattr(evaluators, "judge_answer", lambda *a, **k: pytest.fail("must not call the judge"))
    assert rejudge.run(audit_files, "v2", None, dry_run=False, ignore_budget=False) == 3
    assert rejudge.run(audit_files, "v2", None, dry_run=True, ignore_budget=False) == 0
    assert not rejudge.verdicts_file_for(audit_files, "v2").exists()
