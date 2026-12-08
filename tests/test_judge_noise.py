"""Judge noise (roadmap item 4): which answers are re-graded, and the first-vs-second comparison. No LLM calls."""

import pytest

from evals import judge_noise


def _case(i: str, score: float | None, status: str = "ok", refused: bool = False, trace: str | None = "t") -> dict:
    return {"id": i, "status": status, "refused": refused, "judge_score": score, "faithfulness": 1.0, "trace_id": trace}


def test_graded_cases_keeps_only_answers_the_judge_graded():
    cases = [
        _case("b", 1.0),
        _case("a", 0.5),
        _case("refused", 0.0, refused=True),  # 0 without a judge call
        _case("failed", 0.0, status="llm_error"),
        _case("judge-error", None),
        _case("no-trace", 1.0, trace=None),
    ]
    assert [c["id"] for c in judge_noise.graded_cases(cases)] == ["a", "b"]


def test_identical_second_grading_is_no_change():
    recorded = [_case("q1", 1.0), _case("q2", 0.0), _case("q3", 0.5)]
    verdicts = {c["id"]: {"correctness": c["judge_score"], "faithfulness": 1.0} for c in recorded}
    answerable = {"q1": 1.0, "q2": 0.0, "q3": 0.5, "refused": 0.0}
    r = judge_noise.compare(answerable, recorded, verdicts)
    assert r["same_correctness"] == 3 and r["changed"] == []
    assert r["kappa_3class_linear"] == pytest.approx(1.0)
    assert r["accuracy_first"] == r["accuracy_second"] == pytest.approx(1.5 / 4)
    assert r["paired_diff"]["diff"] == 0 and r["mcnemar"]["p"] == 1.0


def test_a_changed_grade_moves_accuracy_over_all_answerable_questions():
    recorded = [_case("q1", 1.0), _case("q2", 0.5)]
    verdicts = {"q1": {"correctness": 0.5, "reason": "partial"}, "q2": {"correctness": 0.5}}
    r = judge_noise.compare({"q1": 1.0, "q2": 0.5, "q3": 0.0, "q4": 0.0}, recorded, verdicts)
    assert r["same_correctness"] == 1
    assert r["changed"] == [{"id": "q1", "first": 1.0, "second": 0.5, "first_reason": "", "second_reason": "partial"}]
    assert r["accuracy_first"] == pytest.approx(1.5 / 4) and r["accuracy_second"] == pytest.approx(1.0 / 4)
    assert r["paired_diff"]["diff"] == pytest.approx(-0.5 / 4)
    assert r["mcnemar"]["only_first_correct"] == 1 and r["mcnemar"]["only_second_correct"] == 0
    assert "| Same correctness grade | 1 / 2 (50.0%) |" in judge_noise.render(r)


def test_compare_refuses_an_unfinished_second_grading():
    with pytest.raises(ValueError, match="not re-judged yet"):
        judge_noise.compare({"q1": 1.0}, [_case("q1", 1.0)], {})
