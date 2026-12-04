"""Confidence intervals, paired tests (evals/stats.py, evals/compare.py) and the coverage sweep (evals/coverage.py)."""

import types

import pytest

from evals import compare, coverage, stats
from evals import evaluators as ev


def test_wilson_is_sensible_at_zero_and_contains_the_estimate():
    lo, hi = stats.wilson(0, 20)  # test split: 0 hallucinations in 20 unanswerable questions
    assert lo == 0.0 and hi == pytest.approx(0.161, abs=0.001)  # "0%" really means "0-16%"
    lo, hi = stats.wilson(54, 99)
    assert lo < 54 / 99 < hi and hi - lo == pytest.approx(0.19, abs=0.01)


def test_mcnemar_uses_only_the_questions_where_runs_disagree():
    assert stats.mcnemar_exact(10, 15) == pytest.approx(0.4244, abs=1e-4)  # +5 points that is not significant
    assert stats.mcnemar_exact(0, 6) == pytest.approx(2 / 64)  # 6 fixes, 0 regressions: significant
    assert stats.mcnemar_exact(0, 0) == 1.0  # identical runs


def test_bootstrap_is_seeded_and_paired_diff_checks_lengths():
    vals = [1.0, 0.5, 0.0, 1.0, 1.0, 0.0, 0.5, 1.0]
    assert stats.bootstrap_ci(vals) == stats.bootstrap_ci(vals)
    lo, hi = stats.bootstrap_ci(vals)
    assert lo <= sum(vals) / len(vals) <= hi
    with pytest.raises(ValueError):
        stats.paired_bootstrap_diff([1.0], [1.0, 0.0])


def test_unpaired_interval_does_not_collapse_at_zero():
    d, lo, hi = stats.unpaired_diff_ci(0.0, 10, 0.0, 20)  # 0% vs 0% hallucination on 10 and 20 questions
    assert d == 0.0 and lo < 0 < hi


def _row(i, kind, gate=0.7, status="ok", usage=None, **metrics):
    return {"id": f"q{i:03d}", "kind": kind, "status": status, "gate_score": gate, "usage": usage, "metrics": metrics}


def _record(rows, split="dev", label="x"):
    return {"split": split, "label": label, "date": "2026-12-04", "item_rows": rows, "config": {"min_relevance": 0.57}}


def test_intervals_match_the_published_point_estimates():
    rows = [_row(i, "answerable", correctness=c, abstain_correct=1.0) for i, c in enumerate([1.0, 0.5, 0.0, 1.0])]
    rows += [_row(10 + i, "unanswerable", abstain_correct=a) for i, a in enumerate([1.0, 1.0, 0.0])]
    summary = ev.summarize([({"kind": r["kind"]}, {"status": "ok"}, r["metrics"]) for r in rows])
    got = {r["metric"]: r["value"] for r in compare.intervals(_record(rows))}
    assert got["answer_accuracy"] == pytest.approx(summary["answer_accuracy"], abs=1e-4)
    assert got["hallucination_rate"] == pytest.approx(summary["hallucination_rate"], abs=1e-4)
    assert got["false_refusal_rate"] == pytest.approx(summary["false_refusal_rate"], abs=1e-4)


def test_paired_compare_flags_a_real_improvement_and_not_noise():
    a = _record([_row(i, "answerable", correctness=0.0) for i in range(20)])
    b = _record([_row(i, "answerable", correctness=1.0 if i < 12 else 0.0) for i in range(20)])
    acc = next(r for r in compare.compare(a, b) if r["metric"] == "answer_accuracy")
    assert acc["mode"] == "paired" and acc["only_b"] == 12 and acc["significant"]
    noisy = _record([_row(i, "answerable", correctness=1.0 if i in (0, 1) else 0.0) for i in range(20)])
    acc = next(r for r in compare.compare(a, noisy) if r["metric"] == "answer_accuracy")
    assert not acc["significant"]  # 2 extra right answers out of 20 is within chance


def test_different_splits_are_compared_unpaired():
    a = _record([_row(i, "answerable", correctness=1.0) for i in range(5)], split="dev")
    b = _record([_row(i, "answerable", correctness=1.0) for i in range(5)], split="test")
    assert {r["mode"] for r in compare.compare(a, b)} == {"unpaired"}


def test_coverage_sweep_turns_low_relevance_answers_into_refusals():
    usage = {"input": 900, "cached": 100, "output": 200, "reasoning": 50, "cost_usd": 0.001}
    rows = [
        _row(1, "answerable", gate=0.80, usage=usage, correctness=1.0, abstain_correct=1.0),
        _row(2, "answerable", gate=0.60, usage=usage, correctness=0.0, abstain_correct=1.0),  # low gate, wrong
        _row(3, "answerable", gate=0.75, usage=usage, correctness=0.0, abstain_correct=0.0),  # LLM said "don't know"
        _row(4, "unanswerable", gate=0.62, usage=usage, abstain_correct=0.0),  # hallucinated
    ]
    at = {s["threshold"]: s for s in coverage.sweep(_record(rows), [0.57, 0.65])}
    assert at[0.57]["coverage"] == pytest.approx(2 / 3) and at[0.57]["selective_accuracy"] == 0.5
    assert at[0.57]["hallucination_rate"] == 1.0 and at[0.57]["llm_calls"] == 4
    assert at[0.65]["coverage"] == pytest.approx(1 / 3) and at[0.65]["selective_accuracy"] == 1.0
    assert at[0.65]["hallucination_rate"] == 0.0 and at[0.65]["llm_calls"] == 2
    assert at[0.65]["cost_per_correct_usd"] == pytest.approx(0.002)


def test_coverage_needs_gate_scores():
    with pytest.raises(ValueError, match="backfill"):
        coverage.sweep(_record([_row(1, "answerable", gate=None, correctness=1.0, abstain_correct=1.0)]))


def test_summary_reports_cost_per_correct_answer():
    usage = {"input": 1000, "cached": 0, "output": 500, "reasoning": 100, "cost_usd": 0.002}
    rows = [
        ({"kind": "answerable"}, {"status": "ok", "usage": usage}, {"correctness": 1.0}),
        ({"kind": "answerable"}, {"status": "ok", "usage": usage}, {"correctness": 0.0}),
    ]
    out = ev.summarize(rows)
    assert out["cost_usd_total"] == pytest.approx(0.004)
    assert out["cost_per_correct_usd"] == pytest.approx(0.004)  # two answers paid for, one correct
    assert out["tokens_per_correct"] == 3000


def test_llm_usage_is_returned_per_call():
    from app.rag import llm

    usage = types.SimpleNamespace(
        prompt_tokens=1200,
        completion_tokens=300,
        prompt_tokens_details=types.SimpleNamespace(cached_tokens=200),
        completion_tokens_details=types.SimpleNamespace(reasoning_tokens=100),
    )
    got = llm._record_success("generator", "openai/gpt-oss-120b", 0.5, usage)
    assert got["input"] == 1000 and got["cached"] == 200 and got["output"] == 300 and got["reasoning"] == 100
    assert got["cost_usd"] == pytest.approx((1000 * 0.15 + 200 * 0.075 + 300 * 0.60) / 1e6)
    assert llm._record_success("generator", "m", 0.1, None) is None
