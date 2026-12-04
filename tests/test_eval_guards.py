"""Measurement hygiene: outages aren't scored as model behaviour, quota exhaustion stops spending, budget pre-flight."""

from types import SimpleNamespace

from app.rag.pipeline import RagResult
from evals import budget, run_experiment
from evals import evaluators as ev


def test_outage_is_not_a_hallucination_or_refusal():
    out = {"answer": "The language model is temporarily unavailable.", "status": "llm_error"}
    assert ev.abstain_correct(output=out, expected_output={"should_abstain": True}) == []
    assert ev.has_citation(output=out, expected_output={"should_abstain": False}) == []
    rows = [({"kind": "unanswerable"}, out, {}), ({"kind": "unanswerable"}, {"status": "ok"}, {"abstain_correct": 1.0})]
    s = ev.summarize(rows)
    assert s["llm_errors"] == 1
    assert s["hallucination_rate"] == 0.0  # the outage did not count as "answered an unanswerable question"


def test_circuit_breaker_stops_spending_tokens(monkeypatch):
    calls = []

    def failing_answer(question, **_):
        calls.append(question)
        return RagResult(answer="unavailable", status="llm_error")

    monkeypatch.setattr(run_experiment, "answer", failing_answer)
    monkeypatch.setattr(run_experiment, "retrieve", lambda q, cfg=None: SimpleNamespace(hits=[]))
    task = run_experiment.make_task("dev", "test")
    outputs = [task(item={"input": {"question": f"q{i}"}}) for i in range(6)]
    assert len(calls) == run_experiment.MAX_CONSECUTIVE_LLM_ERRORS  # no LLM calls after the breaker trips
    assert [o["status"] for o in outputs[3:]] == ["skipped_quota"] * 3


def test_circuit_breaker_resets_on_success(monkeypatch):
    statuses = iter(["llm_error", "llm_error", "ok", "llm_error", "llm_error", "ok"])
    monkeypatch.setattr(run_experiment, "answer", lambda q, **_: RagResult(answer="a", status=next(statuses)))
    monkeypatch.setattr(run_experiment, "retrieve", lambda q, cfg=None: SimpleNamespace(hits=[]))
    task = run_experiment.make_task("dev", "test")
    outputs = [task(item={"input": {"question": "q"}}) for _ in range(6)]
    assert "skipped_quota" not in [o["status"] for o in outputs]


def test_shards_partition_the_items():
    items = [{"metadata": {"id": f"q{i:03d}", "kind": "answerable"}} for i in range(119)]
    shards = [run_experiment.select_shard(items, f"{k}/2") for k in (1, 2)]
    ids = [it["metadata"]["id"] for s in shards for it in s]
    assert sorted(ids) == sorted(it["metadata"]["id"] for it in items)  # every item exactly once
    assert {len(s) for s in shards} == {59, 60}


def _record(shard, rows, config="c"):
    return {
        "label": "v0",
        "split": "test",
        "config": config,
        "shard": shard,
        "valid": True,
        "date": "2026-11-28",
        "judge": True,
        "duration_s": 10,
        "models_used": {"m": len(rows)},
        "langfuse": "url",
        "item_rows": rows,
    }


def test_merge_equals_one_combined_run():
    from evals.merge_results import merge

    row = lambda i, kind, m: {"id": i, "kind": kind, "status": "ok", "model": "m", "latency_s": 1.0, "metrics": m}  # noqa: E731
    a = [
        row("a", "answerable", {"correctness": 1.0, "abstain_correct": 1.0}),
        row("b", "unanswerable", {"abstain_correct": 1.0}),
    ]
    b = [
        row("c", "answerable", {"correctness": 0.0, "abstain_correct": 0.0}),
        row("d", "unanswerable", {"abstain_correct": 0.0}),
    ]
    merged = merge([_record("1/2", a), _record("2/2", b)])
    combined = ev.summarize([({"kind": r["kind"]}, {"status": "ok", "latency_s": 1.0}, r["metrics"]) for r in a + b])
    assert merged["metrics"] == combined
    assert merged["items"] == 4 and merged["valid"]


def test_merge_refuses_mismatched_or_incomplete_shards():
    import pytest

    from evals.merge_results import merge

    with pytest.raises(ValueError, match="config"):
        merge([_record("1/2", [], config="x"), _record("2/2", [], config="y")])
    with pytest.raises(ValueError, match="need shards"):
        merge([_record("1/3", []), _record("2/3", [])])


def test_merge_counts_failed_answers_as_wrong_only_when_asked():
    """2026-12-04 test split: one empty, truncated answer made a shard invalid. The flag accepts exactly that case."""
    import pytest

    from evals.merge_results import merge

    ok = {"id": "a", "kind": "answerable", "status": "ok", "latency_s": 1.0, "metrics": {"correctness": 1.0}}
    err = {"id": "b", "kind": "answerable", "status": "llm_error", "latency_s": 1.0, "metrics": {"correctness": 0.0}}
    bad = {**_record("2/2", [err]), "valid": False, "problems": ["LLM errors/skips: {'llm_error': 1}"]}
    with pytest.raises(ValueError, match="invalid shard"):
        merge([_record("1/2", [ok]), bad])
    merged = merge([_record("1/2", [ok]), bad], count_errors_as_wrong=True)
    assert merged["valid"] and merged["items"] == 2
    assert merged["errors_counted_as_wrong"].startswith("1 item(s) ended in llm_error")
    # An outage (or quota skip, or model swap) is still refused, flag or not.
    outage = {**bad, "problems": ["LLM errors/skips: {'llm_error': 1}", "retrieval outage"]}
    with pytest.raises(ValueError, match="invalid shard"):
        merge([_record("1/2", [ok]), outage], count_errors_as_wrong=True)


def test_budget_refuses_a_run_that_cannot_finish(monkeypatch):
    from app.core.config import get_settings

    s = get_settings()
    monkeypatch.setattr(budget, "used_last_24h", lambda: {s.generator_model: 150_000})
    problems = budget.check(n_items=119, n_answerable=99, judge=True)
    assert problems and s.generator_model in problems[0]
    monkeypatch.setattr(budget, "used_last_24h", lambda: {})
    assert budget.check(n_items=20, n_answerable=15, judge=True) == []


def test_budget_charges_routed_questions_to_the_small_model(monkeypatch):
    """Router on: simple questions draw on the small model's own pool, so a run that fits is not refused."""
    from app.core.config import get_settings

    s = get_settings()
    need = budget.estimate(n_items=61, n_answerable=51, judge=False, simple_items=15)
    assert need[s.generator_model] == 46 * budget.AVG_ANSWER_TOKENS
    assert need[s.router_simple_model] == 15 * budget.AVG_ANSWER_TOKENS
    # 88K used on the big model (the 1 Dec situation): all-big refuses, router-aware fits
    monkeypatch.setattr(budget, "used_last_24h", lambda: {s.generator_model: 88_093})
    assert budget.check(n_items=61, n_answerable=51, judge=False)
    assert budget.check(n_items=61, n_answerable=51, judge=False, simple_items=15) == []
