"""Router rules, routed LLM fallback order, and router-aware eval bookkeeping."""

import pytest

from app.core.config import get_settings
from app.rag import llm
from app.rag.query_understanding import analyze
from app.rag.router import route
from evals import evaluators as ev


@pytest.mark.parametrize(
    "question, tier",
    [
        ("What was 3M's total revenue in FY2018?", "simple"),
        ("Did AMD report customer concentration in FY22?", "simple"),
        ("What is Nike's FY2019 fixed asset turnover ratio?", "complex"),  # calculation
        ("How did Adobe's revenue change from FY2021 to FY2022?", "complex"),  # change + two years
        ("Is 3M a capital-intensive business based on FY2022 data?", "complex"),  # judgment
        ("Compare Coca-Cola and PepsiCo operating income in 2022.", "complex"),  # comparison + 2 companies
        ("What share of Boeing's revenue came from services, in %?", "complex"),  # '%' sign
    ],
)
def test_route_tiers(question, tier):
    assert route(question, analyze(question)).tier == tier


def test_complex_route_explains_itself():
    r = route("Is 3M a capital-intensive business based on FY2022 data?", analyze("3M FY2022"))
    assert r.model == get_settings().generator_model
    assert any(s.startswith("judgment") for s in r.reasons) and r.reason != "plain lookup"


def test_routed_fallback_is_the_other_model(monkeypatch):
    s = get_settings()
    big = (s.generator_provider, s.generator_model)
    small = (s.router_simple_provider, s.router_simple_model)
    assert llm._targets("generator", primary=small) == [small, big]  # small outage -> big model
    assert llm._targets("generator", primary=big)[0] == big
    monkeypatch.setattr(s, "fallback_provider", "")  # evals: no fallback at all
    assert llm._targets("generator", primary=small) == [small]


def test_summary_reports_per_route_accuracy():
    rows = [
        ({"kind": "answerable"}, {"route": "simple"}, {"correctness": 1.0}),
        ({"kind": "answerable"}, {"route": "simple"}, {"correctness": 0.0}),
        ({"kind": "answerable"}, {"route": "complex"}, {"correctness": 1.0}),
        ({"kind": "answerable"}, {"route": "complex"}, {"correctness": 1.0}),
    ]
    s = ev.summarize(rows)
    assert s["routed_simple_share"] == 0.5
    assert s["answer_accuracy_simple"] == 0.5 and s["answer_accuracy_complex"] == 1.0


def test_summary_without_router_has_no_route_metrics():
    s = ev.summarize([({"kind": "answerable"}, {"route": ""}, {"correctness": 1.0})])
    assert "routed_simple_share" not in s
