import pytest

from evals import evaluators as ev


@pytest.mark.parametrize(
    "reference, answer, expected",
    [
        ("$1577.00", "3M's FY2018 capex was $1,577 million [1].", True),
        ("$1577.00", "Capital expenditures were $1.577 billion.", True),  # scale
        ("$1577.00", "Capex was 1,58 billion", False),  # 1.58e9 vs 1.577e9 -> 0.19% ... but '1,58' isn't a number
        ("24.26%", "The margin was 24.3%.", True),  # rounding within 1%
        ("24.26%", "The margin was 0.2426.", True),  # ratio vs percent
        ("0.67", "The quick ratio is 0.66.", False),  # 1.5% off
        ("$8.70", "Diluted EPS was $9.10.", False),
        ("-$4.2", "Net loss of $(4.2) million", True),  # parentheses = negative
    ],
)
def test_numeric_match(reference, answer, expected):
    out = {"answer": answer, "status": "ok"}
    result = ev.numeric_match(output=out, expected_output={"answer": reference})
    assert result.value == float(expected)


def test_citations_and_years_are_not_values():
    assert ev.parse_numbers("Total current assets in FY 2019 were $16,525 million [1].") == [16_525_000_000.0]
    out = {"answer": "Revenue rose in 2019 and 2020 [4].", "status": "ok"}
    assert ev.numeric_match(output=out, expected_output={"answer": "4"}).value == 0.0
    assert ev.parse_numbers("$2019 million") == [2_019_000_000.0]  # a dollar amount that looks like a year


def test_numeric_match_skips_non_numeric_references():
    long_ref = "No, the company is managing its CAPEX efficiently: CAPEX/Revenue 5.1%, ROA 12.4%"
    assert ev.numeric_match(output={"answer": "x"}, expected_output={"answer": long_ref}) == []
    assert ev.reference_number("Yes") is None


def test_numeric_match_fails_on_abstain():
    out = {"answer": "I don't know based on the provided documents.", "status": "ok"}
    assert ev.numeric_match(output=out, expected_output={"answer": "$1577.00"}).value == 0.0


def test_retrieval_metrics():
    expected = {"should_abstain": False, "evidence": [{"doc_name": "3M_2018_10K", "page": 59}]}
    retrieved = [["3M_2018_10K", 10], ["PEPSICO_2022_10K", 59], ["3M_2018_10K", 59]] + [["X", i] for i in range(20)]
    m = {e.name: e.value for e in ev.retrieval(output={"retrieved": retrieved}, expected_output=expected)}
    assert m["page_recall@5"] == 1.0 and m["doc_recall@5"] == 1.0
    assert m["rr@10"] == pytest.approx(1 / 3)
    missing = {e.name: e.value for e in ev.retrieval(output={"retrieved": retrieved[3:]}, expected_output=expected)}
    assert missing["page_recall@20"] == 0.0 and missing["rr@10"] == 0.0


def test_retrieval_skipped_for_unanswerable():
    assert ev.retrieval(output={"retrieved": []}, expected_output={"should_abstain": True, "evidence": []}) == []


def test_judge_not_called_when_model_abstained(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("judge must not be called")

    monkeypatch.setattr(ev, "complete", boom)
    out = {"answer": "I don't know based on the provided documents.", "status": "ok", "contexts": []}
    result = ev.llm_judge(input={"question": "q"}, output=out, expected_output={"answer": "1", "should_abstain": False})
    assert result.name == "correctness" and result.value == 0.0


def test_judge_parses_json(monkeypatch):
    from app.rag.llm import LLMResponse

    monkeypatch.setattr(
        ev,
        "complete",
        lambda *a, **k: LLMResponse('{"correctness": 0.5, "faithfulness": 1, "reason": "partly"}', "groq", "m", False),
    )
    out = {"answer": "Revenue grew [1].", "status": "ok", "contexts": ["ctx"]}
    res = {e.name: e.value for e in ev.llm_judge(input={"question": "q"}, output=out, expected_output={"answer": "a"})}
    assert res == {"correctness": 0.5, "faithfulness": 1.0}


def test_summary_aggregates_per_kind():
    rows = [
        (
            {"kind": "answerable"},
            {"latency_s": 1.0},
            {"correctness": 1.0, "abstain_correct": 1.0, "page_recall@5": 1.0},
        ),
        (
            {"kind": "answerable"},
            {"latency_s": 3.0},
            {"correctness": 0.0, "abstain_correct": 0.0, "page_recall@5": 0.0},
        ),
        ({"kind": "unanswerable"}, {"latency_s": 0.1}, {"abstain_correct": 0.0}),  # answered -> hallucination
        ({"kind": "unanswerable"}, {"latency_s": 0.1}, {"abstain_correct": 1.0}),
    ]
    s = ev.summarize(rows)
    assert s["answer_accuracy"] == 0.5
    assert s["false_refusal_rate"] == 0.5
    assert s["hallucination_rate"] == 0.5
    assert s["page_recall@5"] == 0.5
    assert s["n_answerable"] == 2 and s["n_unanswerable"] == 2
    assert "faithfulness" not in s  # no data -> omitted, not reported as 0
