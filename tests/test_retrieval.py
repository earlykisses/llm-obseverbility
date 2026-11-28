"""Query understanding + retrieval logic with Qdrant and the models faked out."""

from types import SimpleNamespace

import pytest

from app.rag import retrieval
from app.rag.query_understanding import analyze, contextualize
from app.rag.retrieval import RetrievalConfig


@pytest.mark.parametrize(
    "question, companies",
    [
        ("What was 3M's FY2018 capex?", ["3M"]),
        ("Is JnJ a high growth company?", ["Johnson & Johnson"]),
        ("Are JPM's gross margins consistent?", ["JPMorgan"]),
        ("How did Coca Cola and PepsiCo compare?", ["Coca-Cola", "PepsiCo"]),
        ("What was Block, Inc's revenue?", ["Block"]),
        ("The company sold a block of shares to AMD.", ["AMD"]),  # "block" is not Block
        ("Was the amd chipset discussed?", []),  # short tickers are case-sensitive
        ("What is the capital of Australia?", []),
    ],
)
def test_company_detection(question, companies):
    assert sorted(analyze(question).companies) == sorted(companies)


@pytest.mark.parametrize(
    "question, years",
    [
        ("FY2018 capex", [2018]),
        ("in fiscal 2019 versus fiscal year 2017", [2017, 2019]),
        ("Q2 of FY23 compared to FY22", [2022, 2023]),
        ("no year here", []),
    ],
)
def test_year_detection(question, years):
    assert analyze(question).years == years


NIKE_TURN = [
    {"role": "user", "content": "What was Nike's revenue in FY2019?"},
    {"role": "assistant", "content": "Nike's revenue in fiscal 2019 was $39.1 billion."},
]


def test_follow_up_inherits_company_years_and_topic():
    query, info = contextualize("And how did that compare to FY2018?", NIKE_TURN)
    assert info.companies == ["Nike"] and info.years == [2018, 2019] and info.carried_over
    assert query.startswith("What was Nike's revenue in FY2019?") and query.endswith("compare to FY2018?")


def test_question_naming_a_company_stands_alone():
    query, info = contextualize("What was Adobe's revenue in FY2022?", NIKE_TURN)
    assert info.companies == ["Adobe"] and info.years == [2022] and not info.carried_over
    assert query == "What was Adobe's revenue in FY2022?"


def test_no_history_or_no_company_in_history_changes_nothing():
    assert contextualize("How did that compare?", None)[1] == analyze("How did that compare?")
    vague = [{"role": "user", "content": "What is a good capex ratio?"}]
    query, info = contextualize("And for FY2018?", vague)
    assert info.companies == [] and not info.carried_over and query == "And for FY2018?"


def test_inherits_from_the_most_recent_company_turn():
    turns = [
        {"role": "user", "content": "What was 3M's capex in FY2018?"},
        {"role": "assistant", "content": "..."},
        *NIKE_TURN,
        {"role": "user", "content": "Thanks!"},  # no company: skipped
    ]
    assert contextualize("And in FY2018?", turns)[1].companies == ["Nike"]


def test_follow_up_is_filtered_by_the_inherited_company(fakes):
    client = fakes({2: [_point("NIKE_2019_10K", 30, 0.8)]})
    res = retrieval.retrieve(
        "And how did that compare to FY2018?", RetrievalConfig(company_filter=True, year_filter=True), history=NIKE_TURN
    )
    assert res.query.carried_over and res.filter_used == "company+year"
    cond = client.calls[-1].must
    assert cond[0].match.any == ["Nike"] and cond[1].match.value == 2019  # latest year: filing holds both years


def _point(doc, page, score, text="t"):
    return SimpleNamespace(payload={"text": text, "doc_name": doc, "page": page, "company": "3M"}, score=score)


class FakeQdrant:
    """query_points(limit=1, no filter) is the gate probe; other calls return per-filter results."""

    def __init__(self, by_filter):
        self.by_filter, self.calls = by_filter, []

    def query_points(self, collection, query=None, using=None, query_filter=None, limit=10, **_):
        self.calls.append(query_filter)
        if limit == 1 and query_filter is None:
            return SimpleNamespace(points=[_point("ANY", 0, 0.71)])
        key = "none" if query_filter is None else len(query_filter.must)
        return SimpleNamespace(points=self.by_filter.get(key, [])[:limit])


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setattr(retrieval.embeddings, "embed_query", lambda q: [0.0])

    def install(by_filter):
        client = FakeQdrant(by_filter)
        monkeypatch.setattr(retrieval, "qdrant", lambda: client)
        return client

    return install


def test_company_and_year_filter_applied(fakes):
    client = fakes({2: [_point("3M_2018_10K", 59, 0.8)]})
    res = retrieval.retrieve("3M FY2018 capex?", RetrievalConfig(company_filter=True, year_filter=True))
    assert res.filter_used == "company+year"
    assert [h.doc_name for h in res.hits] == ["3M_2018_10K"]
    assert res.gate_score == 0.71  # gate is the unfiltered dense probe, not the filtered result
    cond = client.calls[-1].must
    assert cond[0].key == "company" and cond[1].key == "fiscal_year" and cond[1].match.value == 2018


def test_year_filter_falls_back_to_company_only(fakes):
    fakes({2: [], 1: [_point("3M_2022_10K", 3, 0.6)]})
    res = retrieval.retrieve("3M FY2099 capex?", RetrievalConfig(company_filter=True, year_filter=True))
    assert res.filter_used == "company (year fallback)"
    assert res.hits[0].doc_name == "3M_2022_10K"


def test_no_company_means_no_filter(fakes):
    fakes({"none": [_point("X", 1, 0.5)]})
    res = retrieval.retrieve("What is a good capex ratio?", RetrievalConfig(company_filter=True, year_filter=True))
    assert res.filter_used == "none"


def test_off_topic_skips_search_and_rerank(fakes, monkeypatch):
    client = fakes({2: [_point("3M_2018_10K", 59, 0.8)], "none": [_point("X", 1, 0.5)]})  # gate probe returns 0.71
    monkeypatch.setattr(
        retrieval.embeddings, "rerank_scores", lambda *a: (_ for _ in ()).throw(AssertionError("must not rerank"))
    )
    cfg = RetrievalConfig(company_filter=True, year_filter=True, reranker="fake", skip_below_gate=0.9)
    res = retrieval.retrieve("What is the capital of Australia?", cfg)
    assert res.hits == [] and res.filter_used == "skipped (below relevance gate)" and res.gate_score == 0.71
    assert len(client.calls) == 1  # only the gate probe: no filtered search, no rerank


def test_on_topic_still_retrieves_with_skip_enabled(fakes):
    fakes({2: [_point("3M_2018_10K", 59, 0.8)]})
    cfg = RetrievalConfig(company_filter=True, year_filter=True, skip_below_gate=0.5)  # gate 0.71 >= 0.5
    assert retrieval.retrieve("3M FY2018 capex?", cfg).hits[0].doc_name == "3M_2018_10K"


def test_serving_config_skips_but_evals_do_not():
    from app.core.config import get_settings

    assert RetrievalConfig.from_settings().skip_below_gate == get_settings().min_relevance
    assert RetrievalConfig().skip_below_gate is None  # evals/run_retrieval.py configs retrieve fully


def test_reranker_reorders_and_truncates(fakes, monkeypatch):
    fakes({2: [_point("A", 1, 0.9, "weak"), _point("B", 2, 0.8, "strong"), _point("C", 3, 0.7, "mid")]})
    monkeypatch.setattr(
        retrieval.embeddings,
        "rerank_scores",
        lambda model, q, texts: [{"weak": 0.1, "strong": 0.95, "mid": 0.5}[t] for t in texts],
    )
    cfg = RetrievalConfig(company_filter=True, year_filter=True, reranker="fake", top_k=2)
    res = retrieval.retrieve("3M FY2018 capex?", cfg)
    assert [h.doc_name for h in res.hits] == ["B", "C"]
    assert res.hits[0].score == 0.95 and "rerank" in res.timings_ms
