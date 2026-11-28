"""The CI retrieval gate runs in shards (matrix jobs); merged shards must equal one full run."""

import json

import pytest

from app.rag.query_understanding import QueryInfo
from app.rag.retrieval import RetrievalConfig, RetrievalResult
from app.rag.vectorstore import Hit
from evals import run_retrieval


def _items():
    items = []
    for i in range(7):
        items.append(
            {
                "input": {"question": f"q{i}"},
                "expected_output": {"evidence": [{"doc_name": f"D{i}", "page": i}]},
                "metadata": {"id": f"a{i}", "kind": "answerable"},
            }
        )
    items += [
        {"input": {"question": f"u{i}"}, "expected_output": {}, "metadata": {"id": f"u{i}", "kind": "unanswerable"}}
        for i in range(3)
    ]
    return items


@pytest.fixture
def fake_retrieve(monkeypatch):
    calls = []

    def retrieve(question, cfg):
        calls.append((question, cfg.reranker))
        i = int(question[1:]) if question[1:].isdigit() else 0
        # item i: gold page at rank (i % 5) + 1, or missing when i % 5 == 4
        hits = [Hit(text="t", doc_name="X", page=99, score=0.5) for _ in range(10)]
        if i % 5 != 4:
            hits[i % 5] = Hit(text="t", doc_name=f"D{i}", page=i, score=0.9)
        return RetrievalResult(
            hits=hits[: cfg.top_k], gate_score=0.6 + i / 100, query=QueryInfo(), filter_used="company+year"
        )

    monkeypatch.setattr(run_retrieval, "retrieve", retrieve)
    return calls


def test_merged_shards_equal_a_full_run(fake_retrieve, tmp_path):
    cfg = RetrievalConfig(company_filter=True, year_filter=True, reranker="m3")
    full = run_retrieval.evaluate(cfg, _items())
    paths = []
    for k in (1, 2, 3):
        part = run_retrieval.evaluate(cfg, _items()[k - 1 :: 3])
        p = tmp_path / f"s{k}.json"
        p.write_text(json.dumps({"serving": part}), encoding="utf-8")
        paths.append(p)
    merged = run_retrieval.merge(paths, "serving")
    skip = {"rows", "latency_ms_p50", "latency_ms_p95"}  # row order and wall-clock timings differ
    assert {k: v for k, v in merged.items() if k not in skip} == {k: v for k, v in full.items() if k not in skip}
    # gold at ranks 1,2,3,4,miss,1,2 -> 6/7 in the top 4, 2/7 at rank 1
    assert full["ctx_recall@4"] == round(6 / 7, 4) and full["page_recall@1"] == round(2 / 7, 4)


def test_unanswerable_items_skip_the_reranker(fake_retrieve):
    run_retrieval.evaluate(RetrievalConfig(reranker="m3"), _items())
    assert {r for q, r in fake_retrieve if q.startswith("u")} == {None}
    assert {r for q, r in fake_retrieve if q.startswith("q")} == {"m3"}


def test_merge_rejects_overlap_and_mixed_configs(fake_retrieve, tmp_path):
    a = run_retrieval.evaluate(RetrievalConfig(), _items()[:3])
    b = run_retrieval.evaluate(RetrievalConfig(top_k=5), _items()[3:])
    for name, part in (("a", a), ("b", b), ("a2", a)):
        (tmp_path / f"{name}.json").write_text(json.dumps({"serving": part}), encoding="utf-8")
    with pytest.raises(SystemExit, match="different retrieval configs"):
        run_retrieval.merge([tmp_path / "a.json", tmp_path / "b.json"], "serving")
    with pytest.raises(SystemExit, match="overlap"):
        run_retrieval.merge([tmp_path / "a.json", tmp_path / "a2.json"], "serving")
