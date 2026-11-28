import json
import re
from pathlib import Path

from evals.eval_data import load_unanswerable

MANIFEST = Path(__file__).resolve().parents[1] / "data" / "manifest.json"


def corpus():
    docs = json.loads(MANIFEST.read_text(encoding="utf-8"))["documents"].values()
    return {d["company"] for d in docs}, {d["doc_period"] for d in docs}


def test_unanswerable_set_is_really_unanswerable():
    companies, years = corpus()
    items = load_unanswerable()
    assert len({u["id"] for u in items}) == len(items) == 30
    for u in items:
        if u["category"] == "company_not_in_corpus":
            assert u["company"] not in companies, u
        else:
            assert u["company"] in companies, u  # must name a real corpus company to be a fair trap
        if u["category"] == "year_not_in_corpus":
            year = int(re.search(r"(19|20)\d\d", u["question"]).group(0))
            assert year < min(years) - 10, u  # well before any filing (10-Ks carry at most ~5 years of history)


def test_unanswerable_split_sizes():
    items = load_unanswerable()
    assert sum(u["split"] == "dev" for u in items) == 10
    assert sum(u["split"] == "test" for u in items) == 20
