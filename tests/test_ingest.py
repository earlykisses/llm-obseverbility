"""Chunking with a fake token counter (1 token per word): no model download needed."""

from app.ingest.chunking import chunk_page
from app.ingest.financebench import make_split


def words(texts: list[str]) -> list[int]:
    return [len(t.split()) for t in texts]


def test_short_page_is_one_chunk():
    assert chunk_page("Revenue 100\nCost 40", words, max_tokens=50, overlap_tokens=5) == ["Revenue 100\nCost 40"]


def test_blank_page_gives_no_chunks():
    assert chunk_page("  \n\n \n", words, max_tokens=50, overlap_tokens=5) == []


def test_chunks_respect_token_limit_and_keep_lines_whole():
    lines = [f"row {i} " + "v " * 8 for i in range(30)]  # 10 tokens per line
    chunks = chunk_page("\n".join(lines), words, max_tokens=40, overlap_tokens=10)
    assert len(chunks) > 1
    assert all(sum(words(c.split("\n"))) <= 40 for c in chunks)
    original = {ln.strip() for ln in lines}
    assert all(line in original for c in chunks for line in c.split("\n"))  # no table row cut in half


def test_overlap_carries_last_line_forward():
    lines = [f"line{i} a b c d e f g h i" for i in range(12)]  # 10 tokens each
    chunks = chunk_page("\n".join(lines), words, max_tokens=40, overlap_tokens=10)
    assert chunks[0].split("\n")[-1] == chunks[1].split("\n")[0]


def test_overlong_line_is_split_on_words():
    chunks = chunk_page("x " * 120, words, max_tokens=50, overlap_tokens=0)
    assert len(chunks) == 3
    assert all(len(c.split()) <= 50 for c in chunks)


def test_split_is_stratified_and_deterministic():
    rows = [{"financebench_id": f"q{t}{i}", "question_type": t} for t in "abc" for i in range(30)]
    first, second = make_split(rows), make_split(rows)
    assert first == second
    assert len(first["dev"]) == 30 and len(first["test"]) == 60
    assert not set(first["dev"]) & set(first["test"])
    for t in "abc":
        assert sum(q.startswith(f"q{t}") for q in first["dev"]) == 10
