from app.ingest.chunking import chunk_text


def test_short_text_is_one_chunk():
    assert chunk_text("hello world", size=100, overlap=10) == ["hello world"]


def test_empty_text_gives_no_chunks():
    assert chunk_text("   \n\n  ", size=100, overlap=10) == []


def test_chunks_respect_size_and_overlap():
    paras = [f"Paragraph {i} " + "word " * 30 for i in range(10)]
    chunks = chunk_text("\n\n".join(paras), size=400, overlap=60)
    assert len(chunks) > 1
    assert all(len(c) <= 400 + 60 + 2 for c in chunks)
    # consecutive chunks share some text (overlap)
    assert any(chunks[i][-20:].split()[-1] in chunks[i + 1] for i in range(len(chunks) - 1))


def test_long_paragraph_is_hard_split():
    chunks = chunk_text("x" * 2000, size=500, overlap=50)
    assert len(chunks) >= 4
    assert all(len(c) <= 500 + 50 + 2 for c in chunks)
