"""Token-based, line-aware chunking within a single page.

Chunks never cross pages, so every chunk cites exactly one page (FinanceBench evidence is page-level).
Lines are the unit, so a table row is never split across chunks unless the row itself is too long.
"""

from collections.abc import Callable

TokenCounter = Callable[[list[str]], list[int]]  # batch: texts -> token counts (no special tokens)


def _split_long_line(line: str, count: TokenCounter, max_tokens: int) -> list[str]:
    words = line.split()
    lengths = count(words)
    pieces, cur, cur_tok = [], [], 0
    for word, n in zip(words, lengths, strict=True):
        if cur and cur_tok + n > max_tokens:
            pieces.append(" ".join(cur))
            cur, cur_tok = [], 0
        cur.append(word)
        cur_tok += n
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def chunk_page(text: str, count: TokenCounter, max_tokens: int, overlap_tokens: int) -> list[str]:
    lines = [ln.strip() for ln in text.replace("\r\n", "\n").split("\n")]
    lines = [ln for ln in lines if ln]
    if not lines:
        return []

    units: list[tuple[str, int]] = []
    for line, n in zip(lines, count(lines), strict=True):
        if n <= max_tokens:
            units.append((line, n))
        else:  # a single line longer than a chunk (rare): split on words
            pieces = _split_long_line(line, count, max_tokens)
            units.extend(zip(pieces, count(pieces), strict=True))

    chunks: list[str] = []
    cur: list[tuple[str, int]] = []
    cur_tok = 0
    for unit in units:
        if cur and cur_tok + unit[1] > max_tokens:
            chunks.append("\n".join(u[0] for u in cur))
            keep, kept = [], 0  # carry trailing lines (<= overlap_tokens) into the next chunk
            for prev in reversed(cur):
                if kept + prev[1] > overlap_tokens:
                    break
                keep.insert(0, prev)
                kept += prev[1]
            cur, cur_tok = keep, kept
        cur.append(unit)
        cur_tok += unit[1]
    if cur:
        chunks.append("\n".join(u[0] for u in cur))
    return chunks
