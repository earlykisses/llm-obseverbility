"""Text chunking. Phase 2 replaces this with token-based, page-aware chunking for PDFs."""

import re


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Paragraph-aware chunking with character overlap between consecutive chunks."""
    text = re.sub(r"\n{3,}", "\n\n", text.replace("\r\n", "\n").strip())
    if not text:
        return []
    pieces: list[str] = []
    for para in (p.strip() for p in text.split("\n\n")):
        if not para:
            continue
        if len(para) <= size:
            pieces.append(para)
        else:  # hard-split very long paragraphs
            step = max(size - overlap, 1)
            pieces.extend(para[i : i + size] for i in range(0, max(len(para) - overlap, 1), step))

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + 2 + len(piece) > size:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            if " " in tail:
                tail = tail[tail.index(" ") + 1 :]  # don't start mid-word
            current = f"{tail}\n\n{piece}" if tail else piece
        else:
            current = f"{current}\n\n{piece}" if current else piece
    if current:
        chunks.append(current)
    return chunks
