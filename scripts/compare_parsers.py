"""Pick the PDF parser by measurement, using only DEV-split questions.

  python -m scripts.compare_parsers

For every gold evidence page of a dev question it compares the parsed page text with FinanceBench's
`evidence_text_full_page` (token F1) and checks whether the gold evidence snippet is recoverable
(>= 90% of its tokens on the page). Also reports which page offset matches best (0-based check) and speed.
Caveat: FinanceBench's own page text came from some extractor, so F1 slightly favours a similar one.
"""

import json
import re
import time
from collections import Counter
from difflib import SequenceMatcher
from statistics import mean

from app.ingest.financebench import PDF_DIR, SPLIT_PATH, read_questions
from app.ingest.pdf_parse import PARSERS, parse_document, parse_many

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def tokens(text: str) -> Counter:
    return Counter(TOKEN_RE.findall(text.lower()))


def f1(gold: Counter, pred: Counter) -> float:
    overlap = sum((gold & pred).values())
    if not overlap:
        return 0.0
    p, r = overlap / sum(pred.values()), overlap / sum(gold.values())
    return 2 * p * r / (p + r)


def recall(gold: Counter, pred: Counter) -> float:
    return sum((gold & pred).values()) / max(sum(gold.values()), 1)


def main() -> None:
    manifest = json.loads((PDF_DIR.parents[2] / "manifest.json").read_text(encoding="utf-8"))["documents"]
    dev = set(json.loads(SPLIT_PATH.read_text(encoding="utf-8"))["dev"])
    evidence = [
        ev
        for q in read_questions()
        if q["financebench_id"] in dev
        for ev in q["evidence"]
        if ev.get("evidence_page_num") is not None
    ]
    docs = sorted({ev["doc_name"] for ev in evidence})
    print(f"dev evidence pages: {len(evidence)} across {len(docs)} documents")

    parsed_pages: dict[str, dict] = {p: {} for p in PARSERS}
    for parser in PARSERS:
        jobs = [(PDF_DIR / f"{d}.pdf", d, manifest[d]["sha256"]) for d in docs]
        t0 = time.perf_counter()
        page_counts = parse_many(jobs, parser)
        elapsed = time.perf_counter() - t0
        total_pages = sum(page_counts.values())

        f1s, orders, snippet_hits, offsets, empty = [], [], 0, Counter(), 0
        for ev in evidence:
            pages = parse_document(
                PDF_DIR / f"{ev['doc_name']}.pdf", ev["doc_name"], manifest[ev["doc_name"]]["sha256"], parser
            )
            parsed_pages[parser][(ev["doc_name"], int(ev["evidence_page_num"]))] = pages[int(ev["evidence_page_num"])]
            p = int(ev["evidence_page_num"])
            gold_text = ev.get("evidence_text_full_page") or ""
            gold = tokens(gold_text)
            scored = {off: f1(gold, tokens(pages[p + off])) for off in (-1, 0, 1) if 0 <= p + off < len(pages)}
            offsets[max(scored, key=scored.get)] += 1
            page = pages[p] if p < len(pages) else ""
            empty += not page.strip()
            f1s.append(scored.get(0, 0.0))
            # order-sensitive: are words (and table rows) in the same sequence as the gold page?
            orders.append(
                SequenceMatcher(
                    None, TOKEN_RE.findall(gold_text.lower()), TOKEN_RE.findall(page.lower()), autojunk=False
                ).ratio()
            )
            snippet_hits += recall(tokens(ev.get("evidence_text") or ""), tokens(page)) >= 0.9
        print(
            f"{parser:11} page-F1 {mean(f1s):.4f} | word-order similarity {mean(orders):.4f} "
            f"| evidence snippet found {snippet_hits}/{len(evidence)} | empty {empty} | best offset {dict(offsets)} "
            f"| {total_pages} pages in {elapsed:.0f}s ({total_pages / max(elapsed, 1e-9):.0f} pages/s, parallel)"
        )

    a, b = (parsed_pages[p] for p in PARSERS)
    identical = sum(a[k] == b[k] for k in a)
    same_words = sum(tokens(a[k]) == tokens(b[k]) for k in a)
    print(f"evidence pages with identical text in both parsers: {identical}/{len(a)}")
    print(f"evidence pages with the same words (any order): {same_words}/{len(a)}")


if __name__ == "__main__":
    main()
