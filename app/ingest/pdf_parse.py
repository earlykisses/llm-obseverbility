"""Page-aware PDF text extraction with an on-disk cache.

Page index is 0-based, matching FinanceBench's `evidence_page_num`.
Cache: data/processed/pages/<parser>/<doc_name>.json  ({"sha256", "parser", "pages": [...]}).
"""

import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from app.core.config import get_settings

PARSERS = ("pdfplumber", "pypdf")


def cache_path(doc_name: str, parser: str) -> Path:
    return get_settings().data_dir / "processed" / "pages" / parser / f"{doc_name}.json"


def extract_pages(pdf_path: Path, parser: str) -> list[str]:
    # Malformed fonts in some filings make pdfminer/pypdf log harmless warnings for every page.
    logging.getLogger("pdfminer").setLevel(logging.ERROR)
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    if parser == "pdfplumber":
        import pdfplumber

        pages = []
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                pages.append(page.extract_text() or "")
                page.close()  # release per-page caches; 10-Ks have hundreds of pages
        return pages
    if parser == "pypdf":
        from pypdf import PdfReader

        return [page.extract_text() or "" for page in PdfReader(pdf_path).pages]
    raise ValueError(f"unknown parser {parser!r}; expected one of {PARSERS}")


def parse_document(pdf_path: Path, doc_name: str, sha256: str, parser: str) -> list[str]:
    """Return page texts, from cache when the source checksum and parser match."""
    path = cache_path(doc_name, parser)
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached.get("sha256") == sha256:
            return cached["pages"]
    pages = extract_pages(pdf_path, parser)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"sha256": sha256, "parser": parser, "pages": pages}, ensure_ascii=False), "utf-8")
    tmp.replace(path)
    return pages


def _parse_job(args: tuple[str, str, str, str]) -> tuple[str, int]:
    pdf_path, doc_name, sha256, parser = args
    return doc_name, len(parse_document(Path(pdf_path), doc_name, sha256, parser))


def parse_many(jobs: list[tuple[Path, str, str]], parser: str, workers: int | None = None) -> dict[str, int]:
    """Parse documents in parallel processes. jobs = [(pdf_path, doc_name, sha256)]. Returns {doc: pages}."""
    workers = workers or min(get_settings().parse_workers, max(1, (os.cpu_count() or 2) - 1))
    args = [(str(p), name, sha, parser) for p, name, sha in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(_parse_job, args))
