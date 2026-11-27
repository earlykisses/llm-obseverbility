"""File loaders. Phase 2 adds page-aware PDF parsing for FinanceBench."""

from pathlib import Path

SUPPORTED = {".pdf", ".md", ".txt"}


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8", errors="ignore")
