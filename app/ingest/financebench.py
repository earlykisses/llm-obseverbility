"""FinanceBench acquisition: questions (Hugging Face `datasets`) + the PDFs they reference (GitHub).

  python -m app.ingest.financebench        # questions, referenced PDFs, manifest, dev/test split

Writes
  data/raw/financebench/questions.jsonl     git-ignored (CC-BY-NC-4.0 data; regenerate with this command)
  data/raw/financebench/pdfs/*.pdf          git-ignored
  data/manifest.json                        tracked: checksum, size and metadata per document
  evals/datasets/financebench_split.json    tracked: question ids in the dev / test split

Re-running only downloads PDFs that are missing or whose checksum changed.
"""

import hashlib
import json
import logging
import random
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.core.config import ROOT, get_settings

log = logging.getLogger(__name__)

RAW_DIR = get_settings().data_dir / "raw" / "financebench"
PDF_DIR = RAW_DIR / "pdfs"
QUESTIONS_PATH = RAW_DIR / "questions.jsonl"
MANIFEST_PATH = get_settings().data_dir / "manifest.json"
SPLIT_PATH = ROOT / "evals" / "datasets" / "financebench_split.json"
DEV_FRACTION = 1 / 3
SPLIT_SEED = 42


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_questions() -> list[dict]:
    """Download the 150 questions via Hugging Face `datasets` and cache them as JSONL."""
    from datasets import load_dataset  # heavy import; HF_HOME is already pointed at .cache/ by config

    rows = [dict(r) for r in load_dataset(get_settings().financebench_dataset, split="train")]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with QUESTIONS_PATH.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    return rows


def read_questions() -> list[dict]:
    with QUESTIONS_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _download(url: str, dest: Path, attempts: int = 4) -> None:
    tmp = dest.with_suffix(".part")
    for attempt in range(1, attempts + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "llm-observability-ingest"})
            with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
            with tmp.open("rb") as f:
                if f.read(5) != b"%PDF-":
                    raise ValueError("response is not a PDF")
            tmp.replace(dest)
            return
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            if attempt == attempts:
                raise RuntimeError(f"download failed after {attempts} attempts: {url}: {exc}") from exc
            time.sleep(2**attempt)


def build_manifest(rows: list[dict]) -> dict:
    s = get_settings()
    docs: dict[str, dict] = {}
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        counts[r["doc_name"]] += 1
        docs.setdefault(
            r["doc_name"],
            {
                "company": r["company"],
                "doc_type": r["doc_type"],
                "doc_period": int(r["doc_period"]),
                "gics_sector": r["gics_sector"],
                "url": f"{s.financebench_pdf_base_url}/{urllib.parse.quote(r['doc_name'])}.pdf",
            },
        )
    for name, meta in docs.items():
        meta["questions"] = counts[name]
    return {
        "dataset": s.financebench_dataset,
        "dataset_license": "cc-by-nc-4.0",
        "documents": dict(sorted(docs.items())),
    }


def download_pdfs(manifest: dict, workers: int = 8) -> dict[str, str]:
    """Fetch missing/changed PDFs; fill sha256 + bytes into the manifest. Returns {doc: action}."""
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    previous = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["documents"] if MANIFEST_PATH.exists() else {}

    def fetch(item: tuple[str, dict]) -> tuple[str, str]:
        name, meta = item
        dest = PDF_DIR / f"{name}.pdf"
        known = previous.get(name, {}).get("sha256")
        if dest.exists() and known and sha256_file(dest) == known:
            action = "unchanged"
        else:
            _download(meta["url"], dest)
            action = "downloaded"
        meta["sha256"] = sha256_file(dest)
        meta["bytes"] = dest.stat().st_size
        meta["pages"] = previous.get(name, {}).get("pages") if action == "unchanged" else None
        return name, action

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(fetch, manifest["documents"].items()))


def make_split(rows: list[dict]) -> dict:
    """Deterministic dev/test split, stratified by question_type. Tune on dev, report on test."""
    by_type: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        by_type[r["question_type"]].append(r["financebench_id"])
    rng = random.Random(SPLIT_SEED)
    dev, test = [], []
    for qtype in sorted(by_type):
        ids = sorted(by_type[qtype])
        rng.shuffle(ids)
        k = round(len(ids) * DEV_FRACTION)
        dev += ids[:k]
        test += ids[k:]
    return {"seed": SPLIT_SEED, "stratified_by": "question_type", "dev": sorted(dev), "test": sorted(test)}


def save_manifest(manifest: dict) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    t0 = time.perf_counter()
    rows = load_questions()
    manifest = build_manifest(rows)
    actions = download_pdfs(manifest)
    save_manifest(manifest)
    if not SPLIT_PATH.exists():  # never reshuffle an existing split: it would leak test questions into tuning
        SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
        SPLIT_PATH.write_text(json.dumps(make_split(rows), indent=2) + "\n", encoding="utf-8")
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    total_mb = sum(d["bytes"] for d in manifest["documents"].values()) / 1e6
    downloaded = sum(a == "downloaded" for a in actions.values())
    print(
        f"questions={len(rows)} docs={len(manifest['documents'])} ({total_mb:.0f} MB) "
        f"downloaded={downloaded} unchanged={len(actions) - downloaded} "
        f"split dev={len(split['dev'])} test={len(split['test'])} in {time.perf_counter() - t0:.0f}s"
    )


if __name__ == "__main__":
    main()
