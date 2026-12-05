"""Eval items per split: FinanceBench questions (answerable) + our unanswerable set, and the regression set built
from users' thumbs-down feedback (evals/feedback.py, roadmap item 9).

  python -m evals.eval_data --upload        # create/refresh Langfuse datasets financebench-dev / -test / -regression

Item shape (Langfuse experiment format):
  input            {"question"}
  expected_output  {"answer", "justification", "evidence": [{"doc_name", "page"}], "should_abstain"}
  metadata         {"id", "kind": answerable|unanswerable, "question_type"|"category", "company"}
"""

import argparse
import json
from pathlib import Path

from app.ingest.financebench import SPLIT_PATH, read_questions

UNANSWERABLE_PATH = Path(__file__).parent / "datasets" / "unanswerable.jsonl"
REGRESSION_PATH = Path(__file__).parent / "datasets" / "regression.jsonl"  # reviewed 👎 cases (evals/feedback.py)
SPLITS = ("dev", "test")  # FinanceBench splits; "regression" is kept apart so dev numbers stay comparable
ALL_SPLITS = (*SPLITS, "regression")
DESCRIPTIONS = {
    "regression": "Reviewed thumbs-down answers from users (evals/feedback.py): a human wrote each gold answer",
}


def dataset_name(split: str) -> str:
    return f"financebench-{split}"


def load_unanswerable() -> list[dict]:
    with UNANSWERABLE_PATH.open(encoding="utf-8-sig") as f:  # tolerate a BOM from Windows editors
        return [json.loads(line) for line in f if line.strip()]


def load_regression() -> list[dict]:
    if not REGRESSION_PATH.exists():
        return []
    with REGRESSION_PATH.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_items(split: str) -> list[dict]:
    if split == "regression":
        return sorted(load_regression(), key=lambda it: it["metadata"]["id"])
    if split not in SPLITS:
        raise ValueError(f"split must be one of {ALL_SPLITS}")
    ids = set(json.loads(SPLIT_PATH.read_text(encoding="utf-8"))[split])
    items = [
        {
            "input": {"question": q["question"]},
            "expected_output": {
                "answer": q["answer"],
                "justification": q.get("justification") or "",
                "evidence": [
                    {"doc_name": e["doc_name"], "page": int(e["evidence_page_num"])}
                    for e in q["evidence"]
                    if e.get("evidence_page_num") is not None
                ],
                "should_abstain": False,
            },
            "metadata": {
                "id": q["financebench_id"],
                "kind": "answerable",
                "question_type": q["question_type"],
                "company": q["company"],
            },
        }
        for q in read_questions()
        if q["financebench_id"] in ids
    ]
    items += [
        {
            "input": {"question": u["question"]},
            "expected_output": {"answer": None, "justification": "", "evidence": [], "should_abstain": True},
            "metadata": {"id": u["id"], "kind": "unanswerable", "category": u["category"], "company": u["company"]},
        }
        for u in load_unanswerable()
        if u["split"] == split
    ]
    return sorted(items, key=lambda it: it["metadata"]["id"])


def upload(split: str) -> tuple[int, int]:
    """Sync the Langfuse dataset with the local split: upsert current items, archive leftovers.

    Returns (active items, newly archived items).
    """
    from langfuse.api.commons.types.dataset_status import DatasetStatus

    from app.core.observability import init_langfuse

    langfuse = init_langfuse()
    name = dataset_name(split)
    langfuse.create_dataset(
        name=name,
        description=DESCRIPTIONS.get(
            split, f"FinanceBench {split} split (answerable, CC-BY-NC-4.0 Patronus AI) + unanswerable questions"
        ),
        metadata={
            "split_file": "evals/datasets/regression.jsonl"
            if split == "regression"
            else "evals/datasets/financebench_split.json"
        },
    )
    items = load_items(split)
    current = set()
    for it in items:
        item_id = f"{name}-{it['metadata']['id']}"  # stable ids: re-running updates instead of duplicating
        current.add(item_id)
        langfuse.create_dataset_item(
            dataset_name=name,
            id=item_id,
            input=it["input"],
            expected_output=it["expected_output"],
            metadata=it["metadata"],
            status=DatasetStatus.ACTIVE,
        )
    archived = 0
    for old in langfuse.get_dataset(name).items:
        if old.id not in current and old.status != DatasetStatus.ARCHIVED:
            langfuse.create_dataset_item(  # keep content, only flip the status
                dataset_name=name,
                id=old.id,
                input=old.input,
                expected_output=old.expected_output,
                metadata=old.metadata,
                status=DatasetStatus.ARCHIVED,
            )
            archived += 1
    langfuse.flush()
    return len(items), archived


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true")
    args = ap.parse_args()
    for split in ALL_SPLITS:
        items = load_items(split)
        if split == "regression" and not items:
            print(f"{dataset_name(split)}: empty (no reviewed feedback yet; see evals/feedback.py)")
            continue
        kinds = {k: sum(i["metadata"]["kind"] == k for i in items) for k in ("answerable", "unanswerable")}
        msg = f"{dataset_name(split)}: {len(items)} items {kinds}"
        if args.upload:
            active, archived = upload(split)
            msg += f" -> Langfuse: {active} active, {archived} archived"
        print(msg)


if __name__ == "__main__":
    main()
