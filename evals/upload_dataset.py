"""Upload evals/golden.jsonl to Langfuse as dataset `rag-golden` (safe to re-run: items upsert by id).

python -m evals.upload_dataset
"""

from app.core.observability import init_langfuse
from evals.run_experiment import DATASET, load_local


def main() -> None:
    langfuse = init_langfuse()
    langfuse.create_dataset(
        name=DATASET, description="Golden Q&A for the RAG chatbot (incl. abstain + injection cases)"
    )
    items = load_local()
    for item in items:
        langfuse.create_dataset_item(
            dataset_name=DATASET,
            id=f"{DATASET}-{item['id']}",
            input=item["input"],
            expected_output=item["expected_output"],
            metadata={"case": item["id"]},
        )
    langfuse.flush()
    print(f"Uploaded {len(items)} items to dataset '{DATASET}'.")


if __name__ == "__main__":
    main()
