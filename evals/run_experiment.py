"""Run the golden set through the RAG pipeline, score it, and gate on thresholds.

  python -m evals.run_experiment --local            # golden.jsonl straight from disk
  python -m evals.run_experiment                    # Langfuse dataset (see upload_dataset.py)
  python -m evals.run_experiment --no-judge         # skip Gemini judge (saves free-tier quota)

Exit code 1 if any metric is below its threshold -> use it as a CI quality gate.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from app.core.config import get_settings
from app.core.observability import init_langfuse
from app.rag.pipeline import answer
from app.rag.vectorstore import qdrant
from evals.evaluators import ITEM_EVALUATORS, averages, llm_judge

GOLDEN = Path(__file__).with_name("golden.jsonl")
DATASET = "rag-golden"
THRESHOLDS = {  # minimum acceptable averages
    "avg_fact_recall": 0.80,
    "avg_abstain_correct": 0.90,
    "avg_faithfulness": 0.80,
}


def load_local() -> list[dict]:
    return [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()]


def task(*, item, **_):
    data = item["input"] if isinstance(item, dict) else item.input
    result = answer(data["question"], user_id="eval-bot", tags=["eval"])
    return {"answer": result.answer, "contexts": [h.text for h in result.sources], "status": result.status}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true", help="use golden.jsonl instead of the Langfuse dataset")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--concurrency", type=int, default=2, help="keep low for free-tier rate limits")
    args = parser.parse_args()

    langfuse = init_langfuse()
    s = get_settings()
    evaluators = ITEM_EVALUATORS + ([] if args.no_judge else [llm_judge])
    kwargs = dict(
        name="rag-golden-eval",
        run_name=f"{s.generator_model} | {s.app_release} | {datetime.now():%Y-%m-%d %H:%M}",
        task=task,
        evaluators=evaluators,
        run_evaluators=[averages],
        max_concurrency=args.concurrency,
        metadata={"generator": s.generator_model, "prompt_label": s.prompt_label, "release": s.app_release},
    )
    if args.local:
        result = langfuse.run_experiment(data=load_local(), **kwargs)
    else:
        result = langfuse.get_dataset(DATASET).run_experiment(**kwargs)
    langfuse.flush()
    qdrant().close()

    print(result.format())
    scores = {ev.name: ev.value for ev in result.run_evaluations}
    failures = [
        f"{metric}={scores[metric]:.2f} < {minimum:.2f}"
        for metric, minimum in THRESHOLDS.items()
        if metric in scores and scores[metric] < minimum
    ]
    print("\nRun scores:", json.dumps(scores, indent=2))
    if failures:
        print("QUALITY GATE FAILED:", "; ".join(failures))
        return 1
    print("Quality gate passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
