"""Run a FinanceBench split through the RAG pipeline as a Langfuse experiment and record the results.

  python -m evals.run_experiment --split dev --label v0-baseline            # tune on dev
  python -m evals.run_experiment --split test --label v0-baseline           # report on test
  python -m evals.run_experiment --split dev --limit 5 --no-judge           # quick smoke run
  python -m evals.run_experiment --split regression --label v2-final        # reviewed thumbs-down cases
  python -m evals.run_experiment --split test --fail-under answer_accuracy=0.30 --fail-over hallucination_rate=0.2

Measurement hygiene:
  - The fallback model is disabled during evals (--allow-fallback to override): a quota error must fail the
    run, never silently swap in another model.
  - Pre-flight: the run refuses to start if it would exceed the Groq daily token budget (--ignore-budget).
  - Circuit breaker: after 3 consecutive LLM failures the remaining items are skipped (no tokens wasted).
  - A run with LLM errors or more than one answering model is saved as *_INVALID.json and exits with code 2.

Writes evals/results/<date>_<split>_<label>.json (config snapshot + metrics + Langfuse link); exits 1 if a
--fail-under / --fail-over gate is violated (used by CI in Phase 11).
"""

import argparse
import json
import sys
import threading
import time
from collections import Counter
from dataclasses import replace
from datetime import date
from pathlib import Path

from app.core.config import get_settings
from app.core.observability import init_langfuse
from app.rag.embeddings import embed_query
from app.rag.pipeline import answer
from app.rag.prompts import get_rag_prompt
from app.rag.retrieval import RetrievalConfig, retrieve
from app.rag.vectorstore import qdrant
from evals import budget
from evals.eval_data import dataset_name, load_items
from evals.evaluators import ERROR_STATUSES, ITEM_EVALUATORS, llm_judge, summary

RESULTS_DIR = Path(__file__).parent / "results"
RETRIEVE_K = 20
MAX_CONSECUTIVE_LLM_ERRORS = 3


def make_task(split: str, label: str):
    state = {"consecutive_errors": 0, "tripped": False}
    lock = threading.Lock()  # run_experiment calls the task concurrently

    def task(*, item, **_):
        question = (item["input"] if isinstance(item, dict) else item.input)["question"]
        with lock:
            tripped = state["tripped"]
        if tripped:  # quota exhausted: don't spend tokens on items whose results would be discarded anyway
            return {
                "answer": "",
                "status": "skipped_quota",
                "contexts": [],
                "sources": [],
                "retrieved": [],
                "model": "",
            }
        t0 = time.perf_counter()
        result = answer(question, user_id="eval-bot", tags=["eval", split, label])
        latency = time.perf_counter() - t0
        with lock:
            if result.status in ("llm_error", "retrieval_error", "overloaded"):
                state["consecutive_errors"] += 1
                if state["consecutive_errors"] >= MAX_CONSECUTIVE_LLM_ERRORS and not state["tripped"]:
                    state["tripped"] = True
                    print(f"circuit breaker: {MAX_CONSECUTIVE_LLM_ERRORS} LLM failures in a row, skipping the rest")
            elif result.status == "ok":
                state["consecutive_errors"] = 0
        # recall@k beyond top_k, with the SAME retrieval config the answer used (filters, reranker, ...)
        wide_cfg = replace(RetrievalConfig.from_settings().with_top_k(RETRIEVE_K), skip_below_gate=None)
        wide = retrieve(question, wide_cfg)  # full retrieval even when gated: recall stays comparable across runs
        retrieved = [[h.doc_name, h.page] for h in wide.hits]
        return {
            "answer": result.answer,
            "status": result.status,
            "contexts": [h.text for h in result.sources],
            "sources": [[h.doc_name, h.page] for h in result.sources],
            "retrieved": retrieved,
            "latency_s": round(latency, 3),
            "model": result.model,
            "route": result.route,
            # cost per correct answer and the accuracy-vs-coverage sweep (evals/coverage.py) need these per item
            "gate_score": round(result.gate_score, 4) if result.gate_score is not None else None,
            "usage": result.usage,
            "trace_id": result.trace_id,
        }

    return task


def config_snapshot() -> dict:
    s = get_settings()
    prompt = get_rag_prompt()
    return {
        "collection": s.collection_name,
        "embedding_model": s.embedding_model,
        "embed_device": s.embed_device,
        "chunk_tokens": s.chunk_tokens,
        "chunk_header": s.chunk_header,
        "top_k": s.top_k,
        "min_relevance": s.min_relevance,
        "retrieval": {
            "hybrid": s.retrieval_hybrid,
            "company_filter": s.retrieval_company_filter,
            "year_filter": s.retrieval_year_filter,
            "reranker": s.reranker_model or None,
            "candidates": s.retrieval_candidates,
        },
        "router": {"enabled": s.router_enabled, "simple_model": s.router_simple_model if s.router_enabled else None},
        "generator": f"{s.generator_provider}/{s.generator_model}",
        "fallback": f"{s.fallback_provider}/{s.fallback_model}" if s.fallback_provider else "disabled",
        "judge": f"{s.judge_provider}/{s.judge_model}",
        "judge_prompt": s.judge_prompt_version,  # v1 until the rubric fix is validated (evals/rejudge.py)
        "max_tokens": s.max_tokens,
        "prompt": f"{s.prompt_name}@{s.prompt_label} v{getattr(prompt, 'version', '?')}"
        + (" (fallback)" if getattr(prompt, "is_fallback", False) else ""),
        "release": s.app_release,
    }


def parse_gates(pairs: list[str]) -> dict[str, float]:
    gates = {}
    for pair in pairs or []:
        key, _, value = pair.partition("=")
        gates[key.strip()] = float(value)
    return gates


def _meta(item) -> dict:
    return (item.get("metadata") if isinstance(item, dict) else getattr(item, "metadata", None)) or {}


def _kind(item) -> str:
    return _meta(item).get("kind", "")


def select_shard(items: list, shard: str | None) -> list:
    """'2/3' -> every 3rd item starting at the 2nd, after sorting by id: stable and balanced across kinds."""
    if not shard:
        return items
    k, n = (int(x) for x in shard.split("/"))
    if not 1 <= k <= n:
        raise ValueError(f"bad --shard {shard!r}")
    ordered = sorted(items, key=lambda it: _meta(it).get("id", ""))
    return ordered[k - 1 :: n]


def item_rows(item_results) -> list[dict]:
    """Per-item record (kind, status, model, scores) so shards can be merged and runs audited later."""
    rows = []
    for r in item_results:
        out = r.output if isinstance(r.output, dict) else {}
        meta = _meta(r.item)
        rows.append(
            {
                "id": meta.get("id"),
                "kind": meta.get("kind"),
                "status": out.get("status"),
                "model": out.get("model"),
                "route": out.get("route") or None,
                "latency_s": out.get("latency_s"),
                "gate_score": out.get("gate_score"),
                "usage": out.get("usage"),
                "trace_id": out.get("trace_id"),
                "metrics": {e.name: e.value for e in r.evaluations},
            }
        )
    return sorted(rows, key=lambda row: row["id"] or "")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # regression = reviewed thumbs-down cases (evals/feedback.py); run it next to every dev eval, report it apart
    ap.add_argument("--split", choices=["dev", "test", "regression"], required=True)
    ap.add_argument("--label", default="adhoc", help="version label, e.g. v0-baseline")
    ap.add_argument("--local", action="store_true", help="use local items instead of the Langfuse dataset")
    ap.add_argument("--limit", type=int, help="first N items only (smoke runs; implies --local)")
    ap.add_argument("--shard", help="K/N: run every N-th item (fits a daily quota); merge with evals.merge_results")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--concurrency", type=int, default=3, help="keep low for Groq rate limits")
    ap.add_argument("--allow-fallback", action="store_true", help="let the fallback model answer (not for baselines)")
    ap.add_argument("--ignore-budget", action="store_true", help="skip the daily token budget pre-flight")
    ap.add_argument("--fail-under", nargs="*", default=[], metavar="METRIC=VALUE")
    ap.add_argument("--fail-over", nargs="*", default=[], metavar="METRIC=VALUE")
    args = ap.parse_args()

    s = get_settings()
    if not args.allow_fallback:
        s.fallback_provider = ""  # llm.complete reads settings per call: generator only for this process
    langfuse = init_langfuse()

    use_local = args.local or args.limit or args.shard  # shards run from the identical local item list
    if use_local:
        items = select_shard(load_items(args.split), args.shard)
        items = items[: args.limit] if args.limit else items
    else:
        dataset = langfuse.get_dataset(dataset_name(args.split))
        items = [i for i in dataset.items if str(getattr(i, "status", "ACTIVE")).endswith("ACTIVE")]
    if not items:
        hint = ": no reviewed feedback yet (python -m evals.feedback queue)" if args.split == "regression" else ""
        print(f"split {args.split!r} has no items{hint}")
        return 0
    n_answerable = sum(_kind(i) == "answerable" for i in items)
    print(f"{len(items)} items ({n_answerable} answerable)" + (f", shard {args.shard}" if args.shard else ""))

    # Router on: the rules are deterministic, so count exactly which questions go to the small model (its own
    # quota pool). Without this the pre-flight charged every answer to the big model and refused a run that fits.
    simple = 0
    if get_settings().router_enabled:
        from app.rag.query_understanding import analyze
        from app.rag.router import route

        questions = [(i["input"] if isinstance(i, dict) else i.input)["question"] for i in items]
        simple = sum(route(q, analyze(q)).tier == "simple" for q in questions)
        print(f"router on: {simple} of {len(items)} questions route to {get_settings().router_simple_model}")
    problems = budget.check(len(items), n_answerable, judge=not args.no_judge, simple_items=simple)
    if problems and not args.ignore_budget:
        print("NOT STARTING: daily token budget would be exceeded ->", "; ".join(problems))
        print("Wait for the quota window to reset, use --limit, or pass --ignore-budget.")
        return 3

    embed_query("warm-up")  # load the embedding model onto the GPU before timing anything
    config = config_snapshot()
    evaluators = ITEM_EVALUATORS + ([] if args.no_judge else [llm_judge])
    kwargs = dict(
        name=f"financebench-{args.split}",
        run_name=f"{args.label} | {args.split}"
        + (f" | shard {args.shard}" if args.shard else "")
        + f" | {date.today().isoformat()}",
        description=f"{args.label}: {json.dumps(config)}",
        task=make_task(args.split, args.label),
        evaluators=evaluators,
        run_evaluators=[summary],
        max_concurrency=args.concurrency,
        metadata={k: str(v) for k, v in config.items()},
    )
    t0 = time.perf_counter()
    result = langfuse.run_experiment(data=items, **kwargs) if use_local else dataset.run_experiment(**kwargs)
    langfuse.flush()
    qdrant().close()

    outputs = [r.output if isinstance(r.output, dict) else {} for r in result.item_results]
    models_used = Counter(o.get("model") for o in outputs if o.get("model"))
    errors = Counter(o.get("status") for o in outputs if o.get("status") in ERROR_STATUSES)
    problems = []
    if errors:
        problems.append(f"LLM errors/skips: {dict(errors)}")
    expected_models = {f"{s.generator_provider}/{s.generator_model}"}
    if s.router_enabled:  # the router legitimately uses two models; anything else is a silent swap
        expected_models.add(f"{s.router_simple_provider}/{s.router_simple_model}")
    if unexpected := set(models_used) - expected_models:
        problems.append(f"answers came from unexpected models {sorted(unexpected)}: {dict(models_used)}")
    if len(result.item_results) < len(items):
        problems.append(f"only {len(result.item_results)}/{len(items)} items produced results")

    metrics = {e.name: e.value for e in result.run_evaluations}
    if metrics.get("judge_errors"):  # accuracy would be averaged over fewer items: biased, not comparable
        problems.append(f"judge errors: {int(metrics['judge_errors'])} (judge quota or parse failures)")
    record = {
        "label": args.label,
        "split": args.split,
        "shard": args.shard,
        "date": date.today().isoformat(),
        "items": len(result.item_results),
        "judge": not args.no_judge,
        "valid": not problems,
        "problems": problems,
        "models_used": dict(models_used),
        "duration_s": round(time.perf_counter() - t0, 1),
        "config": config,
        "metrics": metrics,
        "langfuse": getattr(result, "dataset_run_url", None) or getattr(result, "experiment_url", None),
        "item_rows": item_rows(result.item_results),
    }
    if not args.limit:
        RESULTS_DIR.mkdir(exist_ok=True)
        shard = f"_shard{args.shard.replace('/', 'of')}" if args.shard else ""
        suffix = "" if record["valid"] else "_INVALID"
        out = RESULTS_DIR / f"{record['date']}_{args.split}_{args.label}{shard}{suffix}.json"
        out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(f"saved {out}")
    print(json.dumps(record["metrics"], indent=2))
    print("models used:", dict(models_used), "| langfuse:", record["langfuse"])

    if problems:
        print("RUN INVALID:", "; ".join(problems))
        return 2
    failures = [
        f"{k}={metrics.get(k)} < {v}" for k, v in parse_gates(args.fail_under).items() if metrics.get(k, -1) < v
    ] + [f"{k}={metrics.get(k)} > {v}" for k, v in parse_gates(args.fail_over).items() if metrics.get(k, 1e9) > v]
    if failures:
        print("QUALITY GATE FAILED:", "; ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
