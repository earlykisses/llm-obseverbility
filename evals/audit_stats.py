"""Judge vs human on the labelled answers: agreement and Cohen's kappa, the numeric matcher vs the human, why
answers failed (error taxonomy), and accuracy with human grades replacing the judge's. Pure functions.
"""

import statistics
from collections import Counter

from evals import stats


def _grade(x: float) -> str:
    return {1.0: "correct", 0.5: "partial", 0.0: "wrong"}[x]


def judge_agreement(cases: list[dict], labels: dict[str, dict]) -> dict:
    pairs = [(c["judge_score"], labels[c["id"]]["human_score"], c) for c in cases if c["id"] in labels]
    pairs = [(j, h, c) for j, h, c in pairs if j is not None]
    if not pairs:
        raise ValueError("no labelled rows yet")
    judge, human = [j for j, _, _ in pairs], [h for _, h, _ in pairs]
    jb, hb = [j == 1.0 for j in judge], [h == 1.0 for h in human]
    confusion = Counter((_grade(j), _grade(h)) for j, h in zip(judge, human, strict=True))
    lenient = [c["id"] for j, h, c in pairs if j > h]
    strict = [c["id"] for j, h, c in pairs if j < h]
    return {
        "n": len(pairs),
        "raw_agreement": sum(j == h for j, h in zip(judge, human, strict=True)) / len(pairs),
        "kappa_binary": stats.cohen_kappa(jb, hb),
        "kappa_binary_ci": stats.kappa_ci(jb, hb),
        "kappa_3class_linear": stats.cohen_kappa(judge, human, "linear"),
        "kappa_3class_linear_ci": stats.kappa_ci(judge, human, "linear"),
        "judge_accuracy_on_labelled": statistics.mean(judge),
        "human_accuracy_on_labelled": statistics.mean(human),
        "confusion_judge_vs_human": {f"judge {a} / human {b}": n for (a, b), n in sorted(confusion.items())},
        "judge_more_lenient": lenient,
        "judge_stricter": strict,
    }


def numeric_vs_human(cases: list[dict], labels: dict[str, dict]) -> dict | None:
    rows = [(c["numeric_match"], labels[c["id"]]["human_score"]) for c in cases if c["id"] in labels]
    rows = [(m, h) for m, h in rows if m is not None]
    if not rows:
        return None
    return {"n": len(rows), "agreement": sum((m == 1.0) == (h == 1.0) for m, h in rows) / len(rows)}


def taxonomy(cases: list[dict], labels: dict[str, dict]) -> dict:
    """Why each answerable question was not fully correct. Human labels win; the rest is classified automatically."""
    counts: Counter = Counter()
    per_case = {}
    for c in cases:
        lab = labels.get(c["id"])
        if c["status"] != "ok":
            cat = "answer failed (llm_error, e.g. truncated)"
        elif c["refused"]:
            cat = "refused: gold page in context" if c["gold_in_context"] else "refused: gold page not retrieved"
        elif lab is not None:
            if lab["human_score"] == 1.0:
                if (c["judge_score"] or 0) < 1.0:
                    per_case[c["id"]] = "judge error: answer was right"
                    counts["judge error: answer was right"] += 1
                continue
            cat = lab["error_category"] or ("retrieval" if not c["gold_in_context"] else "unlabelled category")
        elif (c["judge_score"] or 0) == 1.0:
            continue
        else:  # judged below 1, not labelled yet
            cat = "retrieval (auto: gold page not in context)" if not c["gold_in_context"] else "not labelled yet"
        per_case[c["id"]] = cat
        counts[cat] += 1
    return {"counts": dict(counts.most_common()), "per_case": per_case}


def corrected_accuracy(cases: list[dict], labels: dict[str, dict]) -> dict:
    """Answer accuracy with human grades replacing the judge's where available (refusals and failures stay 0)."""
    scores = []
    for c in cases:
        if c["id"] in labels:
            scores.append(labels[c["id"]]["human_score"])
        else:
            scores.append(c["judge_score"] or 0.0)
    return {
        "judge_only": statistics.mean(c["judge_score"] or 0.0 for c in cases),
        "human_corrected": statistics.mean(scores),
        "n": len(cases),
    }
