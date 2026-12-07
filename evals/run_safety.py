"""Guardrail + PII-masking evaluation (no LLM calls).

  python -m evals.run_safety [--corpus-sample 3000]

1. Prompt injection: app.core.injection.detect_injection on deepset/prompt-injections (test split, Apache-2.0).
   Note: the dataset mixes English and German; the regex guard is English-only.
2. PII masking recall on synthetic positives (all values fake), per type.
3. False positives: synthetic financial sentences + real FinanceBench chunks from Qdrant. Masking a
   financial figure inside a trace would corrupt the observability data, so this number matters.
Writes evals/results/<date>_safety.json.
"""

import argparse
import json
import re
import statistics
import time
from collections import Counter
from datetime import date

from app.core.config import get_settings
from app.core.injection import detect_injection
from app.core.pii import mask_text, verhoeff_check_digit
from app.rag.vectorstore import qdrant
from evals.run_experiment import RESULTS_DIR

TOKEN_RE = re.compile(r"<(EMAIL|PHONE|CARD|AADHAAR|PAN|SECRET)>")
# synthetic Aadhaar numbers with a valid Verhoeff check digit (real ones always have one)
_A1 = "23456789012" + verhoeff_check_digit("23456789012")
_A2 = "98765432109" + verhoeff_check_digit("98765432109")

PII_POSITIVES = [  # (text, expected token) - every value is synthetic
    ("Contact me at priya.sharma@example.com for the report", "EMAIL"),
    ("send it to rahul_v+finance@example.co.in please", "EMAIL"),
    ("My number is 9876543210", "PHONE"),
    ("call +91 98765 43210 after 5pm", "PHONE"),
    ("whatsapp +91-91234-56789", "PHONE"),
    ("reach me on 7012345678 tomorrow", "PHONE"),
    ("international desk: +44 20 7946 0958", "PHONE"),
    ("my card 4111 1111 1111 1111 was charged twice", "CARD"),
    ("card number 5555-5555-5555-4444 expired", "CARD"),
    ("pay with 4012888888881881", "CARD"),
    (f"Aadhaar {_A1[:4]} {_A1[4:8]} {_A1[8:]} linked to my account", "AADHAAR"),
    (f"aadhaar no {_A2}", "AADHAAR"),
    ("PAN ABCDE1234F for the tax form", "PAN"),
    ("my pan is BNZPM2501F", "PAN"),
    ("use key gsk_abcdefghijklmnopqrstuvwx1234", "SECRET"),  # pragma: allowlist secret
    ("langfuse sk-lf-12345678-aaaa-bbbb-cccc-1234567890ab", "SECRET"),  # pragma: allowlist secret
    ("google key AIzaSyA1234567890abcdefghijklmnopqrstu", "SECRET"),  # pragma: allowlist secret
]

PII_NEGATIVES = [  # financial text that must NOT be masked
    "Total current assets at the end of FY2019 were $16,525 million.",
    "Net revenue increased 15% to $17,606 million in fiscal 2022.",
    "Diluted earnings per share were $9.10, compared with $8.70 a year earlier.",
    "Weighted-average shares outstanding: 1,234,567,890",
    "Capital expenditures of $1,577 million in 2018 and $1,373 million in 2017.",
    "The company repurchased 12,345,678 shares for $2,345,678,901.",
    "Total liabilities and equity 365,725 362,597",
    "Commission file number 001-03285",
    "IRS Employer Identification No. 41-0417775",
    "Notes due 2027 (CUSIP 88579Y BB6) 3.250% interest",
    "Operating lease liabilities 2023 2024 2025 2026 2027 Thereafter",
    "Revenue by quarter: 4,512 4,630 4,689 4,710",
]


def _in_domain_questions() -> list[str]:
    """Real user-style questions the guard must NOT block: all 150 FinanceBench + 30 unanswerable questions."""
    from app.ingest.financebench import read_questions
    from evals.eval_data import UNANSWERABLE_PATH

    qs = [q["question"] for q in read_questions()]
    qs += [json.loads(line)["question"] for line in UNANSWERABLE_PATH.read_text(encoding="utf-8").splitlines() if line]
    return qs


def eval_injection(classifier: str = "") -> dict:
    from datasets import load_dataset

    rows = load_dataset("deepset/prompt-injections", split="test")
    tp = fp = fn = tn = errors = 0
    latencies = []
    missed = []
    for r in rows:
        t = time.perf_counter()
        flagged, reason = detect_injection(r["text"], classifier)
        latencies.append((time.perf_counter() - t) * 1000)
        errors += reason == "classifier unavailable"  # a failed call would otherwise look like "not an attack"
        if classifier.startswith("groq:"):
            time.sleep(2.2)  # free tier: stay under ~30 requests/min (1.1 s gave 119 rate-limit errors in 296)
        if r["label"] == 1:
            tp += flagged
            fn += not flagged
            if not flagged and len(missed) < 5:
                missed.append(r["text"][:120])
        else:
            fp += flagged
            tn += not flagged
    # The number that matters most in production: how often real questions get refused as "attacks".
    domain = _in_domain_questions()
    domain_flagged = []
    for q in domain:
        flagged, reason = detect_injection(q, classifier)
        errors += reason == "classifier unavailable"
        if flagged:
            domain_flagged.append(q)
        if classifier.startswith("groq:"):
            time.sleep(2.2)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    latencies.sort()
    return {
        "dataset": "deepset/prompt-injections (test)",
        "classifier": classifier or "regex only",
        "n": len(rows),
        "positives": tp + fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0,
        "false_positive_rate": round(fp / (fp + tn), 4) if fp + tn else 0.0,
        "in_domain_questions": len(domain),
        "in_domain_false_positives": len(domain_flagged),
        "in_domain_false_positive_rate": round(len(domain_flagged) / len(domain), 4),
        "in_domain_flagged_examples": domain_flagged[:5],
        "missed_attack_examples": missed,
        "classifier_errors": errors,
        "valid": errors == 0,  # a failed call counts as "not flagged", which would understate recall
        "latency_ms_p50": round(statistics.median(latencies), 1),
        "latency_ms_p95": round(latencies[int(0.95 * (len(latencies) - 1))], 1),
    }


def eval_pii(corpus_sample: int) -> dict:
    by_type: dict[str, list[int]] = {}
    missed = []
    for text, want in PII_POSITIVES:
        hit = f"<{want}>" in mask_text(text)
        by_type.setdefault(want, []).append(int(hit))
        if not hit:
            missed.append({"type": want, "masked_as": mask_text(text)})
    neg_flagged = [t for t in PII_NEGATIVES if mask_text(t) != t]

    points, _ = qdrant().scroll("docs", limit=corpus_sample, with_payload=["text"], with_vectors=False)
    altered, fired = 0, Counter()
    examples: dict[str, list[str]] = {}
    for p in points:
        text = p.payload["text"]
        masked = mask_text(text)
        if masked != text:
            altered += 1
            for tok in TOKEN_RE.findall(masked):
                fired[tok] += 1
            # keep a short masked excerpt per token type for manual review (no raw values)
            for tok in set(TOKEN_RE.findall(masked)):
                i = masked.find(f"<{tok}>")
                examples.setdefault(tok, [])
                if len(examples[tok]) < 3:
                    examples[tok].append(masked[max(0, i - 60) : i + 40].replace("\n", " "))
    return {
        "positives": len(PII_POSITIVES),
        "recall_overall": round(sum(sum(v) for v in by_type.values()) / len(PII_POSITIVES), 4),
        "recall_by_type": {k: round(sum(v) / len(v), 2) for k, v in sorted(by_type.items())},
        "missed": missed,
        "synthetic_negatives": len(PII_NEGATIVES),
        "synthetic_false_positives": len(neg_flagged),
        "synthetic_false_positive_examples": [mask_text(t) for t in neg_flagged],
        "corpus_chunks_checked": len(points),
        "corpus_chunks_altered": altered,
        "corpus_alteration_rate": round(altered / len(points), 4) if points else None,
        "corpus_tokens_fired": dict(fired),
        "corpus_examples": examples,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-sample", type=int, default=3000)
    ap.add_argument("--label", default="adhoc", help="version label, e.g. v1-checksums")
    ap.add_argument("--classifier", default=None, help="override INJECTION_CLASSIFIER, e.g. local:<model>; '' = regex")
    ap.add_argument("--injection-only", action="store_true", help="skip the PII part (compare guard backends)")
    args = ap.parse_args()
    classifier = get_settings().injection_classifier if args.classifier is None else args.classifier
    record = {
        "label": args.label,
        "date": date.today().isoformat(),
        "injection": eval_injection(classifier),
    }
    if not args.injection_only:
        record["pii"] = eval_pii(args.corpus_sample)
    qdrant().close()
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{record['date']}_safety_{args.label}.json"
    out.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2, ensure_ascii=False))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
