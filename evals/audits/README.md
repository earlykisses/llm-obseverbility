# Judge audit: how to label

This folder holds the human side of roadmap items 2 (validate the LLM judge) and 3 (error taxonomy).

| File | What it is |
|---|---|
| `<run>_labels.csv` | **the sheet you fill**: one row per answer the judge graded, in a seeded random order |
| `<run>_cases.json` | the answer key: answers, context sources and the judge's verdicts. **Don't open it while labelling** |

Make them with `python -m evals.audit prepare evals/results/<run>.json`. Score with
`python -m evals.audit score evals/audits/<run>_labels.csv`, which writes `evals/results/<date>_<split>_<label>_judge-audit.json`.

## Steps

1. Open `<run>_labels.csv` in Excel. Widen `question`, `gold_answer` and `system_answer`, and turn on Wrap Text.
2. Work top to bottom. The order is random, so if you stop early, the rows you did are still a fair sample. Aim for
   at least 40 of the 76; all 76 is best.
3. For each row, compare `system_answer` with `gold_answer` and `gold_explanation`, then fill:
   - **`human_score`:** `1` = correct, `0.5` = partly correct, `0` = wrong. Use the judge's standard: numbers within
     ~1% (rounding is fine), the same conclusion for yes/no questions, and the key facts for "why" questions. A
     different but equivalent unit is fine ($1.577 billion = $1,577 million).
   - **`error_category`** (only when the score is below 1), one of:
     - `retrieval`: the answer lacks the needed figures. `gold_page_in_context = no` is a strong hint.
     - `misread`: right page available, but the wrong row, year or line item was used.
     - `reasoning`: right numbers, wrong interpretation or conclusion.
     - `arithmetic`: wrong calculation from the right inputs.
     - `units`: unit, scale or sign error.
     - `incomplete`: only part of the question answered.
     - `gold_issue`: the gold answer itself looks wrong or ambiguous.
     - `other`: say what in `notes`.
   - **`notes`** (optional): anything worth remembering.
4. Save. CSV ("CSV UTF-8" or plain) and Excel workbooks (`.xlsx`) both work. The scorer also reads `;` separators
   and `0,5`.

Don't look at the judge's verdicts (Langfuse scores or `_cases.json`) before you finish: the point is an
independent second opinion. Refusals and failed answers are not on the sheet; they are classified automatically.

## Results

2026-12-04, test run `v2-final`: 76 answers labelled blind (`2026-12-04_test_v2-final_labels.xlsx`). Judge vs human:
Cohen's kappa 0.72, weighted 0.80, same grade 84%. 72% of failures happened when the gold page never reached the
model. Full write-up in `docs/results.md`.
