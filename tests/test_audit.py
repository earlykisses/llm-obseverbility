"""Judge validation and error taxonomy (evals/audit.py, roadmap items 2 and 3). Pure functions, no Langfuse."""

import pytest

from evals import audit, stats


def test_cohen_kappa_known_values():
    assert stats.cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert stats.cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)  # po 0.75, pe 0.5
    assert stats.cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]) == pytest.approx(-1.0)  # always opposite
    # Linear weights: 1 vs 0.5 costs half of 1 vs 0, so near misses lower kappa less.
    near = stats.cohen_kappa([1.0, 0.5, 0.0, 1.0], [0.5, 0.5, 0.0, 1.0], "linear")
    far = stats.cohen_kappa([1.0, 0.5, 0.0, 1.0], [0.0, 0.5, 0.0, 1.0], "linear")
    assert near > far
    lo, hi = stats.kappa_ci([1, 1, 0, 0, 1, 0, 1, 1], [1, 1, 0, 1, 1, 0, 1, 0])
    assert -1.0 <= lo <= hi <= 1.0


def _case(i, judge, *, status="ok", refused=False, gold_in_context=True, numeric=None):
    return {
        "id": f"q{i}",
        "status": status,
        "refused": refused,
        "gold_in_context": gold_in_context,
        "judge_score": judge,
        "numeric_match": numeric,
        "answer": "an answer",
        "question_type": "metrics-generated",
        "question": f"question {i}",
        "gold_answer": "1",
        "gold_explanation": "",
        "gold_pages": ["DOC p.1"],
    }


def test_build_cases_joins_trace_and_gold_page():
    record = {
        "item_rows": [
            {"id": "a", "kind": "answerable", "status": "ok", "metrics": {"correctness": 1.0, "abstain_correct": 1.0}},
            {"id": "b", "kind": "answerable", "status": "ok", "metrics": {"correctness": 0.0, "abstain_correct": 0.0}},
            {"id": "u", "kind": "unanswerable", "status": "ok", "metrics": {"abstain_correct": 1.0}},
        ]
    }
    items = [
        {
            "input": {"question": q},
            "metadata": {"id": i, "question_type": "t"},
            "expected_output": {"answer": "x", "justification": "", "evidence": "[{'doc_name': 'D', 'page': 4}]"},
        }
        for i, q in (("a", "Q a"), ("b", "Q b"), ("u", "Q u"))
    ]
    traces = {"Q a": {"trace_id": "t1", "answer": "x [1]", "sources": ["D p.5", "D p.9"]}}
    cases = audit.build_cases(record, items, traces, {"t1": {"correctness": "matches"}})
    assert [c["id"] for c in cases] == ["a", "b"]  # answerable only
    assert cases[0]["gold_pages"] == ["D p.5"] and cases[0]["gold_in_context"]  # 0-based page 4 = "p.5"
    assert cases[0]["judge_reason"] == "matches" and cases[1]["refused"]


def test_labelling_sheet_is_blind_and_skips_ungraded_answers():
    cases = [_case(1, 1.0), _case(2, 0.0, refused=True), _case(3, 0.0, status="llm_error"), _case(4, 0.5)]
    rows = audit.labelling_rows(cases)
    assert {r["id"] for r in rows} == {"q1", "q4"}
    assert not any("judge" in k for k in rows[0])  # the verdict is never on the sheet
    assert rows == audit.labelling_rows(cases)  # seeded order: reproducible


def test_read_labels_accepts_excel_resaves(tmp_path):
    sheet = tmp_path / "x_labels.csv"
    sheet.write_bytes("id;human_score;error_category;notes\nq1;1;;\nq2;0,5;Units;scale\nq3;;;\n".encode("cp1252"))
    labels = audit.read_labels(sheet)
    assert labels == {
        "q1": {"human_score": 1.0, "error_category": "", "notes": ""},
        "q2": {"human_score": 0.5, "error_category": "units", "notes": "scale"},
    }  # q3 not labelled yet
    sheet.write_text("id,human_score,error_category,notes\nq1,0.7,,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="1, 0.5 or 0"):
        audit.read_labels(sheet)


def test_read_labels_from_an_excel_workbook(tmp_path):
    """The owner saved the 2026-12-04 sheet as .xlsx: read it with the standard library (no openpyxl)."""
    import zipfile

    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    shared = ["id", "human_score", "error_category", "notes", "q1", "q2", "misread", "wrong row"]
    sst = f'<sst xmlns="{main}">' + "".join(f"<si><t>{s}</t></si>" for s in shared) + "</sst>"

    def cell(ref, value, shared_index=True):
        return f'<c r="{ref}" t="s"><v>{value}</v></c>' if shared_index else f'<c r="{ref}"><v>{value}</v></c>'

    rows = [
        "".join(cell(f"{c}1", i) for i, c in enumerate("ABCD")),
        cell("A2", 4) + cell("B2", 1, False),  # q1, numeric 1, empty category/notes
        cell("A3", 5) + cell("B3", 0.5, False) + cell("C3", 6) + cell("D3", 7),
    ]
    sheet = f'<worksheet xmlns="{main}"><sheetData>' + "".join(f"<row>{r}</row>" for r in rows)
    sheet += "</sheetData></worksheet>"
    path = tmp_path / "x_labels.xlsx"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/sharedStrings.xml", sst)
        z.writestr("xl/worksheets/sheet1.xml", sheet)
    assert audit.read_labels(path) == {
        "q1": {"human_score": 1.0, "error_category": "", "notes": ""},
        "q2": {"human_score": 0.5, "error_category": "misread", "notes": "wrong row"},
    }


def test_agreement_and_taxonomy():
    cases = [
        _case(1, 1.0, numeric=1.0),  # both say correct
        _case(2, 1.0, numeric=0.0),  # judge too lenient
        _case(3, 0.0),  # judge too strict: answer was right
        _case(4, 0.5, gold_in_context=False),  # partial, human says retrieval
        _case(5, 0.0, gold_in_context=False),  # not labelled: auto retrieval
        _case(6, 0.0, refused=True, gold_in_context=False),
        _case(7, 0.0, status="llm_error"),
    ]
    labels = {
        "q1": {"human_score": 1.0, "error_category": "", "notes": ""},
        "q2": {"human_score": 0.0, "error_category": "arithmetic", "notes": ""},
        "q3": {"human_score": 1.0, "error_category": "", "notes": ""},
        "q4": {"human_score": 0.5, "error_category": "retrieval", "notes": ""},
    }
    a = audit.judge_agreement(cases, labels)
    assert a["n"] == 4 and a["raw_agreement"] == 0.5
    assert a["judge_more_lenient"] == ["q2"] and a["judge_stricter"] == ["q3"]
    tax = audit.taxonomy(cases, labels)["counts"]
    assert tax == {
        "arithmetic": 1,
        "judge error: answer was right": 1,
        "retrieval": 1,
        "retrieval (auto: gold page not in context)": 1,
        "refused: gold page not retrieved": 1,
        "answer failed (llm_error, e.g. truncated)": 1,
    }
    acc = audit.corrected_accuracy(cases, labels)
    assert acc["judge_only"] == pytest.approx(2.5 / 7) and acc["human_corrected"] == pytest.approx(2.5 / 7)
    assert audit.numeric_vs_human(cases, labels) == {"n": 2, "agreement": 1.0}
