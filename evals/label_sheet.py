"""The human labelling sheet: build the blind rows, and read them back from the CSV as written, Excel's CSV
re-saves (';' separators, '0,5', cp1252) or an Excel workbook (.xlsx). Standard library only.

Used by the judge audit (evals/audit.py, evals/rejudge.py) and the feedback review (evals/feedback.py).
"""

import csv
import io
import random
import zipfile
from pathlib import Path
from xml.etree import ElementTree

CATEGORIES = {
    "retrieval": "the passages don't contain the needed figures (gold page missing, or needed figures elsewhere)",
    "misread": "right passage, wrong number picked (row, year, line item)",
    "reasoning": "right numbers, wrong interpretation or conclusion",
    "arithmetic": "wrong calculation from the right inputs",
    "units": "unit, scale or sign error (millions vs billions, % vs points)",
    "incomplete": "answers only part of the question",
    "gold_issue": "the gold answer itself is wrong or ambiguous",
    "other": "anything else (say what in notes)",
}
LABEL_COLUMNS = ["human_score", "error_category", "notes"]
SHEET_COLUMNS = [
    "order",
    "id",
    "question_type",
    "question",
    "gold_answer",
    "gold_explanation",
    "gold_page",
    "gold_page_in_context",
    "system_answer",
    *LABEL_COLUMNS,
]


def labelling_rows(cases: list[dict], seed: int = 7) -> list[dict]:
    """The blind sheet: answered questions the judge graded, in a seeded random order, without the verdict."""
    graded = [c for c in cases if c["status"] == "ok" and not c["refused"] and c["answer"]]
    random.Random(seed).shuffle(graded)
    return [
        {
            "order": i,
            "id": c["id"],
            "question_type": c["question_type"],
            "question": c["question"],
            "gold_answer": c["gold_answer"],
            "gold_explanation": c["gold_explanation"],
            "gold_page": ", ".join(c["gold_pages"]),
            "gold_page_in_context": "yes" if c["gold_in_context"] else "no",
            "system_answer": c["answer"],
            "human_score": "",
            "error_category": "",
            "notes": "",
        }
        for i, c in enumerate(graded, 1)
    ]


def xlsx_rows(path: Path) -> list[dict]:
    """First worksheet of an .xlsx as dicts keyed by the header row. Standard library only: an .xlsx is a zip of
    XML parts, and adding openpyxl would mean re-locking every requirements file for one Save As."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ElementTree.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{ns['m']}}}t")))
        sheet_name = sorted(n for n in z.namelist() if n.startswith("xl/worksheets/sheet"))[0]
        root = ElementTree.fromstring(z.read(sheet_name))
    table = []
    for row in root.iter(f"{{{ns['m']}}}row"):
        cells = {}
        for c in row.findall("m:c", ns):
            col = "".join(ch for ch in c.get("r", "") if ch.isalpha())
            kind, v = c.get("t"), c.find("m:v", ns)
            if kind == "s" and v is not None:
                value = shared[int(v.text)]
            elif kind == "inlineStr":
                value = "".join(t.text or "" for t in c.iter(f"{{{ns['m']}}}t"))
            else:
                value = v.text if v is not None else ""
            cells[col] = value or ""
        table.append(cells)
    if not table:
        return []
    header = {col: name for col, name in table[0].items()}
    return [{name: r.get(col, "") for col, name in header.items()} for r in table[1:]]


def sheet_rows(sheet: Path) -> list[dict]:
    if sheet.suffix.lower() == ".xlsx":
        return xlsx_rows(sheet)
    raw = sheet.read_bytes()
    text = raw.decode("utf-8-sig") if raw[:3] == b"\xef\xbb\xbf" else _decode(raw)
    dialect = csv.Sniffer().sniff(text.splitlines()[0], delimiters=",;\t")
    return list(csv.DictReader(io.StringIO(text, newline=""), dialect=dialect))  # answers span several lines


def read_labels(sheet: Path) -> dict[str, dict]:
    """{id: {human_score, error_category, notes}} for labelled rows. Reads the CSV as written, Excel's CSV re-saves
    (';' separators, '0,5', cp1252) and Excel workbooks (.xlsx)."""
    labels = {}
    for row in sheet_rows(sheet):
        if not (row.get("id") or "").strip():
            continue
        score = str(row.get("human_score") or "").strip().replace(",", ".")
        if not score:
            continue
        value = float(score)
        if value not in (0.0, 0.5, 1.0):
            raise ValueError(f"{row['id']}: human_score must be 1, 0.5 or 0 (got {score!r})")
        category = (row.get("error_category") or "").strip().lower()
        if value < 1.0 and category and category not in CATEGORIES:
            raise ValueError(f"{row['id']}: unknown error_category {category!r}; use one of {sorted(CATEGORIES)}")
        labels[row["id"]] = {
            "human_score": value,
            "error_category": category,
            "notes": (row.get("notes") or "").strip(),
        }
    return labels


def _decode(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252")  # Excel "CSV (Comma delimited)" on Windows
