"""Generate the report's diagrams as SVG (rendered to PNG by render.ps1 with headless Edge).

  python docs/report/diagrams/build_diagrams.py

Diagrams are code so they stay in sync with the system and can be reviewed in diffs.
"""

from html import escape
from pathlib import Path

OUT = Path(__file__).parent / "svg"
FONT = "Segoe UI, Arial, sans-serif"
INK, MUTED, LINE = "#1f2937", "#6b7280", "#9ca3af"
FILL = {
    "api": "#dbeafe",
    "store": "#dcfce7",
    "ext": "#fef3c7",
    "obs": "#ede9fe",
    "ci": "#fce7f3",
    "plain": "#f3f4f6",
    "warn": "#fee2e2",
    "ok": "#d1fae5",
    "white": "#ffffff",
}
STROKE = {
    "api": "#3b82f6",
    "store": "#16a34a",
    "ext": "#d97706",
    "obs": "#7c3aed",
    "ci": "#db2777",
    "plain": "#6b7280",
    "warn": "#dc2626",
    "ok": "#059669",
    "white": "#9ca3af",
}


class Svg:
    def __init__(self, w: int, h: int, title: str = ""):
        self.w, self.h, self.parts = w, h, []
        self.parts.append(
            '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker>'
            '<marker id="o" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10" fill="none" stroke="{INK}"/></marker></defs>'
        )
        self.parts.append(f'<rect width="{w}" height="{h}" fill="#ffffff"/>')
        if title:
            self.text(24, 34, title, size=20, weight=700, anchor="start")

    def text(self, x, y, s, size=13, weight=400, anchor="middle", color=INK, italic=False):
        style = ' font-style="italic"' if italic else ""
        for i, line in enumerate(str(s).split("\n")):
            self.parts.append(
                f'<text x="{x}" y="{y + i * (size + 4)}" font-family="{FONT}" font-size="{size}" '
                f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}"{style}>{escape(line)}</text>'
            )

    def box(self, x, y, w, h, label, kind="plain", sub="", size=14, rx=8, dash=False):
        d = ' stroke-dasharray="6 4"' if dash else ""
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{FILL[kind]}" '
            f'stroke="{STROKE[kind]}" stroke-width="1.6"{d}/>'
        )
        lines = label.split("\n")
        sub_lines = sub.split("\n") if sub else []
        total = len(lines) * (size + 4) + len(sub_lines) * 15
        cy = y + h / 2 - total / 2 + size
        for i, ln in enumerate(lines):
            self.text(x + w / 2, cy + i * (size + 4), ln, size=size, weight=600)
        for j, ln in enumerate(sub_lines):
            self.text(x + w / 2, cy + len(lines) * (size + 4) + j * 15, ln, size=11.5, color=MUTED)

    def group(self, x, y, w, h, label, kind="white"):
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="none" stroke="{STROKE[kind]}" '
            'stroke-width="1.4" stroke-dasharray="7 5"/>'
        )
        self.text(x + 14, y + 22, label, size=13, weight=700, anchor="start", color=STROKE[kind])

    def arrow(self, pts, label="", dashed=False, lx=None, ly=None, color=INK, both=False, size=11.5):
        d = " ".join(f"{'M' if i == 0 else 'L'}{x},{y}" for i, (x, y) in enumerate(pts))
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        start = ' marker-start="url(#a)"' if both else ""
        self.parts.append(
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.5"{dash} marker-end="url(#a)"{start}/>'
        )
        if label:
            (x1, y1), (x2, y2) = pts[0], pts[-1]
            tx = lx if lx is not None else (x1 + x2) / 2
            ty = ly if ly is not None else (y1 + y2) / 2 - 6
            self.label_bg(tx, ty, label, size)

    def label_bg(self, x, y, s, size=11.5):
        lines = s.split("\n")
        wid = max(len(ln) for ln in lines) * size * 0.56 + 10
        hgt = len(lines) * (size + 4) + 4
        self.parts.append(
            f'<rect x="{x - wid / 2}" y="{y - size - 2}" width="{wid}" height="{hgt}" fill="#ffffff" opacity="0.92"/>'
        )
        for i, ln in enumerate(lines):
            self.text(x, y + i * (size + 4), ln, size=size, color="#374151")

    def diamond(self, cx, cy, w, h, label, kind="ext"):
        pts = f"{cx},{cy - h / 2} {cx + w / 2},{cy} {cx},{cy + h / 2} {cx - w / 2},{cy}"
        self.parts.append(f'<polygon points="{pts}" fill="{FILL[kind]}" stroke="{STROKE[kind]}" stroke-width="1.6"/>')
        lines = label.split("\n")
        for i, ln in enumerate(lines):
            self.text(cx, cy + 5 - (len(lines) - 1) * 8 + i * 16, ln, size=12.5, weight=600)

    def save(self, name: str):
        OUT.mkdir(parents=True, exist_ok=True)
        body = "".join(self.parts)
        (OUT / f"{name}.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}">{body}</svg>\n',
            encoding="utf-8",
        )
        return name


# --------------------------------------------------------------------------------------------- diagrams


def context():
    s = Svg(1200, 620, "System context")
    s.box(450, 240, 300, 130, "RAG service", "api", "FastAPI + retrieval + LLM routing\nrunning in docker compose", 18)
    s.box(60, 90, 230, 80, "API client / user", "plain", "X-API-Key, session_id")
    s.box(60, 260, 230, 80, "Gradio UI (/ui)", "plain", "chat + 👍/👎 feedback")
    s.box(60, 440, 230, 80, "Operator", "plain", "Grafana, runbook, Langfuse")
    s.box(910, 70, 240, 80, "Groq API (free tier)", "ext", "gpt-oss-120b / 20b, qwen judge")
    s.box(910, 200, 240, 80, "Langfuse Cloud", "obs", "traces · scores · prompts · datasets")
    s.box(910, 330, 240, 80, "Hugging Face + GitHub", "ext", "FinanceBench questions + PDFs\nmodel weights")
    s.box(910, 460, 240, 80, "GitHub Actions", "ci", "lint · tests · retrieval gate")
    s.arrow([(290, 130), (450, 270)], "POST /v1/chat")
    s.arrow([(290, 300), (450, 305)], "HTTP (same API)")
    s.arrow([(290, 480), (450, 345)], "dashboards, alerts", dashed=True)
    s.arrow([(750, 260), (910, 110)], "chat completions")
    s.arrow([(750, 290), (910, 240)], "OTel traces, scores")
    s.arrow([(910, 370), (750, 330)], "ingestion (once)", dashed=True)
    s.arrow([(910, 500), (750, 355)], "snapshot restore, evals", dashed=True)
    s.text(600, 600, "All service ports bind to 127.0.0.1; only outbound HTTPS leaves the machine.", 12, color=MUTED)
    return s.save("01_context")


def containers():
    s = Svg(1280, 770, "Deployment: docker compose on the laptop (RTX 4050, 16 GB RAM)")
    s.group(30, 60, 1220, 560, "docker compose network (all host ports bound to 127.0.0.1)", "api")
    s.box(
        70,
        110,
        330,
        200,
        "api :8000",
        "api",
        "FastAPI + uvicorn (1 worker)\nGPU 0: bge-base embed + bge-m3 rerank\nGradio UI mounted at /ui\n"
        "non-root, models baked in, HF offline\nmem limit 6 GB · healthcheck /ready",
        17,
    )
    s.box(520, 100, 250, 110, "qdrant :6333", "store", "v1.20.2 · API key\nalias docs → collection v1\n28,560 points")
    s.box(520, 250, 250, 110, "redis :6379", "store", "8.12 · password · 256 MB LRU\ncache · history · rate limits")
    s.box(880, 250, 250, 80, "redis-exporter :9121", "obs", "Redis metrics")
    s.box(520, 420, 250, 110, "prometheus :9090", "obs", "v3.16 · scrape every 15 s\napi · qdrant · redis-exporter")
    s.box(880, 420, 330, 110, "grafana :3000", "obs", "13.3 · provisioned as code\n2 dashboards · 13 alert rules")
    s.arrow([(400, 170), (520, 160)], "search, alias")
    s.arrow([(400, 240), (520, 300)], "Lua · GET/SET")
    s.arrow([(880, 290), (770, 300)], "INFO")
    s.arrow([(645, 420), (645, 360)], "", dashed=True)
    s.arrow([(600, 420), (330, 310)], "scrape /metrics", dashed=True, lx=430, ly=380)
    s.arrow([(700, 420), (700, 210)], "", dashed=True)
    s.arrow([(1005, 420), (1005, 330)], "", dashed=True)
    s.arrow([(770, 475), (880, 475)], "PromQL")
    s.text(640, 652, "outside the compose network", 12, color=MUTED)
    s.box(70, 670, 250, 70, "Groq", "ext", "LLM generation + judge")
    s.box(360, 670, 250, 70, "Langfuse Cloud", "obs", "tracing, prompts, evals")
    s.box(650, 670, 270, 70, "ingestion CLI (laptop venv)", "plain", "parse → chunk → GPU embed")
    s.box(960, 670, 260, 70, "GitHub", "ci", "repo · Actions · snapshot Release")
    s.arrow([(200, 310), (200, 670)], "HTTPS", lx=240, ly=600)
    s.arrow([(385, 310), (480, 670)], "HTTPS", lx=455, ly=600)
    s.arrow([(825, 670), (825, 230), (770, 190)], "upsert + alias switch", lx=825, ly=600)
    return s.save("02_deployment")


def components():
    s = Svg(1280, 800, "Component view of the api service")
    s.group(30, 60, 1220, 710, "app/ (Python 3.11 package)", "api")
    s.box(
        60,
        100,
        260,
        120,
        "app/api",
        "api",
        "main · routes · schemas\nsecurity · ratelimit\nerrors · middleware\nhealth · metrics",
    )
    s.box(60, 260, 260, 90, "app/ui", "api", "Gradio chat (HTTP client\nof the API) + feedback")
    s.box(
        380,
        100,
        300,
        120,
        "app/rag/pipeline",
        "api",
        "guardrail → cache → retrieve\n→ gate → route → LLM\none Langfuse trace / question",
    )
    s.box(
        380, 260, 300, 100, "app/rag/retrieval", "api", "RetrievalConfig · filters · gate\nskip_below_gate · reranker"
    )
    s.box(380, 400, 300, 90, "query_understanding", "api", "company + fiscal-year rules\ncontextualize(follow-ups)")
    s.box(740, 100, 230, 90, "app/rag/llm", "api", "targets · fallback\nlangfuse.openai client")
    s.box(740, 220, 230, 70, "app/rag/router", "api", "simple vs complex rules")
    s.box(740, 320, 230, 70, "app/rag/prompts", "api", "Langfuse prompt + fallback")
    s.box(740, 420, 230, 70, "embeddings", "api", "bge-base · bge-m3 · device")
    s.box(1010, 100, 210, 70, "app/rag/cache", "api", "versioned key")
    s.box(1010, 200, 210, 70, "app/rag/history", "api", "hist:{key}:{session}")
    s.box(1010, 300, 210, 70, "vectorstore", "api", "Qdrant client · breaker")
    s.box(
        60,
        560,
        260,
        160,
        "app/core",
        "plain",
        "config (pydantic-settings)\nobservability + PII mask\nsafety (injection, PII)\n"
        "metrics · pricing · logging\nredis_client · breaker",
    )
    s.box(
        380,
        560,
        300,
        160,
        "app/ingest",
        "plain",
        "financebench (HF datasets)\npdf_parse (pypdf, 4 workers)\n"
        "chunking (400 tok, 50 overlap)\npipeline (versions + alias)",
    )
    s.box(
        740,
        560,
        480,
        160,
        "evals/ · loadtest/ · scripts/",
        "ci",
        "run_experiment (budget, shards, breaker)\n"
        "run_retrieval (shards + merge) · run_router · run_safety\nlocust load test · drill probe\n"
        "snapshot / restore · lock_ci · check_secrets",
    )
    s.arrow([(320, 160), (380, 160)])
    s.arrow([(190, 260), (190, 220)], "HTTP", lx=230, ly=245)
    s.arrow([(530, 220), (530, 260)])
    s.arrow([(530, 360), (530, 400)])
    s.arrow([(680, 145), (740, 145)])
    s.arrow([(680, 190), (740, 250)])
    s.arrow([(680, 200), (740, 350)])
    s.arrow([(680, 330), (740, 450)])
    s.arrow([(680, 120), (1010, 130)])
    s.arrow([(320, 200), (1010, 230)], "", dashed=True)
    s.arrow([(680, 300), (1010, 335)])
    return s.save("03_components")


def query_flow():
    s = Svg(1240, 1160, "Request workflow: POST /v1/chat")
    x = 330
    s.box(x - 150, 60, 300, 50, "POST /v1/chat", "api")
    s.diamond(x, 160, 300, 70, "IP limit (Redis Lua)\nunder 60/min?")
    s.diamond(x, 265, 300, 70, "API key valid?\n(constant-time)")
    s.diamond(x, 370, 300, 70, "Key limit\nunder 20/min?")
    s.diamond(x, 475, 300, 70, "Injection guard\nflagged?")
    s.diamond(x, 580, 300, 70, "First turn and\ncache HIT?")
    s.box(x - 150, 650, 300, 70, "Retrieve", "api", "embed · gate probe (dense top-1)")
    s.diamond(x, 790, 300, 70, "gate score\n≥ 0.57?")
    s.box(x - 150, 860, 300, 80, "Filtered search (30) → rerank\n→ top 4 → prompt", "api", "", 13)
    s.diamond(x, 1000, 300, 70, "LLM (120b → 20b)\nanswered?")
    for y1, y2 in [
        (110, 125),
        (195, 230),
        (300, 335),
        (405, 440),
        (510, 545),
        (615, 650),
        (720, 755),
        (825, 860),
        (940, 965),
    ]:
        s.arrow([(x, y1), (x, y2)])
    s.text(x + 14, 222, "yes", 11, anchor="start", color=MUTED)
    s.text(x + 14, 327, "yes", 11, anchor="start", color=MUTED)
    s.text(x + 14, 432, "yes", 11, anchor="start", color=MUTED)
    s.text(x + 14, 537, "no", 11, anchor="start", color=MUTED)
    s.text(x + 14, 642, "no (miss / follow-up)", 11, anchor="start", color=MUTED)
    s.text(x + 14, 852, "yes", 11, anchor="start", color=MUTED)
    rx = 760
    s.box(rx, 135, 420, 50, "429 + Retry-After (ip)", "warn")
    s.box(rx, 240, 420, 50, "401 unauthorized (counted by the IP limit)", "warn")
    s.box(rx, 345, 420, 50, "429 + Retry-After (key)", "warn")
    s.box(rx, 450, 420, 50, "200 status=blocked (refusal, no cache, no LLM)", "plain")
    s.box(rx, 555, 420, 50, "200 X-Cache: HIT (~20 ms, 0 tokens)", "ok")
    s.box(rx, 765, 420, 50, '200 status=no_context ("I don\'t know", no LLM)', "plain")
    s.box(rx, 975, 420, 50, "200 ok (stored in cache unless fallback)", "ok")
    s.box(rx, 1060, 420, 60, "503 llm_error, Retry-After: 30\n(both models failed)", "warn", "", 13)
    s.box(rx, 660, 420, 60, "503 retrieval_error, Retry-After: 10\n(Qdrant breaker open)", "warn", "", 13)
    for y, lab in [(160, "no"), (265, "no"), (370, "no"), (475, "yes"), (580, "yes"), (790, "no")]:
        s.arrow([(x + 150, y), (rx, y)], lab, lx=(x + 150 + rx) / 2)
    s.arrow([(x + 150, 1000), (rx, 1000)], "yes", lx=(x + 150 + rx) / 2)
    s.arrow([(x, 1035), (x, 1090), (rx, 1090)], "no", lx=(x + rx) / 2, ly=1084)
    s.arrow([(x + 150, 685), (rx, 690)], "Qdrant down", lx=(x + 150 + rx) / 2)
    s.text(
        60,
        1145,
        "Rate-limiter Redis down: fail-open (development) serves and counts bypasses; "
        "fail-closed (production) returns 503.",
        12,
        anchor="start",
        color=MUTED,
    )
    return s.save("04_request_flow")


def ingestion_flow():
    s = Svg(1240, 420, "Ingestion workflow (laptop, GPU)")
    steps = [
        ("Download", "HF datasets: 150 Qs\n84 PDFs (checksummed)"),
        ("Parse", "pypdf, 4 workers\n12,013 pages"),
        ("Chunk", "400 tokens, 50 overlap\npage-aware: 28,560"),
        ("Embed", "bge-base fp16 GPU\n211 chunks/s"),
        ("Upsert", "new collection\nfinancebench_…_v1"),
        ("Alias switch", "docs → v1 (atomic)\nrollback = re-point"),
    ]
    w, gap, y = 170, 30, 120
    for i, (t, sub) in enumerate(steps):
        x = 30 + i * (w + gap)
        s.box(x, y, w, 110, t, "store" if i >= 4 else "api", sub, 15)
        if i:
            s.arrow([(x - gap, y + 55), (x, y + 55)])
    s.box(
        30,
        290,
        370,
        90,
        "Incremental re-run",
        "plain",
        "sha256 per PDF in data/manifest.json:\n84/84 unchanged → skipped (21 s vs 211 s)",
    )
    s.box(
        430,
        290,
        370,
        90,
        "Snapshot for CI",
        "ci",
        "scripts/qdrant_snapshot → 216 MB + sha256\n→ GitHub Release → CI restore",
    )
    s.box(
        830,
        290,
        380,
        90,
        "Experiments in parallel",
        "plain",
        "e.g. chunk headers → collection v2\nmeasured, alias untouched, not shipped",
    )
    return s.save("05_ingestion_flow")


def ci_flow():
    s = Svg(1240, 560, "CI/CD and evaluation workflow")
    s.box(30, 80, 200, 70, "git push / PR", "plain")
    s.group(270, 60, 420, 220, "ci.yml (every push and PR)", "ci")
    s.box(290, 100, 380, 45, "pre-commit: ruff, YAML/JSON, secret scan", "ci", "", 13)
    s.box(290, 155, 380, 45, "pytest (154) on CPU torch, fakeredis", "ci", "", 13)
    s.box(290, 210, 380, 45, "docker compose config · promtool", "ci", "", 13)
    s.group(730, 60, 480, 300, "eval.yml (PRs touching retrieval)", "ci")
    s.box(750, 100, 440, 60, "restore-index: Release snapshot (sha256)\n→ Qdrant service container", "store", "", 13)
    s.box(750, 175, 440, 60, "6 parallel shards: serving config on CPU\n(embed + filters + m3 rerank)", "ci", "", 13)
    s.box(
        750,
        250,
        440,
        90,
        "merge rows → gate\nctx_recall@4 ≥ 0.53 · page_recall@10 ≥ 0.66\ndoc_recall@4 ≥ 0.82",
        "ci",
        "",
        13,
    )
    s.group(270, 310, 420, 220, "llm-eval.yml (manual)", "ci")
    s.box(290, 350, 380, 45, "budget pre-flight (Langfuse usage, 24 h)", "warn", "", 13)
    s.box(290, 405, 380, 45, "run_experiment: generate + judge", "obs", "", 13)
    s.box(290, 460, 380, 45, "--fail-under / --fail-over → exit code", "ci", "", 13)
    s.box(
        750,
        400,
        440,
        110,
        "Local (laptop GPU)",
        "plain",
        "evals.run_experiment --split dev|test --label vN\nshards to fit 200K tokens/day\nresults JSON + Langfuse experiment\n→ docs/results.md",
    )
    s.arrow([(230, 115), (270, 115)])
    s.arrow([(230, 135), (730, 130)], "paths filter", lx=480, ly=300)
    s.arrow([(970, 160), (970, 175)])
    s.arrow([(970, 235), (970, 250)])
    s.arrow([(480, 395), (480, 405)])
    s.arrow([(480, 450), (480, 460)])
    return s.save("06_ci_eval_flow")


def bar_chart(name, title, rows, unit="%", width=1100, highlight=None, maxv=None, note=""):
    h = 90 + len(rows) * 46 + (40 if note else 10)
    s = Svg(width, h, title)
    label_w, x0 = 380, 400
    maxv = maxv or max(v for _, v in rows) * 1.15
    bar_w = width - x0 - 80
    for i, (lab, v) in enumerate(rows):
        y = 70 + i * 46
        kind = "ok" if lab == highlight else "api"
        s.text(x0 - 12, y + 22, lab, 13, anchor="end", weight=600 if lab == highlight else 400)
        w = bar_w * v / maxv
        s.parts.append(
            f'<rect x="{x0}" y="{y + 6}" width="{w}" height="26" rx="4" fill="{FILL[kind]}" stroke="{STROKE[kind]}"/>'
        )
        s.text(x0 + w + 8, y + 24, f"{v:g}{unit}", 13, anchor="start", weight=600)
    _ = label_w
    if note:
        s.text(24, h - 16, note, 12, anchor="start", color=MUTED)
    return s.save(name)


def load_chart():
    s = Svg(1100, 460, "Load test: throughput and latency by concurrent users (0 failures in 9,856 requests)")
    x0, y0, w, h = 110, 70, 860, 300
    s.parts.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="none" stroke="{LINE}"/>')
    users = [5, 20, 50]
    rps = [15.1, 58.9, 93.2]
    p95 = [67, 120, 770]
    p50 = [13, 18, 120]
    xs = [x0 + 90 + i * 340 for i in range(3)]
    for i, u in enumerate(users):
        bh = h * rps[i] / 110
        s.parts.append(
            f'<rect x="{xs[i] - 45}" y="{y0 + h - bh}" width="90" height="{bh}" fill="{FILL["api"]}" '
            f'stroke="{STROKE["api"]}"/>'
        )
        s.text(xs[i], y0 + h - bh - 10, f"{rps[i]} req/s", 13, weight=600)
        s.text(xs[i], y0 + h + 22, f"{u} users", 13)
    pts95 = [(xs[i] + 70, y0 + h - h * p95[i] / 850) for i in range(3)]
    pts50 = [(xs[i] + 70, y0 + h - h * p50[i] / 850) for i in range(3)]
    for pts, col, lab, vals in [(pts95, STROKE["warn"], "p95", p95), (pts50, STROKE["ok"], "p50", p50)]:
        s.parts.append(
            '<path d="'
            + " ".join(f"{'M' if i == 0 else 'L'}{x},{y}" for i, (x, y) in enumerate(pts))
            + f'" fill="none" stroke="{col}" stroke-width="2.5"/>'
        )
        for (x, y), v in zip(pts, vals, strict=True):
            s.parts.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{col}"/>')
            s.text(x + 10, y - 8, f"{lab} {v} ms", 12, anchor="start", color=col, weight=600)
    s.text(
        x0,
        y0 + h + 60,
        "Bars: requests/s (left scale 0–110). Lines: aggregate latency (0–850 ms). "
        "Past 20 users the GPU query embedding queues (embed p95 0.94 s at 50 users).",
        12,
        anchor="start",
        color=MUTED,
    )
    return s.save("09_load_test")


def timeline():
    phases = [
        ("0–1", "Foundations: repo, locks, compose, Grafana as code"),
        ("2", "FinanceBench ingestion, GPU embeddings"),
        ("3", "Eval sets, evaluators, safety eval, v0 baseline"),
        ("4", "FastAPI service, auth, errors, readiness"),
        ("5", "Filters + m3 reranker: 29.4% → 56.9%"),
        ("6", "Rule-based model router (offline −11.8% cost)"),
        ("7", "Redis: rate limits, versioned cache, history"),
        ("8", "App metrics, RAG dashboard, alerts, runbook"),
        ("9", "API container on GPU 0"),
        ("10", "Load test + failure drills, circuit breakers"),
        ("11", "GitHub Actions, snapshot-based retrieval gate"),
        ("12", "Results write-up, report"),
    ]
    s = Svg(1100, 90 + len(phases) * 40, "Delivery phases")
    for i, (p, t) in enumerate(phases):
        y = 60 + i * 40
        s.box(30, y, 90, 30, f"Phase {p}", "api", "", 12, rx=6)
        s.text(140, y + 21, t, 13, anchor="start")
    return s.save("10_phases")


# --------------------------------------------------------------------------------------------- sequences


def sequence(name, title, actors, msgs, width=1240):
    n = len(actors)
    col = (width - 220) / (n - 1) if n > 1 else 0
    xs = {a: 110 + i * col for i, a in enumerate(actors)}
    y = 120
    rows = []
    for m in msgs:
        kind = m[0]
        if kind in ("msg", "ret"):
            rows.append((kind, m, y))
            y += 40
        elif kind == "self":
            rows.append((kind, m, y))
            y += 52
        elif kind in ("note", "div"):
            rows.append((kind, m, y))
            y += 40 if kind == "note" else 36
    h = y + 50
    s = Svg(width, h, title)
    for a, x in xs.items():
        s.box(x - 75, 52, 150, 44, a, "api" if a in ("api", "pipeline") else "plain", "", 13)
        s.parts.append(f'<line x1="{x}" y1="96" x2="{x}" y2="{h - 20}" stroke="{LINE}" stroke-dasharray="4 4"/>')
    for kind, m, yy in rows:
        if kind in ("msg", "ret"):
            _, a, b, lab = m
            x1, x2 = xs[a], xs[b]
            dash = ' stroke-dasharray="6 4"' if kind == "ret" else ""
            mk = "o" if kind == "ret" else "a"
            s.parts.append(
                f'<line x1="{x1}" y1="{yy}" x2="{x2}" y2="{yy}" stroke="{INK}" stroke-width="1.4"{dash} '
                f'marker-end="url(#{mk})"/>'
            )
            s.text((x1 + x2) / 2, yy - 7, lab, 12, color="#374151")
        elif kind == "self":
            _, a, lab = m
            x = xs[a]
            s.parts.append(
                f'<path d="M{x},{yy} L{x + 40},{yy} L{x + 40},{yy + 24} L{x + 4},{yy + 24}" fill="none" '
                f'stroke="{INK}" stroke-width="1.4" marker-end="url(#a)"/>'
            )
            s.text(x + 48, yy + 16, lab, 12, anchor="start", color="#374151")
        elif kind == "note":
            _, a, b, lab = m
            x1, x2 = min(xs[a], xs[b]) - 60, max(xs[a], xs[b]) + 60
            s.parts.append(
                f'<rect x="{x1}" y="{yy - 18}" width="{x2 - x1}" height="28" rx="4" fill="{FILL["ext"]}" '
                f'stroke="{STROKE["ext"]}"/>'
            )
            s.text((x1 + x2) / 2, yy + 1, lab, 12)
        elif kind == "div":
            _, lab = m
            s.parts.append(
                f'<line x1="20" y1="{yy - 4}" x2="{width - 20}" y2="{yy - 4}" stroke="{STROKE["obs"]}" '
                'stroke-dasharray="8 5"/>'
            )
            s.label_bg(110, yy + 2, lab, 12)
    return s.save(name)


def sequences():
    A = ["client", "api", "Redis", "pipeline", "Qdrant", "Groq", "Langfuse"]
    out = [
        sequence(
            "20_seq_chat_miss",
            "SSD 1: first-turn question, cache miss (happy path)",
            A,
            [
                ("msg", "client", "api", "POST /v1/chat {question, session_id}"),
                ("msg", "api", "Redis", "EVALSHA sliding window rl:ip:*"),
                ("ret", "Redis", "api", "allowed (remaining)"),
                ("self", "api", "verify X-API-Key (constant time)"),
                ("msg", "api", "Redis", "EVALSHA rl:key:<fingerprint>"),
                ("msg", "api", "Redis", "LRANGE hist:<key>:<session>"),
                ("ret", "Redis", "api", "[] (first turn)"),
                ("msg", "api", "pipeline", "answer(question, use_cache=True)"),
                ("self", "pipeline", "guardrail: not flagged"),
                ("msg", "pipeline", "Redis", "GET cache:answer:<sha256(q, corpus, prompt v, config)>"),
                ("ret", "Redis", "pipeline", "nil (MISS)"),
                ("self", "pipeline", "embed query (bge-base, GPU)"),
                ("msg", "pipeline", "Qdrant", "gate probe: dense top-1, no filter"),
                ("ret", "Qdrant", "pipeline", "score 0.71 ≥ 0.57"),
                ("msg", "pipeline", "Qdrant", "search 30, filter company + fiscal_year"),
                ("ret", "Qdrant", "pipeline", "30 candidates"),
                ("self", "pipeline", "rerank bge-m3 → top 4, build prompt"),
                ("msg", "pipeline", "Groq", "chat.completions gpt-oss-120b"),
                ("ret", "Groq", "pipeline", "answer + usage (tokens)"),
                ("msg", "pipeline", "Redis", "SETEX cache:answer:… 24 h"),
                ("msg", "pipeline", "Langfuse", "trace + spans + scores (async, PII masked)"),
                ("ret", "pipeline", "api", "RagResult(ok)"),
                ("msg", "api", "Redis", "RPUSH + LTRIM + EXPIRE hist:…"),
                ("ret", "api", "client", "200 {answer, sources, trace_url} X-Cache: MISS"),
            ],
        )
    ]
    out.append(
        sequence(
            "21_seq_cache_hit",
            "SSD 2: repeated question served from the response cache",
            A,
            [
                ("msg", "client", "api", "POST /v1/chat (same question, new session)"),
                ("note", "api", "Redis", "IP limit, auth, key limit as in SSD 1"),
                ("msg", "api", "pipeline", "answer(use_cache=True)"),
                ("msg", "pipeline", "Redis", "GET cache:answer:<same key>"),
                ("ret", "Redis", "pipeline", "{answer, sources, model, source_trace_id}"),
                ("msg", "pipeline", "Langfuse", "trace: cache-lookup hit, score cache_hit=1"),
                ("ret", "pipeline", "api", "RagResult(cache_hit=True)"),
                ("ret", "api", "client", "200 X-Cache: HIT (~20 ms, 0 LLM tokens)"),
                ("note", "client", "Groq", "No embedding, no Qdrant call, no LLM call"),
            ],
        )
    )
    out.append(
        sequence(
            "22_seq_llm_failover",
            "SSD 3: primary LLM fails → fallback → (both fail) 503",
            A,
            [
                ("msg", "client", "api", "POST /v1/chat"),
                ("msg", "api", "pipeline", "answer()"),
                ("note", "pipeline", "Qdrant", "retrieval as in SSD 1"),
                ("msg", "pipeline", "Groq", "gpt-oss-120b"),
                ("ret", "Groq", "pipeline", "429 tokens per day / timeout"),
                ("self", "pipeline", "llm_requests_total{outcome=error}"),
                ("msg", "pipeline", "Groq", "fallback gpt-oss-20b"),
                ("div", "alt: fallback succeeds"),
                ("ret", "Groq", "pipeline", "answer"),
                ("self", "pipeline", "llm_fallbacks_total++, span WARNING, NOT cached"),
                ("ret", "api", "client", "200 ok (model = gpt-oss-20b)"),
                ("div", "alt: fallback fails too"),
                ("ret", "Groq", "pipeline", "error"),
                ("ret", "pipeline", "api", "RagResult(status=llm_error)"),
                ("ret", "api", "client", "503 + Retry-After: 30"),
                ("note", "api", "Langfuse", "alerts: 'every LLM unavailable', 'fallback > 20%'"),
            ],
        )
    )
    out.append(
        sequence(
            "23_seq_qdrant_down",
            "SSD 4: Qdrant outage with the circuit breaker",
            A,
            [
                ("msg", "client", "api", "POST /v1/chat (uncached)"),
                ("msg", "api", "pipeline", "answer()"),
                ("msg", "pipeline", "Qdrant", "gate probe"),
                ("ret", "Qdrant", "pipeline", "DNS failure after ~4 s (first call only)"),
                ("self", "pipeline", "breaker.trip(qdrant), start probe thread"),
                ("ret", "api", "client", "503 retrieval_error, Retry-After: 10"),
                ("div", "while the breaker is open"),
                ("msg", "client", "api", "POST /v1/chat (cached question)"),
                ("msg", "pipeline", "Redis", "GET cache (corpus version kept from warm-up)"),
                ("ret", "api", "client", "200 HIT in 11–19 ms"),
                ("msg", "client", "api", "POST /v1/chat (uncached)"),
                ("self", "pipeline", "breaker.check() → instant DependencyUnavailable"),
                ("ret", "api", "client", "503 in ~10 ms (no network I/O)"),
                ("div", "recovery"),
                ("self", "Qdrant", "probe thread: get_collections() every 1 s"),
                ("note", "api", "Qdrant", "first successful probe closes the breaker (0.6 s after restart)"),
            ],
        )
    )
    out.append(
        sequence(
            "24_seq_feedback",
            "SSD 5: user feedback attached to the trace",
            ["user", "Gradio UI", "api", "Langfuse"],
            [
                ("msg", "user", "Gradio UI", "👍 / 👎 on an answer"),
                ("msg", "Gradio UI", "api", "POST /v1/feedback {trace_id, value, comment}"),
                ("self", "api", "auth + IP limit"),
                ("msg", "api", "Langfuse", "create_score(user_feedback, trace_id)"),
                ("ret", "api", "Gradio UI", "204"),
                ("note", "api", "Langfuse", "Scores filter traces: bad answers → dataset items"),
            ],
            width=1000,
        )
    )
    out.append(
        sequence(
            "25_seq_reindex",
            "SSD 6: zero-downtime re-index with an alias switch",
            ["operator", "ingest CLI", "GPU", "Qdrant", "api"],
            [
                ("msg", "operator", "ingest CLI", "python -m app.ingest.pipeline (new version)"),
                ("self", "ingest CLI", "parse + chunk changed PDFs (sha256)"),
                ("msg", "ingest CLI", "GPU", "embed batches (fp16)"),
                ("msg", "ingest CLI", "Qdrant", "create financebench_…_v2 + payload indexes"),
                ("msg", "ingest CLI", "Qdrant", "upsert points (deterministic uuid5 ids)"),
                ("note", "Qdrant", "api", "api keeps serving alias docs → v1 meanwhile"),
                ("msg", "ingest CLI", "Qdrant", "update_aliases [delete docs, create docs → v2] (atomic)"),
                ("msg", "api", "Qdrant", "next requests resolve docs → v2"),
                ("self", "api", "cache key includes the collection → old answers never served"),
                ("note", "operator", "Qdrant", "rollback = point the alias back to v1"),
            ],
            width=1100,
        )
    )
    out.append(
        sequence(
            "26_seq_ci_gate",
            "SSD 7: pull request → retrieval gate",
            ["developer", "GitHub", "shard job ×6", "Qdrant svc", "gate job"],
            [
                ("msg", "developer", "GitHub", "open PR touching app/rag/**"),
                ("msg", "GitHub", "shard job ×6", "start 6 matrix jobs"),
                ("msg", "shard job ×6", "GitHub", "download snapshot Release (cached by sha256)"),
                ("msg", "shard job ×6", "Qdrant svc", "upload snapshot, alias docs"),
                ("self", "shard job ×6", "retrieve every 6th dev question (CPU)"),
                ("msg", "shard job ×6", "GitHub", "upload rows artifact"),
                ("msg", "GitHub", "gate job", "all shards done"),
                ("self", "gate job", "merge rows → metrics → --fail-under"),
                ("ret", "gate job", "GitHub", "pass / fail + job summary table"),
                ("ret", "GitHub", "developer", "check status on the PR"),
            ],
            width=1100,
        )
    )
    out.append(
        sequence(
            "27_seq_eval_run",
            "SSD 8: offline evaluation run (laptop)",
            ["engineer", "run_experiment", "Langfuse", "pipeline", "Groq"],
            [
                ("msg", "engineer", "run_experiment", "--split dev --label v1"),
                ("msg", "run_experiment", "Langfuse", "tokens used in last 24 h (budget)"),
                ("self", "run_experiment", "refuse (exit 3) if the run does not fit"),
                ("msg", "run_experiment", "Langfuse", "fetch dataset financebench-dev (61 items)"),
                ("msg", "run_experiment", "pipeline", "answer(q) per item, fallback OFF, cache OFF"),
                ("msg", "pipeline", "Groq", "generate (gpt-oss-120b)"),
                ("msg", "run_experiment", "Groq", "judge correctness + faithfulness (qwen3.8-27b)"),
                ("self", "run_experiment", "3 consecutive LLM errors → circuit breaker"),
                ("msg", "run_experiment", "Langfuse", "experiment run + item scores"),
                ("ret", "run_experiment", "engineer", "results JSON (or *_INVALID.json, exit 2)"),
            ],
            width=1100,
        )
    )
    return out


def main():
    names = [context(), containers(), components(), query_flow(), ingestion_flow(), ci_flow()]
    names.append(
        bar_chart(
            "07_retrieval_results",
            "Retrieval experiments: gold page in the LLM's context (dev, 51 questions)",
            [
                ("v0 dense (bge-base)", 29.4),
                ("+ company filter", 33.3),
                ("+ company + fiscal-year filter", 49.0),
                ("hybrid dense + BM25", 25.5),
                ("hybrid + filters", 37.2),
                ("filters + bge-reranker-base", 41.2),
                ("hybrid + filters + reranker-base", 41.2),
                ("hybrid + filters + bge-m3", 54.9),
                ("dense + filters + bge-m3 (shipped)", 56.9),
                ("+ chunk headers (rejected)", 54.9),
            ],
            highlight="dense + filters + bge-m3 (shipped)",
            maxv=70,
            note="Gold page = the evidence page FinanceBench labels for the question. Top 4 chunks reach the LLM.",
        )
    )
    names.append(
        bar_chart(
            "08_latency_wins",
            "Latency improvements (milliseconds, lower is better)",
            [
                ("cache MISS (retrieval + LLM)", 2335),
                ("cache HIT", 20),
                ("off-topic before gate skip", 630),
                ("off-topic after gate skip", 88),
                ("Qdrant down: request before fix", 8121),
                ("Qdrant down: uncached after fix", 10),
                ("Redis down: /ready before fix", 4029),
                ("Redis down: /ready after fix", 24),
            ],
            unit=" ms",
            maxv=9500,
        )
    )
    names += [load_chart(), timeline()]
    names += sequences()
    print("\n".join(names))


if __name__ == "__main__":
    main()
