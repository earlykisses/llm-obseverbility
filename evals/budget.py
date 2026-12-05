"""Groq daily token budget: tokens used in the last 24 h (from Langfuse traces) vs what a run will need.

Free plan: 200K tokens/day per model. A full test run is ~190K tokens on the generator, so without this check
a run can exhaust the quota halfway and produce a half-broken baseline. Usage comes from Langfuse, i.e. only
calls made by this app, over a rolling 24 h window; Groq's own window may differ slightly, so keep a margin.
"""

from collections import defaultdict
from datetime import UTC, datetime, timedelta

from app.core.config import get_settings
from app.core.observability import init_langfuse

# Measured on the v0 runs (docs/results.md): tokens per call, cached tokens excluded.
AVG_ANSWER_TOKENS = 1_750
AVG_JUDGE_TOKENS = 2_750  # re-measured 2026-12-06: 104,458 tokens / 38 judge calls (evals/rejudge.py)
JUDGED_FRACTION = 0.5  # the judge only runs on answered, answerable items (v0 dev: 17 of 51)
SAFETY_MARGIN = 0.9  # plan against 90% of the cap


def used_last_24h() -> dict[str, int]:
    lf = init_langfuse()
    since = datetime.now(UTC) - timedelta(hours=24)
    used: dict[str, int] = defaultdict(int)
    cursor = None
    for _ in range(100):
        resp = lf.api.observations.get_many(
            type="GENERATION", from_start_time=since, limit=100, cursor=cursor, fields="core,basic,usage,model"
        )
        for o in resp.data:
            row = o.dict(by_alias=True)
            usage = row.get("usageDetails") or {}
            if row.get("model"):
                used[row["model"]] += usage.get("total", 0) - usage.get("input_cached_tokens", 0)
        cursor = getattr(getattr(resp, "meta", None), "cursor", None)
        if not cursor:
            break
    return dict(used)


def estimate(n_items: int, n_answerable: int, judge: bool, simple_items: int = 0) -> dict[str, int]:
    """simple_items: questions the router sends to ROUTER_SIMPLE_MODEL, which draws on its own daily pool."""
    s = get_settings()
    need = {s.generator_model: (n_items - simple_items) * AVG_ANSWER_TOKENS}
    if simple_items:
        need[s.router_simple_model] = need.get(s.router_simple_model, 0) + simple_items * AVG_ANSWER_TOKENS
    if judge:
        need[s.judge_model] = need.get(s.judge_model, 0) + int(n_answerable * JUDGED_FRACTION * AVG_JUDGE_TOKENS)
    return need


def check(n_items: int, n_answerable: int, judge: bool, simple_items: int = 0) -> list[str]:
    """Print the budget table; return a list of problems (empty = OK to run)."""
    cap = int(get_settings().groq_daily_token_cap * SAFETY_MARGIN)
    used = used_last_24h()
    problems = []
    print(f"{'model':24} {'used 24h':>10} {'this run':>10} {'total':>10} {'budget':>10}")
    for model, need in estimate(n_items, n_answerable, judge, simple_items).items():
        total = used.get(model, 0) + need
        print(f"{model:24} {used.get(model, 0):>10,} {need:>10,} {total:>10,} {cap:>10,}")
        if total > cap:
            problems.append(f"{model}: needs ~{need:,} tokens but only ~{max(cap - used.get(model, 0), 0):,} are left")
    return problems
