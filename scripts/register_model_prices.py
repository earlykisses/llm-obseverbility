"""Register Groq model prices in Langfuse so every generation gets a USD cost.

  python -m scripts.register_model_prices          # create/update (idempotent: fixed ids, upsert)
  python -m scripts.register_model_prices --list   # show custom model definitions in the project

Langfuse prices a generation at ingestion time, so only NEW traces get costs after you run this;
older traces keep showing no cost.

Prices: USD per 1M tokens, from https://console.groq.com/docs/models (checked 2026-11-28).
Re-check that page when you change models or Groq changes prices, then re-run this script.
"""

import argparse
import re

from langfuse.api.commons.types.model_usage_unit import ModelUsageUnit
from langfuse.api.commons.types.pricing_tier_input import PricingTierInput

from app.core.observability import init_langfuse
from app.core.pricing import CACHED_INPUT_FACTOR, GROQ_PRICES  # one price table for Langfuse and Prometheus


def definition_id(model: str) -> str:
    return "groq-" + re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")


def register() -> None:
    api = init_langfuse().api
    for model, (in_per_m, out_per_m) in GROQ_PRICES.items():
        per_token_in, per_token_out = in_per_m / 1_000_000, out_per_m / 1_000_000
        api.models.upsert(
            definition_id(model),
            model_name=model,
            match_pattern=f"(?i)^{re.escape(model)}$",
            unit=ModelUsageUnit.TOKENS,
            pricing_tiers=[
                PricingTierInput(
                    name="Standard",
                    is_default=True,
                    priority=0,
                    conditions=[],
                    # Langfuse multiplies each usage key by its price. Reasoning models report
                    # thinking tokens separately from `output`; Groq bills them as output tokens.
                    # Groq also reports prompt-cache hits separately and bills them at 50% of input.
                    prices={
                        "input": per_token_in,
                        "input_cached_tokens": per_token_in * CACHED_INPUT_FACTOR,
                        "output": per_token_out,
                        "output_reasoning_tokens": per_token_out,
                    },
                )
            ],
        )
        print(f"registered {model:40} ${in_per_m}/1M in, ${out_per_m}/1M out")


def list_custom() -> None:
    api, page = init_langfuse().api, 1
    while True:
        resp = api.models.list(page=page, limit=100)
        for m in resp.data:
            d = m.dict(by_alias=True)
            if not d.get("isLangfuseManaged"):
                tier = (d.get("pricingTiers") or [{}])[0]
                print(
                    d.get("id"),
                    d.get("modelName"),
                    {k: f"${v * 1e6:g}/1M" for k, v in (tier.get("prices") or {}).items()},
                )
        if page >= resp.meta.total_pages:
            break
        page += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    list_custom() if args.list else register()
