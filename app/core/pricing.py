"""Groq list prices: one source of truth for Langfuse model definitions (scripts/register_model_prices.py) and the
live cost metric (llm_cost_usd_total). USD per 1M tokens from https://console.groq.com/docs/models (2026-11-28).
"""

# model id (as sent to the API) -> (input $/1M, output $/1M)
GROQ_PRICES: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "qwen/qwen3.8-27b": (0.80, 4.00),  # Groq "preview" model
    "meta-llama/llama-prompt-guard-2-86m": (0.04, 0.04),
}
# https://console.groq.com/docs/prompt-caching: "50% discount for cached input tokens"
CACHED_INPUT_FACTOR = 0.5


def cost_usd(model: str, input_tokens: int, cached_tokens: int, output_tokens: int) -> float:
    """input_tokens excludes cached ones; output_tokens includes reasoning (billed as output). 0 if unknown model."""
    if model not in GROQ_PRICES:
        return 0.0
    price_in, price_out = GROQ_PRICES[model]
    return (input_tokens * price_in + cached_tokens * price_in * CACHED_INPUT_FACTOR + output_tokens * price_out) / 1e6
