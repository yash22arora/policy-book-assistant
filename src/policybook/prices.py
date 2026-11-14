"""List prices for the exact model snapshots we use, in USD per 1M uncached text tokens.

Rules this follows (MODELS.md): only exact dated snapshots, each with a public price source and the
date it was read. No prefix matching and no default price: an unknown model is an error, so a
run can never be costed with a guessed number. Cache discounts are never credited.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    input_per_m: float
    output_per_m: float
    source: str
    retrieved: str  # YYYY-MM-DD


PRICES: dict[str, Price] = {
    "gpt-5.4-mini-2026-03-17": Price(
        0.75, 4.50, "https://developers.openai.com/api/docs/models/gpt-5.4-mini", "2026-11-14"
    ),
    "gpt-5.4-nano-2026-03-17": Price(
        0.20, 1.25, "https://developers.openai.com/api/docs/models/gpt-5.4-nano", "2026-11-14"
    ),
    # Fixed reference roles, at the rates pinned in MODELS.md (verified 2026-09-06).
    "gpt-5-mini-2025-08-07": Price(
        0.25, 2.00, "https://developers.openai.com/api/docs/models/gpt-5-mini", "2026-09-06"
    ),
    "gpt-4.1-mini-2025-04-14": Price(
        0.40, 1.60, "https://developers.openai.com/api/docs/models/gpt-4.1-mini", "2026-09-06"
    ),
}


def price_for(model: str) -> Price:
    try:
        return PRICES[model]
    except KeyError:
        raise KeyError(
            f"no verified price for {model!r}. Add it to prices.py with its public source "
            "and retrieval date; aliases and guessed prices are not allowed."
        ) from None


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Output tokens include reasoning tokens: they are billed as output."""
    p = price_for(model)
    return input_tokens * p.input_per_m / 1e6 + output_tokens * p.output_per_m / 1e6
