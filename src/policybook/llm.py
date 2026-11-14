"""A small client for any OpenAI-compatible chat-completions endpoint.

Every model call goes through LLM_BASE_URL (the reviewer points it at their metering gateway), and
every call returns its own token counts and cost, so nothing is estimated after the fact.
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field

import httpx

from policybook.prices import cost_usd, price_for

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}
REASONING_EFFORTS = ("none", "low", "medium", "high", "xhigh")


def _is_out_of_credit(r: httpx.Response) -> bool:
    """A 429 can mean 'slow down' (retry) or 'no credit left' (don't). OpenAI marks the second
    with error code insufficient_quota."""
    if r.status_code != 429:
        return False
    try:
        err = (r.json() or {}).get("error") or {}
    except ValueError:
        return False
    return err.get("type") == "insufficient_quota" or err.get("code") in {"insufficient_quota", "credit_balance_exhausted"}


class LLMError(RuntimeError):
    """The call failed after all retries, or the provider rejected the request."""


@dataclass
class LLMResult:
    content: str
    model: str  # the snapshot the provider says it served
    input_tokens: int
    output_tokens: int  # includes reasoning tokens
    reasoning_tokens: int
    cost_usd: float
    latency_ms: float
    attempts: int
    finish_reason: str | None = None
    raw_usage: dict = field(default_factory=dict)


class LLMClient:
    def __init__(
        self,
        model: str,
        reasoning_effort: str | None = None,
        max_output_tokens: int = 2000,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 60.0,
        max_attempts: int = 4,
        transport: httpx.BaseTransport | None = None,  # tests inject a fake transport
    ) -> None:
        price_for(model)  # fail fast on an unpriced model
        if reasoning_effort is not None and reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"reasoning_effort must be one of {REASONING_EFFORTS} or None")
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_output_tokens = max_output_tokens
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        key = api_key or os.environ.get("LLM_API_KEY")
        if not key:
            raise LLMError("LLM_API_KEY is not set (put it in .env)")
        self.max_attempts = max_attempts
        self._http = httpx.Client(
            timeout=httpx.Timeout(timeout_s, connect=10.0),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            transport=transport,
        )

    def complete(self, messages: list[dict], response_schema: dict | None = None) -> LLMResult:
        body: dict = {
            "model": self.model,
            "messages": messages,
            # No `temperature`: current reasoning models reject it. `max_completion_tokens` caps
            # visible output AND reasoning tokens together.
            "max_completion_tokens": self.max_output_tokens,
        }
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort
        if response_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "strict": True, "schema": response_schema},
            }

        start = time.perf_counter()
        last_error = ""
        for attempt in range(1, self.max_attempts + 1):
            try:
                r = self._http.post(f"{self.base_url}/chat/completions", json=body)
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last_error = f"{type(e).__name__}: {e}"
            else:
                if r.status_code == 200:
                    return self._parse(r.json(), start, attempt)
                last_error = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code not in RETRYABLE_STATUS or _is_out_of_credit(r):
                    raise LLMError(last_error)  # these won't fix themselves on retry
            if attempt < self.max_attempts:
                time.sleep(min(2 ** attempt, 20) + random.uniform(0, 1))  # backoff with jitter
        raise LLMError(f"failed after {self.max_attempts} attempts: {last_error}")

    def _parse(self, data: dict, start: float, attempts: int) -> LLMResult:
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))
        details = usage.get("completion_tokens_details") or {}
        choice = (data.get("choices") or [{}])[0]
        return LLMResult(
            content=(choice.get("message") or {}).get("content") or "",
            model=data.get("model", self.model),
            input_tokens=in_tok,
            output_tokens=out_tok,
            reasoning_tokens=int(details.get("reasoning_tokens", 0) or 0),
            cost_usd=cost_usd(self.model, in_tok, out_tok),
            latency_ms=(time.perf_counter() - start) * 1000,
            attempts=attempts,
            finish_reason=choice.get("finish_reason"),
            raw_usage=usage,
        )

    def close(self) -> None:
        self._http.close()
