"""Model calls with token accounting (copied from plant-compaction): Claude for the agent and the main judge; Gemini as the second judge.

Structured outputs go through one helper per provider so every judge sees the
same system prompt, user message and schema.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from typing import TypeVar

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

AGENT_MODEL = "claude-sonnet-5-5"  # the paper used DeepSeek-V4.1-Flash
SMALL_AGENT_MODEL = "claude-haiku-5-5"  # the paper's small-model point was Qwen3-30B-A3B
JUDGE_MODEL = "claude-opus-5-5"
GEMINI_JUDGE_MODEL = "gemini-3.8-flash"  # a second provider, as in plant-debate

# $ per million tokens. Claude: (input, output, cache read, cache write). Gemini: (input, output incl. thinking).
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "gemini-3.8-flash": (0.75, 3.75, 0.0, 0.0),  # promotional; doubles 2027-01-01
}

T = TypeVar("T", bound=BaseModel)


class RefusedError(RuntimeError):
    pass


class Usage:
    def __init__(self):
        self.lock = threading.Lock()
        self.tokens: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])

    def add(self, model: str, i: int, o: int, cr: int = 0, cw: int = 0) -> None:
        with self.lock:
            t = self.tokens[model]
            t[0] += i
            t[1] += o
            t[2] += cr
            t[3] += cw

    def add_claude(self, r, batch: bool = False) -> None:
        u = r.usage
        # Batch requests cost half: book them at half the tokens, so cost() stays one formula.
        k = 0.5 if batch else 1.0
        self.add(
            r.model,
            round(k * (u.input_tokens or 0)),
            round(k * (u.output_tokens or 0)),
            round(k * (getattr(u, "cache_read_input_tokens", 0) or 0)),
            round(k * (getattr(u, "cache_creation_input_tokens", 0) or 0)),
        )

    def cost(self) -> float:
        total = 0.0
        for model, (i, o, cr, cw) in self.tokens.items():
            pi, po, pcr, pcw = PRICES.get(model, (0, 0, 0, 0))
            total += (i * pi + o * po + cr * pcr + cw * pcw) / 1e6
        return total

    def line(self) -> str:
        parts = [f"{m}: {i + cr + cw:,} in / {o:,} out" for m, (i, o, cr, cw) in self.tokens.items()]
        return "; ".join(parts) + f"; about ${self.cost():.2f}"


_local = threading.local()


def claude() -> anthropic.Anthropic:
    if not hasattr(_local, "claude"):
        _local.claude = anthropic.Anthropic(timeout=300.0, max_retries=5)
    return _local.claude


def gemini():
    """A Gemini client with a timeout and retries (plant-debate: without them a stalled call hung a batch)."""
    if not hasattr(_local, "gemini"):
        from google import genai
        from google.genai import types

        _local.gemini = genai.Client(
            http_options=types.HttpOptions(timeout=180_000, retry_options=types.HttpRetryOptions(attempts=5))
        )
    return _local.gemini


def text_of(r) -> str:
    if r.stop_reason == "refusal":
        raise RefusedError(str(r.stop_details))
    return "".join(b.text for b in r.content if b.type == "text").strip()


def complete(model: str, system: str, user: str, usage: Usage, max_tokens: int = 8000, effort: str = "medium") -> str:
    r = claude().messages.create(
        model=model,
        max_tokens=max_tokens,
        output_config={"effort": effort},
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    usage.add_claude(r)
    return text_of(r)


def parse_claude(model: str, system: str, user: str, schema: type[T], usage: Usage, effort: str = "medium") -> T:
    r = claude().messages.parse(
        model=model,
        max_tokens=8000,
        output_config={"effort": effort},
        system=system,
        messages=[{"role": "user", "content": user}],
        output_format=schema,
    )
    usage.add_claude(r)
    if r.stop_reason == "refusal":
        raise RefusedError(str(r.stop_details))
    return r.parsed_output


def parse_gemini(model: str, system: str, user: str, schema: type[T], usage: Usage) -> T:
    from google.genai import types

    r = gemini().models.generate_content(
        model=model,
        contents=user,
        config=types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=schema,
        ),
    )
    m = r.usage_metadata
    usage.add(
        model,
        m.prompt_token_count or 0,
        (m.candidates_token_count or 0) + (getattr(m, "thoughts_token_count", 0) or 0),
    )
    if r.parsed is None:
        return schema.model_validate_json(r.text)
    return r.parsed


def batch_claude(model: str, items: list[tuple[str, str, str]], schema: type[T], usage: Usage,
                 effort: str = "medium", poll: float = 30.0) -> dict[str, T | Exception]:
    """Message Batches at half price: items are (custom_id, system, user). Same request as parse_claude."""
    import pydantic
    from anthropic.lib._parse._transform import transformed_json_schema  # what messages.parse uses

    fmt = {"type": "json_schema", "schema": transformed_json_schema(pydantic.TypeAdapter(schema))}
    reqs = [
        {"custom_id": cid, "params": {
            "model": model, "max_tokens": 8000, "system": system,
            "output_config": {"effort": effort, "format": fmt},
            "messages": [{"role": "user", "content": user}],
        }}
        for cid, system, user in items
    ]
    b = claude().messages.batches.create(requests=reqs)
    print(f"batch {b.id}: {len(reqs)} requests")
    while b.processing_status != "ended":
        time.sleep(poll)
        b = claude().messages.batches.retrieve(b.id)
        c = b.request_counts
        print(f"  {b.processing_status}: {c.succeeded} ok, {c.errored} errored, {c.processing} processing", flush=True)
    out: dict[str, T | Exception] = {}
    for res in claude().messages.batches.results(b.id):
        if res.result.type != "succeeded":
            out[res.custom_id] = RuntimeError(f"{res.result.type}: {getattr(res.result, 'error', '')}")
            continue
        m = res.result.message
        usage.add_claude(m, batch=True)
        if m.stop_reason == "refusal":
            out[res.custom_id] = RefusedError(str(getattr(m, "stop_details", "")))
            continue
        text = "".join(blk.text for blk in m.content if blk.type == "text")
        try:
            out[res.custom_id] = schema.model_validate_json(text)
        except Exception as e:
            out[res.custom_id] = e
    return out


def judge(which: str, system: str, user: str, schema: type[T], usage: Usage) -> T:
    """which: 'opus' or 'gemini'. Identical prompt and schema for both."""
    if which == "opus":
        return parse_claude(JUDGE_MODEL, system, user, schema, usage)
    if which == "gemini":
        return parse_gemini(GEMINI_JUDGE_MODEL, system, user, schema, usage)
    raise ValueError(which)


def approx_tokens(text: str) -> int:
    """Budgets use 4 characters a token, the same rule for every policy. Real API counts are logged separately."""
    return (len(text) + 3) // 4
