"""
Async load generator.

Fires `n` requests at a target `concurrency` (at most `concurrency` in flight at once, via a
semaphore) and records, per request:
  - TTFT  (time to first streamed token) — the latency a user feels
  - e2e   (total wall time for the request)
  - out_tokens (exact, from the streamed usage chunk)

We replay the labeled dataset by cycling through it, which is realistic for FlagShark: a repo
scan produces a burst of flags that all share the same static SYSTEM prompt — exactly the
prefix overlap a prefix cache is supposed to exploit.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

from openai import AsyncOpenAI

import config

from workload.dataset import CASES
from workload.prompt import build_messages


@dataclass
class RequestResult:
    ok: bool
    ttft: float | None
    e2e: float
    out_tokens: int


async def _one(client: AsyncOpenAI, case, sem: asyncio.Semaphore) -> RequestResult:
    async with sem:
        start = time.perf_counter()
        ttft: float | None = None
        out_tokens = 0
        try:
            stream = await client.chat.completions.create(
                model=config.MODEL_NAME,
                messages=build_messages(case),
                max_tokens=256,
                temperature=0.0,
                stream=True,
                stream_options={"include_usage": True},  # exact token count in final chunk
            )
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    if ttft is None:
                        ttft = time.perf_counter() - start
                if chunk.usage:  # final usage chunk
                    out_tokens = chunk.usage.completion_tokens
            return RequestResult(True, ttft, time.perf_counter() - start, out_tokens)
        except Exception:
            return RequestResult(False, None, time.perf_counter() - start, 0)


async def run_level(n: int, concurrency: int) -> tuple[list[RequestResult], float]:
    """Run `n` requests at `concurrency`. Returns (results, wall_seconds)."""
    sem = asyncio.Semaphore(concurrency)
    async with AsyncOpenAI(base_url=config.vllm_openai_base_url(), api_key=config.VLLM_API_KEY) as client:
        cases = [CASES[i % len(CASES)] for i in range(n)]
        wall_start = time.perf_counter()
        results = await asyncio.gather(*(_one(client, c, sem) for c in cases))
        wall = time.perf_counter() - wall_start
    return results, wall


async def warmup(requests: int = 3) -> None:
    """A few sequential requests so the server is warm (and any cold start is excluded)."""
    await run_level(n=requests, concurrency=1)
