"""
Scrape vLLM's Prometheus /metrics endpoint.

The prefix-cache hit rate is NOT a per-request field you can read off a completion — it's a
server-side counter. We snapshot the counters before and after a benchmark level and diff
them, which gives the hit rate *for that level's traffic only*.

Metric names have shifted across vLLM versions (vllm:prefix_cache_hits_total vs
vllm:gpu_prefix_cache_hits_total, etc.), so we match by substring rather than hard-coding —
that's the robust way to read Prometheus across versions.

NOTE: with @modal.concurrent(max_inputs=64), all our benchmark concurrency levels (<= 32)
stay on ONE container, so a single /metrics scrape reflects the whole run. If you pushed
concurrency past max_inputs, Modal would spread load across containers and you'd have to
aggregate /metrics from each — a real distributed-systems wrinkle, called out in the writeup.
"""

from __future__ import annotations

import re

import httpx

import config

_LINE = re.compile(r"^([a-zA-Z_:][\w:]*)(\{[^}]*\})?\s+([0-9eE.+-]+)$")


def parse_prom(text: str) -> dict[str, float]:
    """Flatten Prometheus text into name -> summed value (summed across label sets)."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m:
            continue
        name, _labels, value = m.groups()
        try:
            out[name] = out.get(name, 0.0) + float(value)
        except ValueError:
            continue
    return out


def _sum_matching(metrics: dict[str, float], substr: str) -> float:
    return sum(v for k, v in metrics.items() if substr in k)


async def scrape() -> dict[str, float]:
    """GET /metrics and parse. Returns {} on any failure (metrics are best-effort)."""
    url = f"{config.VLLM_BASE_URL}/metrics"
    headers = {"Authorization": f"Bearer {config.VLLM_API_KEY}"}
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()
            return parse_prom(resp.text)
    except Exception:
        return {}


def prefix_hit_rate(before: dict[str, float], after: dict[str, float]) -> float | None:
    """Hit rate for the traffic *between* two snapshots, or None if counters are absent."""
    hits = _sum_matching(after, "prefix_cache_hits") - _sum_matching(before, "prefix_cache_hits")
    queries = _sum_matching(after, "prefix_cache_queries") - _sum_matching(
        before, "prefix_cache_queries"
    )
    if queries <= 0:
        return None
    return hits / queries
