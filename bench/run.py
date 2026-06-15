"""
Run the serving benchmark: sweep concurrency, collect latency/throughput + prefix-cache hit
rate, save raw JSON, print a summary.

Run from repo root, with the server up, AFTER putting its URL in .env:
  python -m bench.run prefix-on       # label this run (matches your server's cache setting)

To get the A/B: run once against a prefix-caching-ON server, then set ENABLE_PREFIX_CACHING =
False in modal_app.py, restart `modal serve`, and run again with label `prefix-off`. Then
`python -m bench.plot`.

The label is yours to keep honest — it must match how the server is actually configured.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np

import config

from . import metrics
from .loadgen import run_level, warmup

CONCURRENCY = [1, 4, 8, 16, 32]  # all < max_inputs(64) → stays on one container (see metrics.py)
REQUESTS_PER_LEVEL = 32

RAW_DIR = Path(__file__).parent.parent / "results" / "raw"


def _pct(values: list[float], p: float) -> float:
    return float(np.percentile(values, p)) if values else float("nan")


async def main(label: str) -> None:
    print(f"Benchmark label={label}  model={config.MODEL_NAME}")
    print("Warming up (excludes cold start)...")
    await warmup()

    levels = []
    for c in CONCURRENCY:
        before = await metrics.scrape()
        results, wall = await run_level(REQUESTS_PER_LEVEL, c)
        after = await metrics.scrape()

        ok = [r for r in results if r.ok]
        ttfts = [r.ttft for r in ok if r.ttft is not None]
        e2es = [r.e2e for r in ok]
        out_tokens = sum(r.out_tokens for r in ok)

        level = {
            "concurrency": c,
            "requests": REQUESTS_PER_LEVEL,
            "ok": len(ok),
            "wall_s": round(wall, 3),
            "req_per_s": round(len(ok) / wall, 2) if wall else 0,
            "out_tokens_per_s": round(out_tokens / wall, 1) if wall else 0,
            "ttft_p50": round(_pct(ttfts, 50), 3),
            "ttft_p99": round(_pct(ttfts, 99), 3),
            "e2e_p50": round(_pct(e2es, 50), 3),
            "e2e_p99": round(_pct(e2es, 99), 3),
            "prefix_hit_rate": metrics.prefix_hit_rate(before, after),
        }
        levels.append(level)
        hr = level["prefix_hit_rate"]
        hr_s = f"{hr:.0%}" if hr is not None else "n/a"
        print(
            f"  c={c:<3} ok={level['ok']}/{c and REQUESTS_PER_LEVEL}  "
            f"{level['req_per_s']:>5} req/s  {level['out_tokens_per_s']:>6} tok/s  "
            f"TTFT p50={level['ttft_p50']:.2f}s p99={level['ttft_p99']:.2f}s  "
            f"e2e p50={level['e2e_p50']:.2f}s  cache={hr_s}"
        )

    payload = {
        "label": label,
        "model": config.MODEL_NAME,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "concurrency_sweep": CONCURRENCY,
        "requests_per_level": REQUESTS_PER_LEVEL,
        "levels": levels,
    }
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = RAW_DIR / f"bench-{label}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out}")
    print("Run the OTHER config (prefix-on/off), then: python -m bench.plot")


if __name__ == "__main__":
    label = sys.argv[1] if len(sys.argv) > 1 else "default"
    asyncio.run(main(label))
