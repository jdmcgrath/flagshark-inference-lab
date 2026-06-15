"""
Run the labeled cases through the live vLLM endpoint with the REAL prompt and show
predicted-vs-truth. This is a correctness sanity check (does the sharper prompt fix the
"safe" miss from the smoke test?), not the rigorous benchmark — Step 4 does latency/throughput.

Run from the repo root (module form, so the package imports resolve):
  source .venv/bin/activate.fish
  python -m workload.run_one            # all cases
  python -m workload.run_one 1 5 10     # just those (1-based) cases
"""

from __future__ import annotations

import sys
import time

from openai import OpenAI

import config

from .dataset import CASES, counts
from .prompt import build_messages, parse_verdict

client = OpenAI(base_url=config.vllm_openai_base_url(), api_key=config.VLLM_API_KEY)


def classify(case) -> tuple[dict, float]:
    start = time.perf_counter()
    resp = client.chat.completions.create(
        model=config.MODEL_NAME,
        messages=build_messages(case),
        max_tokens=256,
        temperature=0.0,
    )
    elapsed = time.perf_counter() - start
    return parse_verdict(resp.choices[0].message.content or ""), elapsed


def main() -> None:
    args = [int(a) for a in sys.argv[1:]] if len(sys.argv) > 1 else None
    cases = [CASES[i - 1] for i in args] if args else CASES

    print(f"Dataset: {counts()}  |  running {len(cases)} case(s)\n")
    print(f"{'flag':24} {'truth':6} {'pred':6} {'conf':5} {'ok':3} {'lat':>6}  reasons")
    print("-" * 100)

    correct = 0
    for case in cases:
        verdict, elapsed = classify(case)
        ok = verdict["risk"] == case.label
        correct += ok
        reason = verdict["reasons"][0] if verdict["reasons"] else ""
        print(
            f"{case.name:24} {case.label:6} {verdict['risk']:6} "
            f"{verdict['confidence']:<5.2f} {'✓' if ok else '✗':3} {elapsed:5.2f}s  {reason[:48]}"
        )

    n = len(cases)
    print("-" * 100)
    print(f"accuracy: {correct}/{n} = {correct / n:.0%}   (this is the gap the router/eval address)")


if __name__ == "__main__":
    main()
