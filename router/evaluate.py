"""
Compare three serving strategies on the labeled set:
  1. all-vllm   — cheap 7B handles everything
  2. all-claude — Claude handles everything (accurate, pricier)
  3. routed     — complexity < threshold → 7B, else → Claude

The thesis: routing recovers most of Claude's accuracy/recall while only paying for Claude on
the hard minority. We report accuracy, recall on "risky" (the costly class to miss), precision
on "risky", Claude-call count, and $ per 100 flags.

Run from repo root, server up:
  python -m router.evaluate
Set ANTHROPIC_API_KEY in .env to enable the Claude + routed strategies; without it you still
get all-vllm plus the routing plan and projected costs.
"""

from __future__ import annotations

from openai import OpenAI

import config

from workload.dataset import CASES
from .route import COMPLEXITY_THRESHOLD, classify_claude, classify_vllm, route

# Per-flag cost (from the Step 5 cost model; edit there and mirror here if prices change).
CLAUDE_USD_PER_FLAG = (600 * 1.00 + 100 * 5.00) / 1e6  # ~$0.0011
VLLM_USD_PER_FLAG = 1.10 / (11.85 * 3600)  # A10G $/hr ÷ peak req/s ≈ $0.000026


def _metrics(preds: list[str]) -> dict:
    tp = fp = fn = tn = 0
    for pred, case in zip(preds, CASES):
        truth_risky = case.label == "risky"
        pred_risky = pred == "risky"
        if truth_risky and pred_risky:
            tp += 1
        elif truth_risky and not pred_risky:
            fn += 1  # missed a risky removal — the costly error
        elif not truth_risky and pred_risky:
            fp += 1
        else:
            tn += 1
    n = len(CASES)
    return {
        "acc": (tp + tn) / n,
        "risky_recall": tp / (tp + fn) if (tp + fn) else float("nan"),
        "risky_prec": tp / (tp + fp) if (tp + fp) else float("nan"),
    }


def main() -> None:
    have_claude = bool(config.ANTHROPIC_API_KEY)
    oai = OpenAI(base_url=config.vllm_openai_base_url(), api_key=config.VLLM_API_KEY)
    anthropic_client = None
    if have_claude:
        from anthropic import Anthropic

        anthropic_client = Anthropic(api_key=config.ANTHROPIC_API_KEY)

    # Memoize per (backend, case) so routed reuses calls already made.
    cache: dict[tuple[str, str], str] = {}

    def classify(backend: str, case) -> str:
        key = (backend, case.name)
        if key in cache:
            return cache[key]
        if backend == "vllm":
            verdict = classify_vllm(oai, case)
        else:
            verdict = classify_claude(anthropic_client, case)
        cache[key] = verdict["risk"]
        return verdict["risk"]

    print(f"Routing threshold: complexity >= {COMPLEXITY_THRESHOLD} -> Claude\n")

    # Routing plan (always available)
    escalated = [c.name for c in CASES if route(c) == "claude"]
    print(f"Routing plan: {len(escalated)}/{len(CASES)} escalate to Claude: {escalated}\n")

    rows = []

    # 1. all-vllm
    vllm_preds = [classify("vllm", c) for c in CASES]
    m = _metrics(vllm_preds)
    rows.append(("all-vllm", m, len(CASES) * VLLM_USD_PER_FLAG, 0))

    if have_claude:
        # 2. all-claude
        claude_preds = [classify("claude", c) for c in CASES]
        m = _metrics(claude_preds)
        rows.append(("all-claude", m, len(CASES) * CLAUDE_USD_PER_FLAG, len(CASES)))

        # 3. routed
        routed_preds = [classify(route(c), c) for c in CASES]
        n_claude = sum(1 for c in CASES if route(c) == "claude")
        cost = n_claude * CLAUDE_USD_PER_FLAG + (len(CASES) - n_claude) * VLLM_USD_PER_FLAG
        m = _metrics(routed_preds)
        rows.append(("routed", m, cost, n_claude))

    print(f"{'strategy':12} {'acc':>5} {'risky-recall':>13} {'risky-prec':>11} {'claude':>7} {'$/100 flags':>12}")
    print("-" * 64)
    for name, m, cost, n_claude in rows:
        per100 = cost / len(CASES) * 100
        print(
            f"{name:12} {m['acc']:>5.0%} {m['risky_recall']:>13.0%} {m['risky_prec']:>11.0%} "
            f"{n_claude:>7} {per100:>11.3f}$"
        )

    if not have_claude:
        proj = sum(1 for c in CASES if route(c) == "claude") * CLAUDE_USD_PER_FLAG + sum(
            1 for c in CASES if route(c) == "vllm"
        ) * VLLM_USD_PER_FLAG
        print(
            f"\n(Set ANTHROPIC_API_KEY to measure Claude + routed. Projected routed cost: "
            f"${proj / len(CASES) * 100:.3f}/100 flags vs ${len(CASES) * CLAUDE_USD_PER_FLAG / len(CASES) * 100:.3f} all-Claude.)"
        )


if __name__ == "__main__":
    main()
