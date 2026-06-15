"""
The router: decide which backend handles a flag, and the two backend clients.

Routing policy is COMPLEXITY-based, not confidence-based — a direct consequence of the Step 3
finding that the 7B's self-reported confidence was 1.00 on its worst misses. Structural
complexity (how tangled the diff is) separated the cases the small model got wrong; its own
confidence did not. So: cheap small model for simple removals, escalate the tangled ones to
Claude.

Backends:
  - "vllm"   : the self-hosted Qwen2.5-Coder-7B (cheap, fast, fine on simple cases)
  - "claude" : the Claude API (accurate, costs more) — the deliberate ground-truth/fallback tier
"""

from __future__ import annotations

import config

from workload.prompt import build_messages, parse_verdict, system_and_user

# Escalate flags at or above this structural complexity to Claude. Step 3 showed the 7B's
# confident false-negatives were complexity 3-4; its correct calls were 1-2.
COMPLEXITY_THRESHOLD = 3

CLAUDE_MODEL = "claude-haiku-4-5"  # cheap tier; matches the cost model's $/Mtok assumption


def route(case) -> str:
    """Return the backend that should handle this case."""
    return "claude" if case.complexity >= COMPLEXITY_THRESHOLD else "vllm"


def classify_vllm(client, case) -> dict:
    resp = client.chat.completions.create(
        model=config.MODEL_NAME,
        messages=build_messages(case),
        max_tokens=256,
        temperature=0.0,
    )
    return parse_verdict(resp.choices[0].message.content or "")


def classify_claude(client, case) -> dict:
    system, user = system_and_user(case)
    msg = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=256,
        temperature=0.0,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    text = msg.content[0].text if msg.content else ""
    return parse_verdict(text)
