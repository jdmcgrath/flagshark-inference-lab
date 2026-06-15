"""
The risk-assessment prompt.

Design choice that matters for the whole project: the SYSTEM block is a long, *static* rubric
and it goes FIRST. Every request shares it byte-for-byte, so its tokens are a common prefix —
which is exactly what vLLM's prefix cache can reuse (Step 4 tests whether that actually helps
TTFT here). The variable per-flag content (name, diff) goes LAST, in the user turn, so it
never pollutes the shared prefix.

It also fixes the toy smoke-test prompt: that one let the 7B hand-wave "safe". This one forces
it through an explicit risk checklist and defaults to RISKY under uncertainty.
"""

from __future__ import annotations

import json
import re

from .dataset import FlagCase

# --- STATIC PREFIX (identical across every request → prefix-cacheable) -------------------
SYSTEM = """You are FlagShark's flag-removal risk reviewer.

FlagShark removes dead feature-flag branches with an AST tool (Piranha). You are given a flag
and the EXACT diff Piranha will apply. Decide whether applying that diff is SAFE or RISKY.

RISKY = the removal could change runtime behaviour, break a build or test, or drop logic that
still matters. Work through this checklist, in order:

1. Behaviour change. Does the diff delete an `else`/alternate/implicit-else path, so code that
   used to run for some users no longer runs? Deleting a branch is RISKY unless the removed
   branch is provably dead (flag fully rolled out AND both branches were equivalent).
2. Side effects. Does the removed code do I/O, logging, metrics, cleanup, mutation, access
   control, or error handling that is not preserved elsewhere?
3. Test coupling. Does the diff touch a path an adjacent test references or asserts on?
4. Surface breakage. Does it leave an unused import/variable/param that a strict build or
   linter would reject, or change a signature/return type?
5. Rewrite correctness. For a removal we keep the "flag on" path; dropping the "off" path is
   only safe if no user is still on the off-variant.

When the two branches are identical, or the flag is a pure additive feature with no alternate
path, it is SAFE. When unsure, choose RISKY.

Output ONLY minified JSON on one line, no prose, no markdown fence:
{"risk":"safe"|"risky","confidence":0.0-1.0,"reasons":["short specific phrase citing the code"]}
Give 1-3 reasons."""


def build_messages(case: FlagCase) -> list[dict[str, str]]:
    """[system (static), user (variable)] — variable content last on purpose."""
    user = (
        f"Flag: {case.name}  (language: {case.language}, provider: {case.provider})\n"
        f"File: {case.file_path}:{case.line_number}\n\n"
        f"Diff Piranha will apply:\n{case.diff}"
    )
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
    ]


def system_and_user(case: FlagCase) -> tuple[str, str]:
    """Same content as build_messages, split for APIs that take system separately (Claude)."""
    msgs = build_messages(case)
    return msgs[0]["content"], msgs[1]["content"]


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_verdict(text: str) -> dict:
    """
    Tolerant parser: the model may wrap JSON in a ```json fence or add stray prose despite the
    instructions. Pull the first {...} blob and parse it. Returns a normalized dict; on failure
    returns risk='error' so callers can count parse failures instead of crashing.
    """
    match = _JSON_RE.search(text)
    if not match:
        return {"risk": "error", "confidence": 0.0, "reasons": ["no JSON found"], "raw": text}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"risk": "error", "confidence": 0.0, "reasons": ["bad JSON"], "raw": text}

    risk = str(data.get("risk", "error")).lower().strip()
    if risk not in ("safe", "risky"):
        risk = "error"
    try:
        confidence = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    reasons = data.get("reasons", [])
    if not isinstance(reasons, list):
        reasons = [str(reasons)]
    return {"risk": risk, "confidence": confidence, "reasons": reasons}
