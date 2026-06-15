"""
Cost model: self-hosted (Modal A10G) vs Claude API, for the flag risk-assessment workload.

The honest comparison the design review demanded: self-host looks cheap ONLY at high GPU
utilization. We report $/Mtok at the benchmark's concurrency levels, then model FlagShark's
real shape — a once-a-day batched scan from cold — where idle + cold-start dominate, and find
the crossover request volume where self-host overtakes Claude.

Reads the measured peak throughput from results/raw/bench-prefix-on-*.json. Pure stdlib.

Run:  python -m cost.compare
"""

from __future__ import annotations

import glob
import json
import os

# --- Prices & measured constants (VERIFY against current published pricing) --------------
A10G_USD_PER_HR = 1.10  # Modal A10G on-demand — update to current
COLD_START_S = 110.0  # measured in Step 2 (GPU alloc + 14 GiB load + torch.compile)
IDLE_TAIL_S = 300.0  # scaledown_window: warm time you pay after the last request

# Claude API, per 1M tokens — Haiku-class assumed for cheap triage. UPDATE to current prices.
CLAUDE_IN_PER_MTOK = 1.00
CLAUDE_OUT_PER_MTOK = 5.00

# Workload shape: ~450-token static rubric + ~150-token flag/diff in; short JSON verdict out.
AVG_INPUT_TOK = 600
AVG_OUTPUT_TOK = 100


def _load_peak_tok_s() -> tuple[float, list[dict]]:
    files = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "results", "raw", "bench-prefix-on-*.json")))
    if not files:
        raise SystemExit("No prefix-on benchmark found. Run `python -m bench.run prefix-on` first.")
    data = json.loads(open(files[-1]).read())
    levels = data["levels"]
    peak = max(lv["out_tokens_per_s"] for lv in levels)
    return peak, levels


def _selfhost_usd_per_mtok_output(tok_s: float) -> float:
    """$/1M output tokens IF the GPU runs saturated at this throughput."""
    return (A10G_USD_PER_HR / (tok_s * 3600.0)) * 1e6


def _claude_usd_per_flag() -> float:
    return (AVG_INPUT_TOK * CLAUDE_IN_PER_MTOK + AVG_OUTPUT_TOK * CLAUDE_OUT_PER_MTOK) / 1e6


def _selfhost_usd_per_day(n_flags: int, peak_tok_s: float) -> float:
    """One batched scan/day from cold: cold start + decode time + idle tail, all billed."""
    processing_s = n_flags * AVG_OUTPUT_TOK / peak_tok_s
    gpu_s = COLD_START_S + processing_s + IDLE_TAIL_S
    return gpu_s * A10G_USD_PER_HR / 3600.0


def main() -> None:
    peak, levels = _load_peak_tok_s()
    claude_per_flag = _claude_usd_per_flag()
    claude_per_mtok_out = CLAUDE_OUT_PER_MTOK  # for an output-token reference point

    print(f"Self-host: Modal A10G @ ${A10G_USD_PER_HR}/hr | cold {COLD_START_S:.0f}s | idle tail {IDLE_TAIL_S:.0f}s")
    print(f"Claude:    ${CLAUDE_IN_PER_MTOK}/Mtok in, ${CLAUDE_OUT_PER_MTOK}/Mtok out")
    print(f"Workload:  ~{AVG_INPUT_TOK} in / ~{AVG_OUTPUT_TOK} out tokens per flag\n")

    print("=== Self-host $/Mtok(output) at full utilization, by benchmark concurrency ===")
    for lv in levels:
        tag = "  <- saturated" if lv["out_tokens_per_s"] == peak else ""
        print(f"  c={lv['concurrency']:<3} {lv['out_tokens_per_s']:>6.1f} tok/s   ${_selfhost_usd_per_mtok_output(lv['out_tokens_per_s']):>7.2f} / Mtok{tag}")
    print(f"\n  Claude (output) reference:            ${claude_per_mtok_out:>7.2f} / Mtok")
    print("  => At saturation self-host is far cheaper PER TOKEN. The catch is utilization:\n")

    print("=== Realistic FlagShark shape: one batched scan/day, from cold ===")
    print(f"  {'flags/day':>10} | {'self-host $/day':>15} | {'Claude $/day':>13} | cheaper")
    print("  " + "-" * 60)
    for n in (10, 100, 1000, 10000, 100000):
        sh = _selfhost_usd_per_day(n, peak)
        cl = n * claude_per_flag
        print(f"  {n:>10} | {sh:>15.4f} | {cl:>13.4f} | {'self-host' if sh < cl else 'Claude'}")

    # Crossover: claude(N) == selfhost(N)
    fixed = (COLD_START_S + IDLE_TAIL_S) * A10G_USD_PER_HR / 3600.0
    sh_marg = (AVG_OUTPUT_TOK / peak) * A10G_USD_PER_HR / 3600.0
    cl_marg = claude_per_flag
    if cl_marg > sh_marg:
        crossover = fixed / (cl_marg - sh_marg)
        print(f"\n  Crossover ≈ {crossover:,.0f} flags/day (one cold scan/day).")
        print("  Below it Claude wins (no fixed cost); above it self-host's cheap tokens win.")
    else:
        print("\n  Self-host marginal cost exceeds Claude's — self-host never wins at this config.")

    print("\n  Honest read: FlagShark pre-launch is ~0 flags/day → Claude is overwhelmingly")
    print("  cheaper AND zero-ops. Self-host only pays off at sustained high volume or with a")
    print("  keep-warm/always-on fleet that amortizes the fixed cost — exactly the regime the")
    print("  Inference team operates in, and the opposite of a pre-launch SaaS.")


if __name__ == "__main__":
    main()
