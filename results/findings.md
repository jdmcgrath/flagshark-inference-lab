# Findings log

Accumulated as each step runs, so the Step 8 writeup is grounded in real numbers.
Hardware: 1× NVIDIA A10 (23 GB) on Modal. Model: Qwen2.5-Coder-7B-Instruct (bf16).
vLLM 0.23.0, FlashAttention-2, native sampler (FlashInfer sampler disabled — see below).

## Step 2 — serving

- Cold start (GPU alloc + 14.3 GiB weight load from Modal Volume + torch.compile ~25s +
  CUDA-graph capture): **~107s** to first token on the very first request.
- Operational gotcha worth a paragraph: vLLM 0.23.0 defaults to FlashInfer for top-k/top-p
  sampling; FlashInfer 0.4.x JIT-compiles a kernel at startup and needs `nvcc`, absent from
  the runtime-only `debian_slim` image → `Could not find nvcc`. Fix: `VLLM_USE_FLASHINFER_SAMPLER=0`
  (native sampler; we decode greedily so no quality cost, and it keeps cold starts compile-free).

## Step 3 — workload accuracy (warm, temperature=0)

Seed set: 12 cases, 4 safe / 8 risky. Warm latency **~1.5–2.2s** per request.

- **Accuracy 9/12 = 75%.** But the set is risk-skewed and the prompt is risk-averse, so accuracy
  alone is misleading (always-"risky" scores 8/12 = 67%). Per-case is what matters.
- **Confidence is anti-calibrated on the costly errors.** Both false-negatives
  (`strict_validation`, `allow_beta_users` — a dropped access-control check) came at
  **confidence 1.00**. → A confidence-threshold router would NOT catch them.
- **Complexity separates the misses.** Confident false-negatives were complexity 3–4; the
  correctly-classified safe cases were complexity 1–2. → Route by structural complexity, not
  self-reported confidence. (Drives Step 6.)
- Error asymmetry: a false-negative ships a regression; a false-positive only sends a safe
  removal to human review. Optimize recall on "risky". (Drives Step 7's precision/recall.)

## Step 6 — complexity-based router

Threshold: complexity >= 3 -> Claude (7/12 cases escalate). Claude tier = claude-haiku-4-5.

| strategy | acc | risky-recall | risky-prec | claude calls | $/100 flags |
|---|---|---|---|---|---|
| all-vllm   | 75% | 75%  | 86% | 0  | $0.003 |
| all-claude | 83% | 100% | 80% | 12 | $0.110 |
| **routed** | **92%** | **100%** | **89%** | 7 | **$0.065** |

- **Headline: routing the high-complexity flags to Claude lifts risky-recall 75% -> 100% at
  ~60% of all-Claude cost.** It escalates exactly the cases the 7B was confidently wrong on.
- Routing by complexity (not the model's self-reported confidence) was correct — confidence
  was anti-calibrated (Step 3).
- **Caveat: N=12, so precise deltas (e.g. routed 92% > all-claude 83%) are within noise** (one
  flip = 8 pts). Robust claim = the directional recall recovery. Step 7 expands N.

## Step 7 — quantization: AWQ int4 vs bf16

Same 12-case eval, all-vllm row, served via vLLM `awq_marlin` on the A10.

| model | weights | acc | risky-recall | risky-prec |
|---|---|---|---|---|
| bf16  | 14.3 GiB | 75% | 75% | 86% |
| AWQ int4 | ~5.5 GiB | 83% | 88% | 88% |

- **Finding: 4-bit AWQ matched bf16 quality at ~2.6× smaller weights** (frees ~9 GB for KV
  cache → bigger batches / longer context). The apparent +8pt accuracy is **within noise at
  N=12** (a 1-case swing); do NOT claim quantization improved quality. The robust claim is
  *no degradation*, much smaller footprint.
- Devex gotcha logged: modern Modal doesn't auto-mount sibling modules; `model_config` had to
  be added with `Image.add_local_python_source(...)` or the container import fails.
- Repo default kept at bf16 so the Step 4/5 throughput+cost numbers (measured on bf16) stay
  consistent; AWQ is one flip in model_config.py.

## Step 5 — cost: self-host vs Claude API

Modal A10G $1.10/hr, cold 110s, idle tail 300s. Claude (Haiku-class assumed) $1/$5 per Mtok.
Workload ~600 in / ~100 out tokens per flag. Peak self-host throughput 507.9 tok/s (c=32).

- Saturated self-host: **$0.60/Mtok output** vs Claude **$5/Mtok** → ~8× cheaper *per token*.
- But utilization is everything: at c=1 self-host is $13.64/Mtok (worse than Claude).
- Realistic shape (one cold batched scan/day): **crossover ≈ 120 flags/day.** Below it Claude
  wins (no fixed cost); above it self-host's cheap tokens win.
- Honest read: pre-launch FlagShark (~0 flags/day) → Claude is overwhelmingly cheaper and
  zero-ops. Self-host pays off only at sustained volume / keep-warm fleet — the Inference
  team's regime, the opposite of a pre-launch SaaS. (Prices are editable constants; verify.)

## Step 4 — serving benchmark

Sweep: concurrency [1,4,8,16,32] × 32 requests, warm (cold start excluded). Prompt ≈ 450-token
static SYSTEM + ~150-token per-flag user content.

### prefix-caching ON
| concurrency | out tok/s | req/s | TTFT p50 | TTFT p99 | e2e p50 | cache hit |
|---|---|---|---|---|---|---|
| 1  | 22.4  | 0.53  | 0.53s | 0.70s | 1.92s | 93% |
| 4  | 80.3  | 1.89  | 0.59s | 0.89s | 2.00s | 99% |
| 8  | 150.8 | 3.54  | 0.65s | 0.89s | 2.05s | 99% |
| 16 | 268.7 | 6.29  | 0.71s | 0.86s | 2.19s | 99% |
| 32 | 507.9 | 11.85 | 0.81s | 1.02s | 2.26s | 99% |

- **Headline: ~23× throughput (22→508 tok/s) from c=1→32 while TTFT p50 rose only 0.53→0.81s
  and e2e held ~2s.** Continuous batching trading a little per-request latency for large
  aggregate throughput at fixed cost. ~72% scaling efficiency (508/22 vs 32×).
- Prefix-cache hit rate 93%→99%: the static rubric is reused as designed.

### prefix-caching OFF
| concurrency | out tok/s | req/s | TTFT p50 | TTFT p99 | e2e p50 |
|---|---|---|---|---|---|
| 1  | 18.8  | 0.45 | 0.82s | 1.14s | 2.28s |
| 4  | 66.9  | 1.56 | 0.85s | 1.16s | 2.48s |
| 8  | 114.8 | 2.69 | 0.98s | 1.77s | 2.89s |
| 16 | 160.7 | 3.76 | 1.87s | 2.37s | 3.75s |
| 32 | 223.5 | 5.26 | 2.68s | 3.95s | 5.32s |

### prefix caching ON vs OFF — the effect grows with concurrency
| concurrency | throughput speedup | TTFT p50 speedup |
|---|---|---|
| 1  | 1.19× | 1.5× |
| 8  | 1.31× | 1.5× |
| 16 | 1.67× | 2.6× |
| 32 | **2.27×** | **3.3×** (p99: 3.9×) |

- **Finding: prefix caching converts sublinear → near-linear throughput scaling.** At low
  concurrency the benefit is small (no prefill contention); under load, re-prefilling the
  shared ~450-token rubric becomes the bottleneck and the cache removes ~75% of it.
- Charts: results/throughput.png, results/ttft.png.
- Methodological note (matches the design review): "prefix caching wins" was a hypothesis, not
  a given. It won decisively *here* because of high prefix overlap under concurrency; the
  payoff scales with shared-context size and load.
