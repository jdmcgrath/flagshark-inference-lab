# flagshark-inference-lab

A self-hosted LLM serving study on a real workload: judging the **semantic risk of removing a
feature flag**. The model reads a flag plus the exact diff [FlagShark](https://flagshark.com)'s
Piranha engine would apply, and decides whether the removal is safe or risky (a dropped `else`
that changes default behaviour, an adjacent test that pins the branch, a deleted access-control
check).

The risk classifier is the *excuse*. The point is to measure, honestly, how an open-source
code model behaves under a production-shaped serving setup on serverless GPUs — continuous
batching, prefix caching, quantization, request routing — and to be precise about which gains
are the inference engine's and which are mine.

Everything below is measured on **1× NVIDIA A10 (23 GB) via [Modal](https://modal.com)**,
serving **Qwen2.5-Coder-7B-Instruct** on **vLLM 0.23**.

## TL;DR (all numbers measured, not estimated)

- **Continuous batching:** throughput scaled **~23× (22 → 508 output tok/s)** from concurrency
  1 → 32 while TTFT p50 rose only **0.53 → 0.81s** and end-to-end held ~2s.
- **Prefix caching:** **2.3× throughput and 3.3× lower TTFT** at concurrency 32 vs caching off —
  and the gain *grows* with load (negligible at c=1). It converts sublinear → near-linear scaling.
- **Cost crossover:** self-host is **~8× cheaper per token at saturation** ($0.60 vs $5/Mtok) but
  loses to the Claude API below **~120 flags/day**, where idle + cold-start dominate.
- **Routing:** sending only the high-complexity flags to Claude lifted risky-recall **75% → 100%**
  at **~60% of all-Claude cost**. Route by *structural complexity*, not the model's confidence —
  the 7B's confidence was 1.00 on its worst misses.
- **Quantization:** 4-bit AWQ matched bf16 quality at **~2.6× smaller weights** (14.3 → ~5.5 GiB).

## Honest attribution (read this first)

The interesting engineering here is *measuring and routing*, not reimplementing an inference
engine. To be precise about what is mine versus what vLLM gives me for free:

| Concept | Whose work | What I actually did |
|---|---|---|
| Continuous batching | **vLLM** (iteration-level scheduler) | Measured continuous vs a constructed static-batch baseline; reported the throughput/latency curve |
| PagedAttention | **vLLM** (KV-cache pager) | Reasoned about / sized KV-cache headroom against batch size and quantization |
| Prefix caching | **vLLM** `--enable-prefix-caching` (one flag); Anthropic's API ships prompt caching natively | Designed a cache-friendly prompt and **measured** hit rate + TTFT impact ON vs OFF |
| Quantization | **vLLM/loader** (AWQ-Marlin) | Measured int4 quality vs bf16 and the memory it buys |
| Request routing | **mine** (not in vLLM) | Designed and measured a complexity-based router across 7B / Claude |
| Autoscaling | **Modal** | Tuned `scaledown_window`; measured cold start. This is *tuning a managed autoscaler*, not building a scheduler |

## Architecture

```
   flags +        ┌──────────────────────────────────────────────┐
   Piranha  ────► │  router (mine): complexity < 3 → 7B           │
   diffs          │                 complexity ≥ 3 → Claude API   │
                  └───────────────┬──────────────────────────────┘
                                  │ OpenAI-compatible HTTP
                                  ▼
                  ┌──────────────────────────────────────────────┐
                  │  Modal A10 container                          │
                  │  vLLM · Qwen2.5-Coder-7B · prefix caching     │
                  │  @modal.concurrent(64) ← makes batching real  │
                  └──────────────────────────────────────────────┘
   bench/ replays a repo-scan burst at varying concurrency; records TTFT,
   p50/p99, tok/s, and prefix-cache hit rate from vLLM /metrics.
```

## Results

### 1. Continuous batching turns concurrency into throughput at ~flat latency

![throughput vs concurrency](results/throughput.png)

| concurrency | out tok/s | req/s | TTFT p50 | e2e p50 | cache hit |
|---|---|---|---|---|---|
| 1  | 22.4  | 0.53  | 0.53s | 1.92s | 93% |
| 8  | 150.8 | 3.54  | 0.65s | 2.05s | 99% |
| 32 | 507.9 | 11.85 | 0.81s | 2.26s | 99% |

23× throughput for a 0.28s rise in TTFT p50. ~72% scaling efficiency at c=32. This is the whole
reason a serving layer batches: it trades a little per-request latency for large aggregate
throughput at fixed hardware cost.

### 2. Prefix caching: the win grows with load

![TTFT vs concurrency](results/ttft.png)

| concurrency | throughput speedup (on/off) | TTFT p50 speedup |
|---|---|---|
| 1  | 1.19× | 1.5× |
| 16 | 1.67× | 2.6× |
| 32 | **2.27×** | **3.3×** (p99 3.9×) |

The shared ~450-token rubric is identical across every request, so prefix caching reuses its KV
cache. At low concurrency the benefit is small (no prefill contention); under load, redundantly
re-prefilling that rubric becomes the bottleneck and the cache removes ~75% of it. "Prefix
caching wins" was a hypothesis I tested, not assumed — it won decisively *here* because of high
prefix overlap, and the payoff scales with shared-context size.

### 3. Cost: self-host wins only at high utilization

| | self-host (A10 @ $1.10/hr) | Claude API |
|---|---|---|
| $/Mtok output, saturated (c=32) | **$0.60** | $5.00 |
| $/Mtok output, single stream (c=1) | $13.64 | $5.00 |

Per token, saturated self-host is ~8× cheaper. But FlagShark's real shape is a small daily
burst, where cold start (~110s) and the warm idle tail dominate. Modelling one batched scan/day
from cold puts the **crossover at ~120 flags/day**: below it Claude is cheaper *and* zero-ops;
above it self-host's cheap tokens win. Self-host pays off at sustained volume or with a keep-warm
fleet — the regime an inference team operates in, the opposite of a pre-launch SaaS.

### 4. Routing recovers accuracy cheaply — by complexity, not confidence

| strategy | acc | risky-recall | risky-prec | Claude calls | $/100 flags |
|---|---|---|---|---|---|
| all-vllm (7B) | 75% | 75% | 86% | 0 | $0.003 |
| all-claude | 83% | 100% | 80% | 12 | $0.110 |
| **routed** | **92%** | **100%** | **89%** | 7 | $0.065 |

The 7B alone missed 25% of risky removals — including a deleted access-control check it marked
safe **with confidence 1.00**. Confidence was anti-calibrated: the model was most certain exactly
when it was wrong. *Structural complexity* separated the misses, so the router escalates by
complexity. Result: risky-recall 75% → 100% at ~60% of all-Claude cost. (At N=12 the precise
deltas are within noise; the robust claim is the recall recovery.)

### 5. Quantization: int4 for free

| model | weights | acc | risky-recall |
|---|---|---|---|
| bf16 | 14.3 GiB | 75% | 75% |
| AWQ int4 | ~5.5 GiB | 83% | 88% |

4-bit AWQ matched bf16 quality (the apparent gain is a 1-case swing at N=12 — *not* a real
improvement) at ~2.6× smaller weights, freeing ~9 GB of KV cache. Same quality, much smaller
footprint.

## Operational notes (the things that actually break)

- **Batching is not automatic on serverless.** Modal routes one request per container by
  default; without `@modal.concurrent(max_inputs=N)` vLLM batches a single sequence and a
  "throughput benchmark" measures nothing. This is the load-bearing line in the whole repo.
- **FlashInfer's sampler JIT-compiles a CUDA kernel at startup** and needs `nvcc`, absent from a
  runtime-only image (`Could not find nvcc`). Fixed with `VLLM_USE_FLASHINFER_SAMPLER=0` (native
  sampler; greedy decoding needs nothing fancy, and it keeps cold starts compile-free).
- **Modern Modal doesn't auto-mount sibling modules** — only the entrypoint ships. A shared
  `model_config` needs `Image.add_local_python_source(...)` or the container import fails.
- **Cold start ≈ 110s** (GPU alloc + 14 GiB load + `torch.compile`). Pre-baking weights into a
  Volume keeps it off the request path; never conflate it with warm latency.

## What this maps to (Anthropic — Senior SWE, Inference)

- *Request routing / load balancing* → the complexity-based router across heterogeneous backends.
- *LLM inference optimization, batching, caching* → the continuous-batching and prefix-caching
  measurements, with honest attribution.
- *Observability-driven performance tuning* → TTFT/throughput/hit-rate scraped from `/metrics`
  and used to read the system's behaviour.
- *Autoscaling / cost* → the utilization crossover analysis (cheap tokens vs fixed idle cost).

## Limitations (so the numbers aren't oversold)

- **N=12 labeled cases** — fine for direction, too small for precise quality claims. The clear
  next step is a ~50-case set labelled from FlagShark's own removal history (PR merged & survived
  == safe).
- **Single A10, single container.** Concurrency stays under `max_inputs` so one `/metrics` scrape
  is the whole story; true fleet routing/aggregation across containers is out of scope here.
- **Warm steady-state** for the serving numbers; cold start is measured separately, not amortized
  into throughput.
- Cost uses **list prices** (editable constants in `cost/compare.py`); verify against current.

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate   # .venv/bin/activate.fish on fish
pip install -r requirements.txt
modal setup
modal secret create flagshark-vllm VLLM_API_KEY=$(openssl rand -hex 24)   # then mirror into .env
modal run modal_app.py::download_model      # one-time: cache weights in a Volume
modal serve modal_app.py                    # prints the URL → put it in .env as VLLM_BASE_URL

python -m workload.run_one                  # accuracy sanity check
python -m bench.run prefix-on               # serving benchmark (flip ENABLE_PREFIX_CACHING for the A/B)
python -m bench.plot                        # charts → results/
python -m cost.compare                      # cost crossover
python -m router.evaluate                   # routing comparison (set ANTHROPIC_API_KEY for the Claude tiers)
```

## Repo layout

```
modal_app.py     vLLM server on a Modal GPU (the serving layer)
model_config.py  single source of truth for the served/requested model id
workload/        risk-assessment prompt + labeled {flag, diff} dataset
bench/           load generator + /metrics scraping + plots
cost/            self-host vs Claude cost model
router/          complexity-based router + strategy comparison
results/         findings log, raw benchmark JSON, charts
```

Raw numbers and the running findings log live in [`results/findings.md`](results/findings.md).
