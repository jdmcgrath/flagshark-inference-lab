# flagshark-inference-lab

A self-hosted LLM serving experiment built on a real workload: assessing the **semantic
risk of removing a feature flag** from source code. The model reads a flag plus the exact
diff [FlagShark](https://flagshark.com)'s Piranha engine would apply, and judges whether the
removal is safe or risky (changed default-path behaviour, an adjacent test that references
the branch, a dropped side effect).

The point of this repo is **not** the risk classifier. It is to measure, honestly, how an
open-source code model behaves under a production-shaped serving setup: continuous batching,
prefix caching, quantization, and the cost/latency tradeoffs versus a managed API.

## Honest attribution (read this first)

The interesting engineering here is *measuring and routing*, not reimplementing an inference
engine. To be precise about what is mine versus what vLLM gives me for free:

| Concept | Whose work | What I actually did |
|---|---|---|
| Continuous batching | **vLLM** (iteration-level scheduler) | Measured continuous vs a constructed static-batch baseline; reported the throughput delta |
| PagedAttention | **vLLM** (KV-cache pager) | Tuned `max_num_seqs` / block size and measured the memory ↔ batch-size ↔ throughput tradeoff |
| Prefix caching | **vLLM** `--enable-prefix-caching` (one flag); Anthropic's API ships prompt caching natively | Designed the prompt layout to be cache-friendly, then measured hit rate + TTFT impact (it is a *hypothesis I tested*, not a given) |
| Quantization | **vLLM/loader** flag (AWQ int4) | Measured throughput/memory gains vs quality regression on a labeled eval set |
| Request routing | **mine** (not in vLLM) | Designed and measured a complexity-based router across small model / large model / Claude API |
| Autoscaling | **Modal** autoscaler | Tuned `min/max_containers` + `scaledown_window` and measured cold-start cost — this is *tuning a managed autoscaler*, not building a scheduler |

## Architecture (A-minus slice)

```
                 ┌─────────────────────────────────────────────┐
   flags +       │  router (mine)                              │
   Piranha  ───► │  complexity score → small / large / Claude  │
   diffs         └───────────────┬─────────────────────────────┘
                                 │ OpenAI-compatible HTTP
                                 ▼
                 ┌─────────────────────────────────────────────┐
                 │  Modal GPU container (A10G)                  │
                 │  vLLM  ·  Qwen2.5-Coder-7B (AWQ int4)        │
                 │  --enable-prefix-caching                     │
                 │  @modal.concurrent  ← makes batching real   │
                 └─────────────────────────────────────────────┘
   bench/ replays a "repo-scan burst" at varying concurrency and records
   TTFT, p50/p99, tokens/sec, prefix-cache hit rate (from vLLM /metrics).
```

## Repo layout

```
hello_gpu.py        # Step 1: prove Modal GPU access works
modal_app.py        # Step 2: vLLM server on a Modal GPU
workload/           # Step 3: risk-assessment prompt + {flag, diff} dataset
bench/              # Step 4: load generator + metrics collection + plots
cost/               # Step 5: $/Mtok self-host vs Claude API
router/             # Step 6: complexity-based router
eval/               # Step 7: labeled set + precision/recall scoring
results/            # charts + raw JSON (the artifact)
```

## Running it

```bash
# one-time local setup
python3 -m venv .venv
source .venv/bin/activate.fish        # fish; use .venv/bin/activate for bash/zsh
pip install -r requirements.txt
modal setup                           # browser auth (one time)

# Step 1 — confirm GPU access (~cents)
modal run hello_gpu.py
```

`torch` and `vllm` are **not** in `requirements.txt` — they run inside the Modal GPU image,
not on your laptop. Local deps are just the Modal CLI, an HTTP/OpenAI client, and plotting.

## Status

A-minus build, in progress. See the step checklist in the build session. Results below are
populated as each benchmark runs.

### Results

_(charts + numbers land here after Step 4)_

## What this maps to

Built as hands-on evidence for the kind of work described in Anthropic's Inference team:
request routing, batching/caching strategies, observability-driven tuning, and the
cost/latency economics of serving models. Numbers are real and reproducible; claims are
attributed honestly (see the table above).
