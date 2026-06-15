"""
Step 2 — vLLM serving on a Modal GPU.

We stand up an OpenAI-compatible HTTP endpoint backed by vLLM running Qwen2.5-Coder-7B on
one A10G. This is the realistic production serving path (the bench and the router talk to it
over HTTP, exactly like a real client would), not a toy in-process call.

Three things here are load-bearing and easy to get wrong:

  1. @modal.concurrent(max_inputs=N)  ← THE batching enabler.
     Without it, Modal sends one request per container, vLLM batches a single sequence, and
     continuous batching never engages — your throughput benchmark would measure nothing.
     With it, up to N requests funnel into ONE vLLM engine, which batches them. This is the
     single correction the design review flagged as "the main integration trap."

  2. A pre-downloaded model in a Volume, so the server doesn't spend its startup window
     downloading 15 GB (which would blow the web_server startup_timeout and pollute any
     cold-start measurement).

  3. --enable-prefix-caching, so vLLM reuses KV cache across requests that share a prompt
     prefix. Whether it actually helps our workload is a hypothesis we TEST in Step 4, not a
     given — but the flag has to be on to measure it.

Commands (run in order):
  modal run   modal_app.py::download_model     # one-time, fills the Volume (~few min)
  modal serve modal_app.py                      # dev: ephemeral URL, lives until Ctrl-C
  modal deploy modal_app.py                      # later: stable URL for the benchmark
"""

import subprocess

import modal

from model_config import ACTIVE as MODEL_NAME  # single source of truth for the served model

# --- What we serve -----------------------------------------------------------------------
# MODEL_NAME comes from model_config.ACTIVE (imported above), so the served model and the
# client's requested id can never drift. Flip ACTIVE in model_config.py to run AWQ (Step 7).
# Pin the exact commit AFTER your first successful run (read it from the Modal logs / HF) so
# the writeup is reproducible. Leaving it None pulls the current main revision.
MODEL_REVISION: str | None = None

# Step 4 A/B switch. This is a MODULE CONSTANT, not an env var, on purpose: Modal ships your
# mounted source to the container, so the value here is what the server sees. Your laptop's
# shell env does NOT reach the container. Flip to False and re-run `modal serve` to produce
# the prefix-cache-OFF baseline, then run `python -m bench.run prefix-off`.
ENABLE_PREFIX_CACHING = True

VLLM_PORT = 8000
MINUTES = 60

# --- The container image -----------------------------------------------------------------
# torch + CUDA come in via the vllm wheel; nothing CUDA touches your laptop. hf_transfer is
# a Rust-accelerated downloader that makes the one-time model pull much faster.
# NOTE: vllm is intentionally unpinned for the first run so it just works on current Modal.
# Once it runs, pin it (e.g. "vllm==<version from logs>") — reproducibility is part of the
# artifact, and you should be able to state which version produced your numbers.
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm", "huggingface_hub")
    .env(
        {
            # FlashInfer 0.4.x JIT-compiles its sampler kernel at startup, which needs nvcc —
            # not present in debian_slim (we have the CUDA *runtime* from the wheels, not the
            # toolkit). Use vLLM's native top-k/top-p sampler instead. We decode greedily
            # (temperature=0) so this costs nothing in quality, and it keeps cold starts fast
            # (no per-start kernel compile). Refs: vLLM #26642, FlashInfer #1919.
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            # Pin attention to FlashAttention-2 (already auto-selected) for reproducibility and
            # to steer clear of any FlashInfer attention JIT path.
            "VLLM_ATTENTION_BACKEND": "FLASH_ATTN",
        }
    )
    # Modern Modal does NOT auto-mount sibling modules — only the entrypoint file ships.
    # model_config.py is imported at module top, so add it explicitly or the container's
    # `from model_config import ...` fails with ModuleNotFoundError.
    .add_local_python_source("model_config")
)

# A Volume is a persistent network filesystem. We mount it at the default HF cache path so a
# model downloaded once is reused by every future container start — no re-download.
CACHE_DIR = "/root/.cache/huggingface"
hf_cache = modal.Volume.from_name("flagshark-hf-cache", create_if_missing=True)

app = modal.App("flagshark-inference-lab")


# --- One-time model download into the Volume ---------------------------------------------
# Run this once: `modal run modal_app.py::download_model`. It downloads on a cheap CPU box
# (no GPU billed) and commits the bytes to the Volume.
@app.function(image=vllm_image, volumes={CACHE_DIR: hf_cache}, timeout=30 * MINUTES)
def download_model() -> None:
    from huggingface_hub import snapshot_download

    print(f"Downloading {MODEL_NAME} into the Volume...")
    snapshot_download(MODEL_NAME, revision=MODEL_REVISION)
    hf_cache.commit()  # persist so the serve container sees it
    print("✅ Model cached in Volume. You can now `modal serve modal_app.py`.")


# --- The serving endpoint ----------------------------------------------------------------
@app.function(
    image=vllm_image,
    gpu="A10G",
    volumes={CACHE_DIR: hf_cache},
    # scale-to-zero: keep a warm container for 5 min after the last request, then shut down
    # so you stop paying. (This is the knob we MEASURE in the cold-start section, not a
    # custom scheduler — Modal owns the autoscaling.)
    scaledown_window=5 * MINUTES,
    timeout=60 * MINUTES,
    # The endpoint requires an API key so a leaked URL can't run up your GPU bill.
    # Create it once (see README): modal secret create flagshark-vllm VLLM_API_KEY=...
    secrets=[modal.Secret.from_name("flagshark-vllm")],
)
@modal.concurrent(max_inputs=64)  # ← up to 64 concurrent requests per container → real batching
@modal.web_server(port=VLLM_PORT, startup_timeout=10 * MINUTES)
def serve() -> None:
    import os

    cmd = [
        "vllm",
        "serve",
        MODEL_NAME,
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        # The lever we're here to measure. Controlled by the ENABLE_PREFIX_CACHING constant
        # above. (vLLM V1 defaults prefix caching ON, so the OFF baseline needs the explicit
        # negation flag — we confirm it's accepted on the first prefix-off run.)
        *(["--enable-prefix-caching"] if ENABLE_PREFIX_CACHING else ["--no-enable-prefix-caching"]),
        # Use 90% of the 23 GB; the rest is headroom for activations.
        "--gpu-memory-utilization",
        "0.90",
        # Bound the KV cache so batches stay predictable; plenty for code-diff prompts.
        "--max-model-len",
        "8192",
        # AWQ models: use the fast Marlin kernel (Ampere+; the A10 qualifies). vLLM usually
        # auto-detects this from the model config, but being explicit avoids surprises.
        *(["--quantization", "awq_marlin"] if "AWQ" in MODEL_NAME else []),
        # Require the shared key on every request (Authorization: Bearer ...).
        "--api-key",
        os.environ["VLLM_API_KEY"],
    ]
    if MODEL_REVISION:
        cmd += ["--revision", MODEL_REVISION]

    print("Launching:", " ".join(cmd))
    # Popen (not run) so this function returns immediately; Modal's web_server then waits
    # for the port to come up, which is when vLLM has finished loading the model.
    subprocess.Popen(cmd)
