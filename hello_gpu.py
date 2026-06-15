"""
Step 1 — Modal GPU hello-world.

Goal: prove three things in one ~10-second run, before we touch vLLM:
  1. Your Modal account + CLI auth work.
  2. Billing is set up well enough to be granted a GPU.
  3. A GPU actually attaches to your container (we run `nvidia-smi`).

Run it with:   modal run hello_gpu.py

There is no `torch` or `vllm` here on purpose — this is the cheapest possible probe.
Those arrive in Step 2 (modal_app.py).
"""

import subprocess

import modal

# An "App" is the deployable unit. Everything (functions, images, GPUs) hangs off it.
# The name is just a label you'll see in the Modal dashboard.
app = modal.App("flagshark-inference-lab")

# An "Image" is the container filesystem your code runs in, defined in Python and built
# once on Modal's side (then cached). debian_slim is a tiny base; we add nothing because
# the NVIDIA driver + `nvidia-smi` are injected by Modal at runtime whenever gpu= is set.
image = modal.Image.debian_slim(python_version="3.11")


# @app.function turns a plain Python function into something that runs *on Modal*, on the
# hardware you request. gpu="A10G" asks for one NVIDIA A10G (24 GB) — the cheapest GPU
# that comfortably fits a quantized 7B model later. The body below runs in the cloud.
@app.function(gpu="A10G", image=image)
def probe() -> str:
    # `nvidia-smi` is the canonical "is there a GPU and a driver" check. If this prints a
    # table with an A10G in it, GPU access works end-to-end.
    result = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
    return result.stdout or result.stderr


# @app.local_entrypoint runs on *your laptop* when you type `modal run hello_gpu.py`.
# It calls probe.remote(), which ships the function to Modal, runs it on a GPU, and
# returns the result back here. `.remote()` = run in the cloud; `.local()` = run locally.
@app.local_entrypoint()
def main() -> None:
    print("Asking Modal for an A10G and running nvidia-smi on it...\n")
    print(probe.remote())
    print("\n✅ If you see an A10G above, Step 1 passed. On to vLLM (Step 2).")
