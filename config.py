"""
Shared local config. Reads from a local .env (git-ignored) so the endpoint URL and keys
never get committed. Tiny hand-rolled loader to avoid an extra dependency.

Populate .env after `modal serve` prints your URL (see .env.example).
"""

import os
from pathlib import Path

import model_config


def _load_env() -> None:
    env_path = Path(__file__).parent / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env()

# The Modal web URL printed by `modal serve` / `modal deploy`, e.g.
#   https://jdmcgrath--flagshark-inference-lab-serve-dev.modal.run
VLLM_BASE_URL = os.environ.get("VLLM_BASE_URL", "").rstrip("/")
VLLM_API_KEY = os.environ.get("VLLM_API_KEY", "")

# Follows model_config.ACTIVE so the client requests exactly what modal_app serves (no drift).
# Set MODEL_NAME in .env only if you serve something custom.
MODEL_NAME = os.environ.get("MODEL_NAME") or model_config.ACTIVE

# Claude API key — used only by the router's fallback tier and the eval's ground-truth pass.
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")


def vllm_openai_base_url() -> str:
    """OpenAI-compatible base for the vLLM server."""
    if not VLLM_BASE_URL:
        raise RuntimeError("VLLM_BASE_URL is empty — paste the `modal serve` URL into .env")
    return f"{VLLM_BASE_URL}/v1"
