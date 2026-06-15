"""
Single source of truth for which model we serve and request.

modal_app.py (server) and config.py (clients) both read ACTIVE from here, so they can never
drift. Flip ACTIVE to AWQ for the Step 7 quantization run, then flip back.
"""

BF16 = "Qwen/Qwen2.5-Coder-7B-Instruct"  # 14.3 GiB weights (measured)
AWQ = "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ"  # 4-bit AWQ, ~5.5 GiB weights

ACTIVE = BF16  # <-- flip to AWQ for the quantization experiment, then back
