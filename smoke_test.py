"""
Step 2 smoke test — one real request against the vLLM endpoint.

Doubles as a taste of Step 3: we send a tiny flag-removal risk-assessment prompt and stream
the answer, printing time-to-first-token (TTFT) so you see the metric the benchmark will
collect at scale.

Run (after `modal serve modal_app.py` is up and .env is filled):
  source .venv/bin/activate.fish
  python smoke_test.py
"""

import time

from openai import OpenAI

import config

client = OpenAI(base_url=config.vllm_openai_base_url(), api_key=config.VLLM_API_KEY)

# A miniature version of the Step 3 prompt: static instructions first (prefix-cache
# friendly), the specific flag + diff last.
SYSTEM = (
    "You are a code-safety reviewer. Given a feature flag and the diff that removes it, "
    "judge whether the removal is SAFE or RISKY and give one short reason. "
    "Reply as JSON: {\"risk\": \"safe\"|\"risky\", \"reason\": \"...\"}."
)
USER = """Flag: enable_new_checkout (typescript, launchdarkly)

Diff that removal would apply:
   function getCheckout(user) {
-    if (flags.enable_new_checkout) {
-      return newCheckout(user);
-    } else {
-      return legacyCheckout(user);
-    }
+    return newCheckout(user);
   }
"""


def main() -> None:
    print("Sending one risk-assessment request (streaming)...\n")
    start = time.perf_counter()
    ttft = None
    chunks: list[str] = []

    stream = client.chat.completions.create(
        model=config.MODEL_NAME,
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}],
        max_tokens=200,
        temperature=0.0,
        stream=True,
    )
    for event in stream:
        delta = event.choices[0].delta.content
        if delta:
            if ttft is None:
                ttft = time.perf_counter() - start
            chunks.append(delta)

    total = time.perf_counter() - start
    print("".join(chunks))
    print(f"\n— TTFT: {ttft:.3f}s   total: {total:.3f}s")
    print("✅ Step 2 works. The model is serving over HTTP with prefix caching on.")


if __name__ == "__main__":
    main()
