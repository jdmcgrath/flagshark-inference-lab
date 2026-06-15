"""
Plot the benchmark results: one line per label (e.g. prefix-on vs prefix-off).

Reads every results/raw/bench-*.json, groups by label (latest file per label wins), and
writes two charts to results/:
  - throughput.png : output tokens/sec vs concurrency
  - ttft.png       : TTFT p50 & p99 vs concurrency

Run from repo root:
  python -m bench.plot
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write PNGs, no display
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path(__file__).parent.parent / "results"
RAW = RESULTS / "raw"


def _latest_by_label() -> dict[str, dict]:
    by_label: dict[str, dict] = {}
    for path in sorted(RAW.glob("bench-*.json")):  # sorted → later timestamp wins
        data = json.loads(path.read_text())
        by_label[data["label"]] = data
    return by_label


def main() -> None:
    runs = _latest_by_label()
    if not runs:
        print("No results in results/raw/. Run `python -m bench.run <label>` first.")
        return

    # Throughput vs concurrency
    plt.figure(figsize=(7, 4.5))
    for label, data in runs.items():
        xs = [lv["concurrency"] for lv in data["levels"]]
        ys = [lv["out_tokens_per_s"] for lv in data["levels"]]
        plt.plot(xs, ys, marker="o", label=label)
    plt.xlabel("concurrency (in-flight requests)")
    plt.ylabel("output tokens / sec")
    plt.title(f"Throughput vs concurrency — {data['model']}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / "throughput.png", dpi=130)
    print(f"wrote {RESULTS / 'throughput.png'}")

    # TTFT p50/p99 vs concurrency
    plt.figure(figsize=(7, 4.5))
    for label, data in runs.items():
        xs = [lv["concurrency"] for lv in data["levels"]]
        plt.plot(xs, [lv["ttft_p50"] for lv in data["levels"]], marker="o", label=f"{label} p50")
        plt.plot(
            xs,
            [lv["ttft_p99"] for lv in data["levels"]],
            marker="x",
            linestyle="--",
            label=f"{label} p99",
        )
    plt.xlabel("concurrency (in-flight requests)")
    plt.ylabel("TTFT (s)")
    plt.title("Time-to-first-token vs concurrency")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / "ttft.png", dpi=130)
    print(f"wrote {RESULTS / 'ttft.png'}")


if __name__ == "__main__":
    main()
