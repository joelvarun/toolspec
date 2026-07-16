"""Render the before/after comparison chart from docs/metrics.json.

Left panel: mean trajectory wall-clock, baseline (sequential) versus
speculative, with p95 whiskers. Right panel: end-to-end latency reduction as a
function of the predictor's measured hit rate (swept by training-set size),
showing that a better predictor directly buys more savings.

Run examples/demo.py first to produce docs/metrics.json.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DOCS = os.path.join(os.path.dirname(__file__), os.pardir, "docs")


def main():
    with open(os.path.join(DOCS, "metrics.json")) as f:
        m = json.load(f)

    h = m["headline"]
    sweep = m["training_sweep"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))

    # Panel 1: baseline vs speculative mean latency
    labels = ["Baseline\n(sequential)", "Speculative\n(toolspec)"]
    means = [h["baseline_mean_ms"] / 1000.0, h["speculative_mean_ms"] / 1000.0]
    p95 = [h["baseline_p95_ms"] / 1000.0, h["speculative_p95_ms"] / 1000.0]
    err = [p95[0] - means[0], p95[1] - means[1]]
    colors = ["#9aa0a6", "#1a73e8"]
    bars = ax1.bar(labels, means, yerr=err, capsize=6, color=colors, width=0.6)
    ax1.set_ylabel("Mean trajectory latency (s)")
    ax1.set_title("End-to-end agent latency")
    reduction = h["latency_reduction"]
    ax1.text(
        1,
        means[1] + err[1] + 0.3,
        f"-{reduction:.0%}",
        ha="center",
        va="bottom",
        fontweight="bold",
        color="#1a73e8",
    )
    for bar, val in zip(bars, means):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val / 2,
            f"{val:.1f}s",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
        )
    ax1.set_ylim(0, max(p95) * 1.2)

    # Panel 2: latency reduction vs measured predictor hit rate
    hit = [r["hit_rate"] * 100 for r in sweep]
    reds = [r["latency_reduction"] * 100 for r in sweep]
    ax2.plot(hit, reds, "o-", color="#1a73e8")
    ax2.set_xlabel("Speculation hit rate (percent)")
    ax2.set_ylabel("Latency reduction (percent)")
    ax2.set_title("Better predictor buys more savings")
    ax2.set_ylim(0, max(reds) * 1.3)
    for x, y, r in zip(hit, reds, sweep):
        ax2.annotate(
            f"{r['n_train']} traj",
            (x, y),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
            color="#5f6368",
        )

    fig.suptitle(
        "Speculative tool execution hides tool latency behind LLM decode",
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(DOCS, "before_after.png")
    fig.savefig(out, dpi=140)
    print(f"chart written to {os.path.normpath(out)}")


if __name__ == "__main__":
    main()
