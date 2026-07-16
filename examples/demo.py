"""End-to-end demo.

Generates agent trajectories, trains the n-gram predictor on a train split,
measures its prediction accuracy on a held-out split, runs the latency
simulation for baseline versus speculative execution, and writes the measured
numbers to docs/metrics.json. All numbers reported are measured from this run,
not fabricated.

Run:
    python examples/demo.py
"""

import json
import os

from toolspec import TraceGenerator, NGramPredictor, SpeculativeSimulator

DOCS = os.path.join(os.path.dirname(__file__), os.pardir, "docs")


def run(k=2, n_train=4000, n_test=1000, seed=0):
    gen = TraceGenerator(seed=seed)
    train = gen.generate(n_train)
    test = gen.generate(n_test)

    predictor = NGramPredictor(k=k).fit(train)
    acc = predictor.evaluate(test)

    sim = SpeculativeSimulator(predictor, seed=seed + 1)
    result = sim.simulate(test)
    result["predictor_top1_accuracy"] = acc["top1_accuracy"]
    result["predictor_topk_accuracy"] = acc["topk_accuracy"]
    result["context_length_k"] = k
    return result


def sweep_training_size(sizes=(50, 200, 800, 3000, 8000), n_test=1000, seed=0):
    """Vary how much data the predictor sees. More data raises its hit rate,
    which raises the achievable latency reduction. This makes the causal link
    between predictor quality and savings visible with measured numbers."""
    rows = []
    for n_train in sizes:
        r = run(k=2, n_train=n_train, n_test=n_test, seed=seed)
        rows.append(
            {
                "n_train": n_train,
                "top1_accuracy": r["predictor_top1_accuracy"],
                "hit_rate": r["hit_rate"],
                "latency_reduction": r["latency_reduction"],
            }
        )
    return rows


def main():
    os.makedirs(DOCS, exist_ok=True)
    headline = run(k=2)
    sweep = sweep_training_size()

    metrics = {
        "headline": headline,
        "training_sweep": sweep,
        "tool_count": 7,
    }
    out_path = os.path.join(DOCS, "metrics.json")
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    b = headline["baseline_mean_ms"] / 1000.0
    s = headline["speculative_mean_ms"] / 1000.0
    print("Speculative tool execution: measured results")
    print("-" * 48)
    print(f"trajectories evaluated     : {headline['trajectories']}")
    print(f"predictor top-1 accuracy   : {headline['predictor_top1_accuracy']:.1%}")
    print(f"speculation hit rate       : {headline['hit_rate']:.1%}")
    print(f"baseline mean latency      : {b:.2f} s")
    print(f"speculative mean latency   : {s:.2f} s")
    print(f"latency reduction          : {headline['latency_reduction']:.1%}")
    print(f"baseline p95               : {headline['baseline_p95_ms']/1000:.2f} s")
    print(f"speculative p95            : {headline['speculative_p95_ms']/1000:.2f} s")
    print(f"wasted work overhead       : {headline['wasted_overhead']:.1%}")
    print(f"metrics written to         : {os.path.normpath(out_path)}")


if __name__ == "__main__":
    main()
