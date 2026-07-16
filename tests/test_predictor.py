"""Sanity tests for the predictor and simulator."""

from toolspec import TraceGenerator, NGramPredictor, SpeculativeSimulator


def test_predictor_beats_random():
    gen = TraceGenerator(seed=3)
    train = gen.generate(2000)
    test = gen.generate(500)
    pred = NGramPredictor(k=2).fit(train)
    acc = pred.evaluate(test)
    # Composite token space is large; random guessing is far below 0.3.
    assert acc["top1_accuracy"] > 0.3
    assert acc["topk_accuracy"] >= acc["top1_accuracy"]


def test_higher_order_context_helps():
    gen = TraceGenerator(seed=5)
    train = gen.generate(3000)
    test = gen.generate(800)
    a1 = NGramPredictor(k=1).fit(train).evaluate(test)["top1_accuracy"]
    a2 = NGramPredictor(k=2).fit(train).evaluate(test)["top1_accuracy"]
    assert a2 >= a1


def test_speculation_never_slower_than_baseline():
    gen = TraceGenerator(seed=7)
    train = gen.generate(2000)
    test = gen.generate(400)
    pred = NGramPredictor(k=2).fit(train)
    sim = SpeculativeSimulator(pred, seed=11)
    r = sim.simulate(test)
    # By construction a hit saves time and a miss matches the baseline.
    assert r["speculative_mean_ms"] <= r["baseline_mean_ms"]
    assert 0.0 <= r["hit_rate"] <= 1.0


if __name__ == "__main__":
    test_predictor_beats_random()
    test_higher_order_context_helps()
    test_speculation_never_slower_than_baseline()
    print("all tests passed")
