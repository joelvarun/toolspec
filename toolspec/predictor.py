"""Next-tool predictor.

A back-off n-gram model over composite (tool, arg) tokens. Given the history
of tokens observed so far in a trajectory, it predicts the next (tool, arg)
pair. This is the cheap model that runs alongside the real LLM to decide what
to prefetch speculatively.

The model is deliberately simple: counts of (context -> next token) collected
from a training split, with back-off to shorter contexts when a longer one was
never seen, and a global most-common fallback. Prediction quality is measured,
not assumed: evaluate() reports exact-match top-1 accuracy on held-out
trajectories.
"""

from collections import Counter, defaultdict


class NGramPredictor:
    def __init__(self, k=2):
        # k is the maximum context length (number of previous tokens used).
        self.k = k
        self.tables = [defaultdict(Counter) for _ in range(k + 1)]
        self.global_counter = Counter()

    def fit(self, trajectories):
        for traj in trajectories:
            for i, token in enumerate(traj):
                self.global_counter[token] += 1
                for ctx_len in range(0, self.k + 1):
                    if i - ctx_len < 0:
                        break
                    context = tuple(traj[i - ctx_len:i])
                    self.tables[ctx_len][context][token] += 1
        return self

    def predict(self, history):
        """Return the single most likely next token given history."""
        for ctx_len in range(self.k, -1, -1):
            if ctx_len > len(history):
                continue
            context = tuple(history[len(history) - ctx_len:]) if ctx_len else ()
            counter = self.tables[ctx_len].get(context)
            if counter:
                return counter.most_common(1)[0][0]
        if self.global_counter:
            return self.global_counter.most_common(1)[0][0]
        return None

    def predict_topk(self, history, topk=3):
        for ctx_len in range(self.k, -1, -1):
            if ctx_len > len(history):
                continue
            context = tuple(history[len(history) - ctx_len:]) if ctx_len else ()
            counter = self.tables[ctx_len].get(context)
            if counter:
                return [t for t, _ in counter.most_common(topk)]
        return [t for t, _ in self.global_counter.most_common(topk)]

    def evaluate(self, trajectories, topk=3):
        """Exact-match accuracy of predicting each next token from its prefix."""
        total = 0
        top1 = 0
        topk_hits = 0
        for traj in trajectories:
            for i in range(1, len(traj)):
                history = traj[:i]
                actual = traj[i]
                pred = self.predict(history)
                preds_k = self.predict_topk(history, topk)
                total += 1
                if pred == actual:
                    top1 += 1
                if actual in preds_k:
                    topk_hits += 1
        return {
            "n": total,
            "top1_accuracy": top1 / total if total else 0.0,
            "topk_accuracy": topk_hits / total if total else 0.0,
            "topk": topk,
        }
