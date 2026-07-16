"""Discrete-event latency simulator for speculative tool execution.

The baseline agent loop is strictly sequential per step: the LLM decodes a
tool call (D), then the tool executes (T), then the observation returns. The
step takes D + T.

With speculative execution, the moment step i-1's result returns we do two
things in parallel: hand the result to the LLM (which spends D deciding the
real next call) and start executing the predictor's guessed next tool. When
the LLM's real decision lands at time D:

  hit  (guess == real call): the observation is ready at max(D, T), because
       the speculative tool ran concurrently with the decode. Saving = min(D, T).
  miss (guess != real call): the speculative work is discarded and the real
       tool runs after the decision, ready at D + T, same as baseline. The
       wasted speculative work is the tool time consumed before the abort,
       min(D, T_guess).

Step 0 has no prior history, so it is never speculated.

Decode latency D is drawn per step from a log-normal distribution so results
carry realistic variance. Everything is seeded and reproducible.
"""

import numpy as np

from .traces import TOOLS


class SpeculativeSimulator:
    def __init__(self, predictor, decode_mean_ms=1500.0, decode_sigma=0.35, seed=0):
        self.predictor = predictor
        self.decode_mean_ms = decode_mean_ms
        self.decode_sigma = decode_sigma
        self.rng = np.random.default_rng(seed)

    def _decode_ms(self):
        # Log-normal with the given mean; sigma controls spread.
        mu = np.log(self.decode_mean_ms) - 0.5 * self.decode_sigma ** 2
        return float(self.rng.lognormal(mu, self.decode_sigma))

    def simulate_trajectory(self, traj):
        baseline = 0.0
        speculative = 0.0
        wasted_ms = 0.0
        hits = 0
        speculated = 0

        for i, token in enumerate(traj):
            tool_idx, _ = token
            t_tool = TOOLS[tool_idx].latency_ms
            d = self._decode_ms()

            baseline += d + t_tool

            if i == 0:
                speculative += d + t_tool
                continue

            history = traj[:i]
            guess = self.predictor.predict(history)
            speculated += 1
            if guess == token:
                hits += 1
                speculative += max(d, t_tool)
            else:
                speculative += d + t_tool
                if guess is not None:
                    t_guess = TOOLS[guess[0]].latency_ms
                    wasted_ms += min(d, t_guess)

        return {
            "baseline_ms": baseline,
            "speculative_ms": speculative,
            "wasted_ms": wasted_ms,
            "hits": hits,
            "speculated": speculated,
            "steps": len(traj),
        }

    def simulate(self, trajectories):
        per = [self.simulate_trajectory(t) for t in trajectories]
        baseline = np.array([r["baseline_ms"] for r in per])
        speculative = np.array([r["speculative_ms"] for r in per])
        wasted = np.array([r["wasted_ms"] for r in per])
        total_hits = sum(r["hits"] for r in per)
        total_spec = sum(r["speculated"] for r in per)

        reduction = 1.0 - speculative.sum() / baseline.sum()
        return {
            "trajectories": len(per),
            "baseline_mean_ms": float(baseline.mean()),
            "speculative_mean_ms": float(speculative.mean()),
            "baseline_p50_ms": float(np.percentile(baseline, 50)),
            "speculative_p50_ms": float(np.percentile(speculative, 50)),
            "baseline_p95_ms": float(np.percentile(baseline, 95)),
            "speculative_p95_ms": float(np.percentile(speculative, 95)),
            "latency_reduction": float(reduction),
            "hit_rate": float(total_hits / total_spec) if total_spec else 0.0,
            "wasted_ms_per_trajectory": float(wasted.mean()),
            "wasted_overhead": float(wasted.sum() / baseline.sum()),
            "per_trajectory_baseline_ms": baseline.tolist(),
            "per_trajectory_speculative_ms": speculative.tolist(),
        }
