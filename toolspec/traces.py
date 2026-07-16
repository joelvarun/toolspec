"""Synthetic agent trajectory generator.

An agent trajectory is a sequence of composite tokens (tool, arg). The
sequences are produced by a small stochastic policy that mimics a coding
agent working through explore, implement, verify, and commit phases with a
test-failure retry loop. The policy is second order in practice: the next
action depends on the recent history, not just the immediate previous action.
That structure is what a next-tool predictor learns from data.

Every tool has a fixed execution latency and a discrete argument space. The
latency drives the wall-clock simulation in simulator.py.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Tool:
    name: str
    latency_ms: float  # wall-clock cost of executing the tool
    n_args: int        # size of the discrete argument space


# Latencies are order-of-magnitude realistic for a coding agent's toolbelt.
TOOLS = [
    Tool("search", 1200.0, 3),      # repo, web, docs
    Tool("read_file", 250.0, 5),    # one of five file slots
    Tool("write_file", 300.0, 5),   # one of five file slots
    Tool("run_tests", 4000.0, 1),   # no args
    Tool("lint", 1500.0, 1),        # no args
    Tool("web_fetch", 900.0, 4),    # one of four domains
    Tool("git_commit", 600.0, 1),   # no args
]

NAME_TO_INDEX = {t.name: i for i, t in enumerate(TOOLS)}


def _idx(name):
    return NAME_TO_INDEX[name]


class TraceGenerator:
    """Generates agent trajectories as lists of (tool_index, arg_index)."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def _choice(self, options, probs):
        return options[self.rng.choice(len(options), p=probs)]

    def generate_one(self, max_steps=14):
        rng = self.rng
        tokens = []
        phase = "explore"
        file_slot = int(rng.integers(0, 5))  # the file the agent is focused on
        explored = 0
        implemented = 0

        while len(tokens) < max_steps:
            if phase == "explore":
                tool = self._choice(
                    ["search", "read_file", "web_fetch"], [0.45, 0.40, 0.15]
                )
                if tool == "search":
                    arg = int(rng.integers(0, 3))
                elif tool == "web_fetch":
                    arg = int(rng.integers(0, 4))
                else:  # read_file, tends to revisit the focus file
                    arg = file_slot if rng.random() < 0.85 else int(rng.integers(0, 5))
                tokens.append((_idx(tool), arg))
                explored += 1
                if explored >= 2 and rng.random() < 0.6:
                    phase = "implement"

            elif phase == "implement":
                tool = self._choice(["write_file", "read_file"], [0.7, 0.3])
                arg = file_slot if rng.random() < 0.9 else int(rng.integers(0, 5))
                tokens.append((_idx(tool), arg))
                implemented += 1
                if implemented >= 1 and rng.random() < 0.7:
                    phase = "verify"

            elif phase == "verify":
                tool = self._choice(["run_tests", "lint"], [0.75, 0.25])
                tokens.append((_idx(tool), 0))
                if tool == "run_tests":
                    if rng.random() < 0.45:      # tests fail, loop back
                        phase = "implement"
                        implemented = 0
                    else:
                        phase = "commit"
                else:  # lint always precedes another verify or a commit
                    phase = "verify" if rng.random() < 0.3 else "commit"

            elif phase == "commit":
                tokens.append((_idx("git_commit"), 0))
                break

        return tokens

    def generate(self, n, max_steps=14):
        return [self.generate_one(max_steps) for _ in range(n)]


def token_str(token):
    tool_idx, arg = token
    return f"{TOOLS[tool_idx].name}:{arg}"
