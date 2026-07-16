"""toolspec: speculative tool execution for LLM agents.

Predict the next tool call from cheap history statistics, execute it in
parallel with the LLM's own reasoning, validate against the real decision, and
discard on a miss. Hides tool latency behind decode time on every hit.
"""

from .traces import TraceGenerator, TOOLS, token_str
from .predictor import NGramPredictor
from .simulator import SpeculativeSimulator

__all__ = [
    "TraceGenerator",
    "TOOLS",
    "token_str",
    "NGramPredictor",
    "SpeculativeSimulator",
]
