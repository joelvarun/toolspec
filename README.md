# toolspec

Speculative tool execution for LLM agents: predict the next tool call, run it in parallel with the model's own reasoning, validate against the real decision, and discard on a miss.

## Problem

An agent loop is strictly sequential. The model decodes a tool call, then the tool runs, then the observation comes back, then the model decodes the next call. Every step pays decode latency plus tool latency, back to back. Tools are often the slow part (a test run, a search, a fetch), and while the tool runs the model sits idle. While the model reasons, the tool sits idle. Nothing overlaps, so a ten step trajectory is the sum of twenty serial waits.

## What it does

toolspec adds a cheap next-tool predictor that runs beside the real model. The moment a step's observation returns, two things start at once:

- The model begins decoding the real next tool call.
- The predictor guesses the next tool and its arguments, and the executor starts running that guess speculatively.

When the model's real decision lands, a validator compares it to the guess. On a match, the speculative result is already in flight or finished, so the observation is ready at `max(decode, tool)` instead of `decode + tool`. On a miss, the speculative work is discarded and the real tool runs as usual, so a miss is never slower than the baseline. This is speculative decoding applied one level up, at the tool-call boundary instead of the token boundary.

The repository is a self-contained simulation: a synthetic agent trace generator, a back-off n-gram predictor, and a discrete-event latency model that measures baseline versus speculative wall-clock. No external services and no GPU.

## Why it is interesting

Speculation is well studied for token generation but under-explored at the tool-call level, where the latency being hidden (seconds of tool execution) is far larger than a single token. The predictor is not a second LLM; it is a kilobyte-scale frequency model, so the speculation is nearly free. The core result is a clean latency-versus-hit-rate curve that tells you exactly how good a predictor has to be before speculation pays off, and an honest accounting of the wasted-work cost that comes with it.

## Architecture

FigJam board: https://www.figma.com/board/XbhnvBBfSwdXJLs6APwCTl

The diagram shows the agent history feeding both the real LLM decode and the n-gram predictor, the speculative executor running in parallel with the decode, and the validator that either accepts the speculative observation or discards it and runs the real tool.

```mermaid
graph TD
  A["Step observation returns"] --> D["LLM decodes real next call"]
  A --> P["Predictor guesses next tool and args"]
  P --> S["Speculative executor runs in parallel"]
  D --> V{"Guess == real call?"}
  S --> V
  V -->|"hit: ready at max(decode, tool)"| N["Next step"]
  V -->|"miss: discard, run real tool"| N
```

## Results

![Before vs After](docs/before_after.png)

The metric is mean end-to-end wall-clock latency per agent trajectory, measured over 1000 held-out trajectories with a seven-tool toolbelt. The baseline is the standard sequential loop (decode then tool, every step). With speculative execution driven by a 2-gram predictor whose measured top-1 accuracy is 39.3 percent (the speculation hit rate), mean trajectory latency drops from 20.20 s to 17.88 s, an 11.5 percent reduction, with p95 falling from 36.66 s to 32.08 s. The right panel sweeps the predictor's training-set size: as the measured hit rate climbs from 29 to 40 percent, the latency reduction climbs with it, confirming the savings come directly from prediction quality and not from the model assumptions.

The saving per hit is bounded by `min(decode, tool)`, so a four second test run speculated behind a 1.5 s decode only shaves the 1.5 s of overlap, never the whole tool. That ceiling is why the headline number is a modest but real double-digit percentage rather than a dramatic one. The cost is wasted work: discarded speculative tool invocations add 15.3 percent overhead in tool-seconds, so speculation is worth it when tool calls are idempotent or cheap to start and then cancel. All numbers above are produced by running the code below, not hand-picked.

## How to run it

```
pip install -r requirements.txt
python examples/demo.py          # measures accuracy and latency, writes docs/metrics.json
python scripts/make_chart.py     # renders docs/before_after.png from the metrics
python tests/test_predictor.py   # sanity checks
```

`examples/demo.py` prints the headline numbers and writes the full measurement set to `docs/metrics.json`. `scripts/make_chart.py` reads that file and regenerates the chart.

## Example outputs

```
Speculative tool execution: measured results
------------------------------------------------
trajectories evaluated     : 1000
predictor top-1 accuracy   : 39.3%
speculation hit rate       : 39.3%
baseline mean latency      : 20.20 s
speculative mean latency   : 17.88 s
latency reduction          : 11.5%
baseline p95               : 36.66 s
speculative p95            : 32.08 s
wasted work overhead       : 15.3%
```

Training-size sweep (measured hit rate and the latency reduction it buys):

```
  50 trajectories: hit 29.3%  reduction  8.3%
 200 trajectories: hit 34.8%  reduction  9.9%
 800 trajectories: hit 37.4%  reduction 10.9%
3000 trajectories: hit 37.9%  reduction 11.2%
8000 trajectories: hit 39.8%  reduction 11.6%
```

## Layout

```
toolspec/
  toolspec/
    traces.py       synthetic agent trajectory generator with a seven-tool toolbelt
    predictor.py    back-off n-gram next-tool predictor
    simulator.py    discrete-event baseline vs speculative latency model
  examples/demo.py  runs the full measurement and writes docs/metrics.json
  scripts/make_chart.py  renders the before/after chart
  tests/test_predictor.py
  docs/
```
