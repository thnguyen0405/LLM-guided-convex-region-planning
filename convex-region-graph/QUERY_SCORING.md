# Query-specific LLM priority scoring

This page describes the original script `score_maps.py`, which scores regions and
connections one by one. The current script `score_compact.py` scores regions only,
because the region selection does not use connection scores. The label definitions
below apply to both.

Python computes graph features, top-k region sequences and class-1 memberships.
The LLM receives the retained graph, start/goal, sequences, features and labels,
and directly returns one priority score in [0,1] with a short reason per region
or undirected connection. No separate per-label weights are generated.
Python only validates and stores the model score; it does not calculate or normalize it.

## Run

From `convex-region-graph/`, activate `.venv` and run:

```bash
python score_maps.py --map flappy --prepare-only
python score_maps.py --map flappy --resume
```

Maps: `flappy`, `hole`, `narrow`, `room`. For inference, start Ollama and use an
installed model name via `--model` (default `qwen3:4b-instruct`).
Options include `--graph`, `--config`, `--k`, `--prompt`, `--rubric`,
`--prepared-output`, `--output`, `--base-url` and `--num-ctx` (default 32768).
Large graphs may require more context and device memory.

Outputs: `outputs/<map>/query_labeled_data_llm_01.json` and, after inference,
`query_priority_llm_01.json`. `graph.svg` in the same folder shows the input map,
ACD regions and graph.

Inputs: `research/data/<map>/` holds only `map.json` and `acd2d_reference.json`
(the recorded ACD2D partition that `map.json` references, with a checksum). The graph
is rebuilt in memory from them on every run. To export it, use `build_graph.py`.
Old experimental outputs were removed during cleanup; no scores were converted.

## Sequences and labels

Only connections retained after clearance filtering are used. Each directed
edge cost is the distance from the first region centroid to the safe-portal
midpoint plus the distance from that midpoint to the second centroid.
Yen/Dijkstra searches simple paths for all containing start/goal-region pairs
and returns a global top-k (default 3), or fewer when fewer exist. A shared
endpoint region allows a one-region, zero-cost sequence. No connection produces
an explicit disconnected status. Sequences are graph routes, not certified trajectories.

Membership thresholds and activation rules are in `structural_scoring_config.json`.
Increasing membership is sigmoid((feature-threshold)/softness); decreasing is
one minus that value. Active defaults to >=0.5 and very to >=0.9.
Missing memberships are null with a reason; known zero is inactive, not missing.

Definitions follow report Section 3.8.2, Table 3.3, without `portal_1d`.

| Label | Object | Membership |
|---|---|---|
| spacious | Region | increasing (5, 1) of w(R) = r_in(R) / rho |
| corridor | Region | degree 2, and increasing (3, 0.5) of e(R) = a_max / a_min |
| junction | Region | degree >= 3, and increasing (0.3, 0.1) of the fraction of returned sequences visiting R |
| dead_end | Region | degree 1 and contains neither start nor goal |
| pocket | Region | endpoint-free side of a bridge |
| narrow | Portal | decreasing (2, 0.3) of w(g) = W_g / (2 rho) |
| critical | Portal | increasing (0.8, 0.05) of the fraction of returned sequences using g |
| alternative_route | Region / portal | on a simple start-goal route after deleting the best sequence's undirected edges |

`portal_1d` is not a label. It is the edge condition of the region graph: R_i and R_j
are connected if and only if their intersection is a 1D segment with
W_g >= 2 (rho + safety_margin). `build_graph.py` enforces it (length tolerance 1e-9).

Pocket and alternative-route tests require reciprocal edges. Alternative routes
use a block-cut forest to exclude branches that only appear reachable.
Top-k frequency is not all-path necessity: mandatory connection flags use a
separate edge-removal reachability test. Fractions divide by actual returned count.

`inscribed_shapes.py` computes r_in and the maximum-area inscribed ellipse of the whole
region polygon, including artificial decomposition edges. Covariance ratio and mean
clearance are not substitutes. W_g is the full shared edge, before clearance is removed.
A point robot (rho = 0) has undefined relative widths, so those memberships are null.
Configurations that still contain `open`, `portal_1d` or `short_safe_portal` are rejected.

## Scoring contract

`query_priority_rubric.json` defines the common anchors: 0 lowest priority,
0.5 neutral/mixed, 1 highest priority. These are not probabilities or feasibility
judgments. `query_scoring_prompt.txt` asks the model to explain each score using
actual graph context and supplied labels. Same-label targets may score differently.
There is no fixed additive formula or numeric bonus/penalty system.

Results use `query-priority-scores/v4`, with `score_source: llm_direct_query_priority`.
Each response contains exactly status, score and reason (at most 320 characters).
Python rejects booleans, non-finite/out-of-range scores, malformed responses and
truncated responses. Insufficient evidence yields null. Disconnected queries
receive null without model calls. Checkpoints save after each target; resume
requires matching input, prompt, rubric, model name, server and inference settings.
Model tags are mutable; changing the installed model warrants a fresh output.

Review flags are heuristic text checks, not factual verification, and never
modify scores or labels. Model score quality still requires evaluation.
No low score removes graph elements or overrides collision checks. No class-2
state, online feedback, Bayesian/Thompson selection or planner integration is added.

## Tests

```bash
python -m unittest discover -v
```
