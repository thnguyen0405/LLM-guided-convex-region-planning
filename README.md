# Motion Planning via Sampling over LLM-Inferred Critical Convex Regions

Specialized project, Faculty of Computer Science and Engineering, Ho Chi Minh City
University of Technology (VNU-HCM).

A sampling-based planner such as RRT-Connect spends many samples in places that do not
help. This project splits the free space into convex regions, describes each region and
portal with computed labels, and asks a small local LLM which ones deserve priority. The
scores are advice for the planner: they change where it samples first, and they never
replace collision checking.

```
map -> convex regions -> region graph -> class-1 labels -> LLM scores -> planner
       (ACD)             + portals       (Python)          (Ollama)      (not connected yet)
```

Python computes all geometry, sequences and labels. The LLM only returns one priority in
[0, 1] for each region and portal.

## Status

| Part | State |
|---|---|
| Decomposition, region graph, features, class-1 labels | Done, checked on 30 maps |
| LLM scoring with a local model | Done, 30 maps scored, all 153 responses valid |
| RRT planners in Python and ROS 1 / C++ | Available, run separately from the LLM scoring |
| Class-2 labels from running trees, Bayes-Thompson selection | Not implemented |
| Connection from the LLM scores to the RRT planner | Not implemented |
| Fine-tuning, robot experiments | Planned |

Valid scores are not yet proven to be *correct* scores. The ranking still has to be compared
with a reference set.

## Setup

Requirements: Python 3.10 or newer, and [Ollama](https://ollama.com/) for the scoring step.

```bash
cd convex-region-graph
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull qwen3:4b-instruct
```

In every new terminal, run `cd convex-region-graph` and `source .venv/bin/activate` first.
All commands below are run from `convex-region-graph/`.

## Run

Start Ollama, then score one or more maps:

```bash
python score_compact.py --maps hole
python score_compact.py --maps hole narrow flappy u_shaped clustering room
```

`hole` takes about 10 seconds and `room` about 95 seconds on a MacBook Pro M1 Pro with 32 GB.
Missing labels are created automatically.

To score all 30 maps (about 19 minutes; `caffeinate` keeps a Mac awake):

```bash
caffeinate -i python score_compact.py --maps $(ls research/data)
```

### Results

Everything for a map is in `outputs/<map>/`:

| File | Content |
|---|---|
| `graph.svg` | Input map, convex regions and region graph. Open it in a browser |
| `query_labeled_data_llm_01.json` | Features, region sequences and class-1 labels |
| `llm_scores.json` | LLM scores, highest first. `C7` is a region, `C5-C7` is a portal |

### Options

| Option | Use |
|---|---|
| `--batch 10` | Fewer targets per request, if responses are rejected (default 20) |
| `--num-ctx 32768` | Larger context window, if a prompt does not fit (default 16384) |
| `--model NAME` | Another installed Ollama model |
| `--export-only` | Rewrite `llm_scores.json` from a finished run without calling the LLM |

### Other commands

```bash
python prepare_scoring_data.py --map clustering   # labels and graph.svg only, no LLM
python -m unittest discover                       # 62 tests, about 1 minute
```

## Maps

There are 30 maps in six families: `hole`, `narrow`, `flappy`, `u_shaped`, `clustering` and
`room`. Each family has a base map and four variants, `_02` to `_05`.

To add a map, create `research/data/<name>/map.json` and run `score_compact.py --maps <name>`:

```json
{
  "map": {
    "boundary": [[0, 0], [20, 0], [20, 20], [0, 20]],
    "obstacles": [[[8, 8], [12, 8], [12, 12], [8, 12]]],
    "robot_radius": 0.1,
    "safety_margin": 0.05,
    "start": [1, 1],
    "goal": [19, 19]
  }
}
```

Obstacles are polygons inside the boundary that do not overlap each other. Start and goal must
keep a distance of `robot_radius + safety_margin` from every obstacle and from the boundary.

If you change an existing `map.json`, delete `outputs/<map>/query_labeled_data_llm_01.json`
before the next run. Otherwise the old labels are used.

## Class-1 labels

| Label | Applies to | Meaning |
|---|---|---|
| `spacious` | Region | Wide compared with the robot |
| `corridor` | Region | Elongated, with exactly two neighbors |
| `junction` | Region | At least three neighbors, on the returned sequences |
| `dead_end` | Region | One neighbor, contains neither start nor goal |
| `pocket` | Region | Side branch that can only be left the way it was entered |
| `narrow` | Portal | Opening is small compared with the robot diameter |
| `critical` | Portal | Used by most of the returned sequences |
| `alternative_route` | Region, portal | On a route that remains after removing the best sequence |

Thresholds are in `structural_scoring_config.json` and are not calibrated yet. Exact definitions
are in [QUERY_SCORING.md](convex-region-graph/QUERY_SCORING.md), which also documents the
original scoring script.

## Project structure

```
convex-region-graph/
  acd.py                      convex decomposition of the free space
  acd2d_reference.py          import of the recorded ACD2D partitions (4 base maps)
  build_graph.py              region graph, portals, SVG drawing
  region_descriptors.py       region and portal features
  inscribed_shapes.py         largest inscribed circle and ellipse
  prepare_scoring_data.py     region sequences and class-1 labels
  score_compact.py            LLM scoring, up to 20 targets per request   <- use this one
  score_maps.py               original LLM scoring, one target per request
  run_test_plan.py            timing and correctness measurements
  research/data/<map>/        input maps
  outputs/<map>/              results
  tests/                      unit tests
sampling-based-path-finding-main-python/
                              2D Python planners with a Matplotlib demo
sampling-based-path-finding-main/
                              ROS 1 / C++ planners (RRT, RRT*, RRT-Connect, ...)
```

`score_maps.py` is kept for comparison. It sends the whole graph for every target, so it was about
63 times slower on the five base maps completed with both versions.

## Experiment data

These folders hold the raw data behind Chapter 5 of the report. They are not needed for normal use.

| Folder | Content |
|---|---|
| `test_plan_results/` | Time of the geometry stages and correctness checks, 30 maps |
| `test_plan_llm/` | Original LLM scoring, base maps. The `room` run was stopped at 89 of 186 |
| `test_plan_compact/` | Time, tokens and validity of the batched LLM scoring, 30 maps |

To repeat the geometry measurements without overwriting the stored ones:

```bash
python run_test_plan.py --maps hole narrow --output test_plan_new
```

## Troubleshooting

| Problem | Solution |
|---|---|
| `Connection refused` | Ollama is not running. Start it and try again |
| `No module named 'shapely'` | Activate the environment: `source .venv/bin/activate` |
| `model ... not found` or HTTP error 404 | Run `ollama pull qwen3:4b-instruct` |
| `Prompt does not fit the context window` | Add `--num-ctx 32768` |
| `Returned IDs do not match the targets` | Add `--batch 10` |

## Planners

The planners do not use the LLM scores yet. Both packages can sample from region scores, but
nothing converts `llm_scores.json` to their input format.

**Python demo.** Replays a saved RRT-Connect run on one of the four maps `flappy`, `hole`,
`narrow` and `room`. It needs a desktop window and its own environment:

```bash
cd sampling-based-path-finding-main-python
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py --replay outputs/flappy/brrt.json
```

More commands are in [its README](sampling-based-path-finding-main-python/README.md).

**ROS package.** `sampling-based-path-finding-main/` is a ROS 1 (catkin) package based on
[ZJU-FAST-Lab/sampling-based-path-finding](https://github.com/ZJU-FAST-Lab/sampling-based-path-finding).
Its README still mentions helper scripts that are no longer in this repository.
