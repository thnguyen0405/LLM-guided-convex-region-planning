# Motion Planning via Sampling over LLM-Inferred Critical Convex Regions

Splits a 2D map into convex regions, labels them with geometry code, and asks a small local
LLM to score which regions a sampling-based planner should explore first. Specialized project, HCMUT.

```
map -> convex regions -> region graph -> labels -> LLM scores
```

The scores are not connected to the planner yet, and their correctness has not been tested.

## Setup (once)

Requires Python 3.10+ and [Ollama](https://ollama.com/).

```bash
cd convex-region-graph
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull qwen3:4b-instruct
```

## Demo

Start Ollama, then:

```bash
cd convex-region-graph
source .venv/bin/activate
python score_compact.py --maps hole
```

Open the results in `outputs/hole/`:

- `graph.svg`: convex regions and region graph
- `llm_scores.png`: map colored by LLM score (darker = higher priority)
- `llm_scores.json`: score of every region

Other maps: any folder name in `research/data/`, such as `narrow`, `flappy`, `u_shaped`,
`clustering` or `room`.

No Ollama? `python prepare_scoring_data.py --map hole` creates the regions, graph and labels only.

## Credits

The ROS 1 planners in `sampling-based-path-finding-main/` are based on
[ZJU-FAST-Lab/sampling-based-path-finding](https://github.com/ZJU-FAST-Lab/sampling-based-path-finding).
