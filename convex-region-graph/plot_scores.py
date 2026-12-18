"""Color each convex region by its first LLM score.

score_compact.py calls save_map() after scoring, so outputs/<map>/llm_scores.png is
normally created without running this file. To draw the images again:

    python plot_scores.py hole narrow room
    python plot_scores.py --all
    python plot_scores.py --grid hole narrow flappy u_shaped clustering room

--grid writes one overview to outputs/llm_scores_overview.png.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon

HERE = Path(__file__).resolve().parent
RAMP = LinearSegmentedColormap.from_list("score", [(0, "#FFFBF6"), (0.5, "#FBDDBF"), (0.8, "#F0A465"), (1, "#8A3206")])
NORM = Normalize(0, 1)
INK, MUTED, WALL, ROUTE = "#1A1A2E", "#6B6B80", "#4A4A55", "#3F3FD1"
HIGH = 0.85
NUMBERS_UP_TO = 20  # write the scores on maps with at most this many regions
OUTPUTS = HERE / "outputs"


def load(name):
    folder = OUTPUTS / name
    labeled = json.loads((folder / "query_labeled_data_llm_01.json").read_text(encoding="utf-8"))
    world = json.loads((HERE / "research" / "data" / name / "map.json").read_text(encoding="utf-8"))["map"]
    regions = json.loads((folder / "llm_scores.json").read_text(encoding="utf-8"))["regions"]
    return labeled, world, {r["id"]: r["score"] for r in regions}


def draw(ax, name, data, high, numbers):
    labeled, world, scores = data
    center = {}
    for region in labeled["regions"]:
        value = scores.get(region["id"])
        center[region["id"]] = region["centroid"]
        top = value is not None and value >= high
        ax.add_patch(Polygon(region["polygon"], closed=True, lw=1.5 if top else 0.4,
                             facecolor="white" if value is None else RAMP(NORM(value)),
                             edgecolor=INK if top else "#B9AFA6", zorder=2.5 if top else 2, joinstyle="round"))
    for obstacle in world.get("obstacles", []):
        ax.add_patch(Polygon(obstacle, closed=True, facecolor=WALL, edgecolor="none", zorder=3))
    ax.add_patch(Polygon(world["boundary"], closed=True, fill=False, edgecolor=WALL, lw=1.2, zorder=4))

    # Lowest-cost region sequence: centroid -> portal midpoint -> centroid.
    middle = {}
    for c in labeled["connections"]:
        middle[frozenset((c["source"], c["target"]))] = c["safe_portal_midpoint"]
    if labeled["sequences"]:
        route = labeled["sequences"][0]["regions"]
        points = [world["start"]]
        for a, b in zip(route, route[1:]):
            if a != route[0]:
                points.append(center[a])
            points.append(middle[frozenset((a, b))])
        points.append(world["goal"])
        ax.plot(*zip(*points), color="white", lw=3.2, zorder=5, solid_joinstyle="round")
        ax.plot(*zip(*points), color=ROUTE, lw=1.6, zorder=6, solid_joinstyle="round")
    for (x, y), marker, size in ((world["start"], "o", 7), (world["goal"], "*", 12)):
        ax.plot(x, y, marker, ms=size, mfc=ROUTE, mec="white", mew=1, zorder=8, clip_on=False)

    if numbers:
        for region in labeled["regions"]:
            value = scores.get(region["id"])
            if value is not None:
                x, y = region["centroid"]
                ax.text(x, y, f"{value:.2f}", ha="center", va="center", fontsize=7.5, color=INK, zorder=9,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.axis("off")
    values = [scores[r["id"]] for r in labeled["regions"] if scores.get(r["id"]) is not None]
    count = sum(v >= high for v in values)
    ax.set_title(f"{name.replace('u_shaped', 'U-shaped').replace('_', ' ')}: {count} of {len(values)} high",
                 fontsize=10, color=INK)


def legend(fig, high, **where):
    fig.legend(handles=[
        Patch(facecolor=RAMP(0.95), edgecolor=INK, lw=1.5, label=f"high score ($p_R \\geq {high:.2f}$)"),
        Patch(facecolor=WALL, label="obstacle"),
        Line2D([], [], color=ROUTE, lw=1.8, label="lowest-cost sequence"),
        Line2D([], [], marker="o", ls="", color=ROUTE, ms=6, label="start"),
        Line2D([], [], marker="*", ls="", color=ROUTE, ms=10, label="goal"),
    ], frameon=False, fontsize=9, **where)


def color_bar(fig, axes):
    bar = fig.colorbar(ScalarMappable(NORM, RAMP), ax=axes, shrink=0.75, aspect=30, label="first LLM score $p_R$")
    bar.outline.set_visible(False)


def save_map(name, high=HIGH):
    """Write outputs/<map>/llm_scores.png and return its path."""
    data = load(name)
    fig, ax = plt.subplots(figsize=(6.4, 5.6), layout="constrained")
    draw(ax, name, data, high, numbers=len(data[0]["regions"]) <= NUMBERS_UP_TO)
    color_bar(fig, ax)
    legend(fig, high, loc="outside lower center", ncols=3)
    target = OUTPUTS / name / "llm_scores.png"
    fig.savefig(target, dpi=200)
    plt.close(fig)
    return target


def save_grid(names, high=HIGH, columns=3, target=None):
    rows = -(-len(names) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(3.1 * columns, 3.0 * rows + 0.6),
                             squeeze=False, layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for ax, name in zip(axes.flat, names):
        draw(ax, name, load(name), high, numbers=False)
    color_bar(fig, axes)
    legend(fig, high, loc="outside lower center", ncols=5)
    target = target or OUTPUTS / "llm_scores_overview.png"
    fig.savefig(target, dpi=200)
    plt.close(fig)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("maps", nargs="*")
    parser.add_argument("--all", action="store_true", help="every map that has llm_scores.json")
    parser.add_argument("--grid", action="store_true", help="all given maps in one image")
    parser.add_argument("--high", type=float, default=HIGH, help="outline regions at or above this score")
    args = parser.parse_args()
    names = sorted(p.parent.name for p in OUTPUTS.glob("*/llm_scores.json")) if args.all else args.maps
    if not names:
        parser.error("give at least one map name, or --all")
    if args.grid:
        print(save_grid(names, args.high))
    else:
        for name in names:
            print(save_map(name, args.high))


if __name__ == "__main__":
    main()
