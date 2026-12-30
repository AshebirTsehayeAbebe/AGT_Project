from pathlib import Path

import networkx as nx
from matplotlib.animation import PillowWriter
from matplotlib.figure import Figure

from graphs.generators import generate_graph
from strategic_game.experiments.comparison import run_algorithms

FIGURES = Path("results/figures")

NAMES = {
    "best_response": "Best Response",
    "fictitious_play": "Fictitious Play",
    "regret_matching": "Regret Matching",
}

# The 20-node graphs with seed 12 in the comparison CSV.
NODES = 20
SEED = 12

# Layout seeds chosen so that no edge passes through another node.
LAYOUT_SEEDS = {"regular": 86, "erdos_renyi": 32, "barabasi_albert": 202}


def draw_network(axis, graph, positions, title, profile=None) -> None:
    """Draw guards in red and unguarded edges in thick orange."""
    guards = {node for node in graph if profile and profile[node] == 1}
    unguarded = [
        profile is not None and u not in guards and v not in guards
        for u, v in graph.edges()
    ]

    if profile is not None:
        title += f"\n{len(guards)} guards, {sum(unguarded)} unguarded edges"

    axis.clear()
    nx.draw_networkx(
        graph,
        positions,
        ax=axis,
        node_color=["red" if node in guards else "white" for node in graph],
        edgecolors="black",
        edge_color=["orange" if edge else "black" for edge in unguarded],
        width=[3 if edge else 1 for edge in unguarded],
        node_size=300,
        font_size=10,
    )
    axis.set_axis_off()
    axis.set_title(title)


def rounds_to_show(histories) -> list:
    """Round 0, each round with a change, and the last round of each run."""
    rounds = [0]

    for number in range(1, max(len(history) for history in histories)):
        for history in histories:
            if number >= len(history):
                continue

            changed = history[number] != history[number - 1]

            if changed or number == len(history) - 1:
                rounds.append(number)
                break

    return rounds


def save_animation(graph, positions, history, title, path) -> None:
    """Save a GIF with one frame per second; unchanged rounds are skipped."""
    figure = Figure(figsize=(7, 5.5), layout="constrained")
    axis = figure.subplots()
    writer = PillowWriter(fps=1)

    with writer.saving(figure, path, dpi=100):
        for round_number in rounds_to_show([history]):
            draw_network(
                axis, graph, positions,
                f"{title}, round {round_number}", history[round_number],
            )
            writer.grab_frame()


def save_drawings(graph, name, seed=0, layout_seed=0, folder=FIGURES) -> None:
    """Save the network with its three results, and one GIF per algorithm."""
    folder.mkdir(parents=True, exist_ok=True)
    positions = nx.spring_layout(graph, seed=layout_seed)

    figure = Figure(figsize=(12, 10), layout="constrained")
    axes = figure.subplots(2, 2).flat
    draw_network(
        next(axes), graph, positions,
        f"The network\n{len(graph)} nodes, {graph.number_of_edges()} edges",
    )

    for axis, (algorithm, result) in zip(
        axes, run_algorithms(graph, seed).items()
    ):
        title = NAMES[algorithm]
        draw_network(
            axis, graph, positions,
            f"{title}, after {result['iterations']} rounds",
            result["final_actions"],
        )
        save_animation(
            graph, positions, result["history"], title,
            folder / f"{name}_{algorithm}.gif",
        )

    figure.savefig(folder / f"{name}_network.png", dpi=150)


if __name__ == "__main__":
    for graph_class, layout_seed in LAYOUT_SEEDS.items():
        save_drawings(
            generate_graph(graph_class, NODES, SEED),
            graph_class,
            seed=SEED,
            layout_seed=layout_seed,
        )

    print(f"Saved 3 pictures and 9 animations to {FIGURES}")
