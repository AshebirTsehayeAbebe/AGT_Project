from pathlib import Path
from random import Random

import pandas as pd

from graphs.generators import GRAPH_CLASSES, generate_graph
from network_security.validator import is_minimal_network_security_set
from strategic_game.algorithms.best_response import best_response_dynamics
from strategic_game.algorithms.fictitious_play import fictitious_play
from strategic_game.algorithms.regret_matching import regret_matching
from strategic_game.model.network_security_game import NetworkSecurityGame
from strategic_game.verification.equilibrium import is_pure_nash_equilibrium

OUTPUT = Path("results/data/part1_comparison.csv")

ALGORITHMS = ("best_response", "fictitious_play", "regret_matching")


def last_change(history) -> int:
    """Last round in which at least one player changed its action."""
    return max(
        (
            round_number
            for round_number in range(1, len(history))
            if history[round_number] != history[round_number - 1]
        ),
        default=0,
    )


def run_algorithms(
    graph,
    seed,
    max_iterations=10000,
    penalty=2,
    investment_cost=1,
    algorithms=ALGORITHMS,
) -> dict:
    """Run the chosen algorithms from the same random starting actions."""
    game = NetworkSecurityGame(graph, penalty, investment_cost)

    # A text seed keeps the start independent of the other draws.
    rng = Random(f"start-{seed}")
    start = {node: rng.randint(0, 1) for node in graph}

    runs = {
        "best_response": lambda: best_response_dynamics(
            game, start, max_iterations=max_iterations
        ),
        "fictitious_play": lambda: fictitious_play(
            game, start, max_iterations=max_iterations
        ),
        "regret_matching": lambda: regret_matching(
            game, start, max_iterations=max_iterations, seed=seed
        ),
    }

    return {algorithm: runs[algorithm]() for algorithm in algorithms}


def measure(game, result) -> dict:
    """The comparison metrics of one run."""
    selected = game.selected_set(result["final_actions"])

    return {
        "settled": not result["max_iterations_reached"],
        "is_pne": is_pure_nash_equilibrium(game, result["final_actions"]),
        "minimal": is_minimal_network_security_set(game.graph, selected),
        "guards": len(selected),
        "rounds": result["iterations"],
        "last_change": last_change(result["history"]),
        "seconds": result["execution_time"],
        "selected_set": " ".join(map(str, sorted(selected))),
    }


def compare_algorithms(
    sizes=(20, 50, 100, 200),
    seeds=range(20),
    max_iterations=10000,
    degree=4,
) -> pd.DataFrame:
    """Run the three algorithms on the same graphs and starting actions."""
    rows = []

    for graph_class in GRAPH_CLASSES:
        for n in sizes:
            for seed in seeds:
                graph = generate_graph(graph_class, n, seed, degree)
                game = NetworkSecurityGame(graph)
                results = run_algorithms(graph, seed, max_iterations)

                for algorithm, result in results.items():
                    rows.append({
                        "graph_class": graph_class,
                        "nodes": n,
                        "edges": graph.number_of_edges(),
                        "seed": seed,
                        "algorithm": algorithm,
                        **measure(game, result),
                    })

    return pd.DataFrame(rows)


def average_table(data: pd.DataFrame) -> pd.DataFrame:
    """Average of each metric over the seeds."""
    columns = [
        "settled", "is_pne", "minimal",
        "guards", "rounds", "last_change", "seconds",
    ]
    groups = data.groupby(["graph_class", "nodes", "algorithm"])

    return groups[columns].mean().round(4)


def main() -> None:
    data = compare_algorithms()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT, index=False)

    print(average_table(data).to_string())
    print(f"\nSaved {len(data)} rows to {OUTPUT}")


if __name__ == "__main__":
    main()