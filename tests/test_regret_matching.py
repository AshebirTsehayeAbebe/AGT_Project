import networkx as nx
import pytest

from network_security.validator import is_minimal_network_security_set
from strategic_game.algorithms.regret_matching import regret_matching
from strategic_game.model.network_security_game import NetworkSecurityGame


@pytest.mark.parametrize(
    "graph",
    [
        nx.path_graph(2),
        nx.path_graph(5),
        nx.cycle_graph(4),
        nx.complete_graph(4),
        nx.star_graph(4),
        nx.empty_graph(3),
    ],
)
def test_settled_runs_end_in_minimal_set(graph):
    game = NetworkSecurityGame(graph)
    start = {node: 0 for node in graph}

    for seed in range(20):
        result = regret_matching(game, start, seed=seed)
        selected = game.selected_set(result["final_actions"])

        assert result["max_iterations_reached"] is False
        assert is_minimal_network_security_set(graph, selected)


def test_first_round_on_one_edge():
    game = NetworkSecurityGame(nx.Graph([("A", "B")]))

    result = regret_matching(game, {"A": 0, "B": 0}, max_iterations=1)

    # Only "guard" has positive regret, so both must choose it.
    assert result["final_actions"] == {"A": 1, "B": 1}
    assert result["max_iterations_reached"] is True


def test_same_seed_gives_same_run():
    game = NetworkSecurityGame(nx.cycle_graph(5))
    start = {node: 0 for node in game.players()}

    first = regret_matching(game, start, seed=7)
    second = regret_matching(game, start, seed=7)

    assert first["history"] == second["history"]