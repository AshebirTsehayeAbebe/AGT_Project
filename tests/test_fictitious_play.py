from itertools import product

import networkx as nx
import pytest

from network_security.validator import is_minimal_network_security_set
from strategic_game.algorithms.fictitious_play import fictitious_play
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
def test_turn_based_play_ends_in_minimal_set(graph):
    game = NetworkSecurityGame(graph)

    for actions in product((0, 1), repeat=len(graph)):
        result = fictitious_play(
            game,
            dict(zip(graph, actions)),
            max_iterations=300,
        )
        selected = game.selected_set(result["final_actions"])

        assert result["max_iterations_reached"] is False
        assert is_minimal_network_security_set(graph, selected)


def test_simultaneous_play_never_settles_on_one_edge():
    game = NetworkSecurityGame(nx.Graph([("A", "B")]))

    result = fictitious_play(
        game,
        {"A": 0, "B": 0},
        simultaneous=True,
    )

    assert result["max_iterations_reached"] is True

    # A and B always copy each other, so exactly one is never selected.
    assert all(
        profile["A"] == profile["B"]
        for profile in result["history"]
    )