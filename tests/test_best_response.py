import networkx as nx

from strategic_game.model.network_security_game import (
    NetworkSecurityGame,
)
from strategic_game.algorithms.best_response import (
    best_response_dynamics,
)


def test_best_response_converges_on_path_graph():

    game = NetworkSecurityGame(nx.path_graph(5))

    result = best_response_dynamics(game)

    assert result["terminated_without_improvement"] is True
    assert result["max_iterations_reached"] is False
    assert result["iterations"] > 0
    assert len(result["history"]) >= 2


def test_iteration_limit():

    game = NetworkSecurityGame(nx.path_graph(5))

    initial_actions = {
        node: 0 for node in game.players()
    }

    result = best_response_dynamics(
        game,
        initial_actions=initial_actions,
        max_iterations=1,
    )

    assert result["iterations"] == 1
    assert result["terminated_without_improvement"] is False
    assert result["max_iterations_reached"] is True


def test_random_update_order():

    game = NetworkSecurityGame(nx.path_graph(5))

    result = best_response_dynamics(
        game,
        update_order="random",
        seed=42,
    )

    assert result["terminated_without_improvement"] is True
    assert result["max_iterations_reached"] is False


def test_invalid_update_order():

    game = NetworkSecurityGame(nx.path_graph(5))

    try:
        best_response_dynamics(
            game,
            update_order="invalid",
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")


def test_isolated_graph():

    game = NetworkSecurityGame(nx.empty_graph(3))

    result = best_response_dynamics(game)

    assert result["terminated_without_improvement"] is True
    assert result["max_iterations_reached"] is False

    assert result["final_actions"] == {
        0: 0,
        1: 0,
        2: 0,
    }