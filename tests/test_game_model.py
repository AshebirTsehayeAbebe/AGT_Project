
import networkx as nx
import pytest

from strategic_game.model.network_security_game import (
    NetworkSecurityGame,
)


def test_game_players_and_actions():
    game = NetworkSecurityGame(nx.path_graph(3))

    assert game.players() == (0, 1, 2)
    assert game.actions(0) == (0, 1)


def test_uncovered_edges():
    game = NetworkSecurityGame(nx.path_graph(3))

    profile = {0: 0, 1: 0, 2: 0}

    assert game.uncovered_edges(profile) == 2


def test_payoff():
    game = NetworkSecurityGame(
        nx.path_graph(3),
        penalty=2,
        investment_cost=1,
    )

    profile = {0: 0, 1: 0, 2: 0}

    assert game.payoff(profile, 0) == -2


def test_best_response():
    game = NetworkSecurityGame(nx.path_graph(3))

    profile = {0: 0, 1: 0, 2: 0}

    assert game.best_response(profile, 0) == 1


def test_potential():
    game = NetworkSecurityGame(nx.path_graph(3))

    profile = {0: 0, 1: 1, 2: 0}

    assert game.potential(profile) == -1


def test_invalid_parameters():
    with pytest.raises(ValueError):
        NetworkSecurityGame(
            nx.path_graph(3),
            penalty=1,
            investment_cost=1,
        )
