
import networkx as nx

from strategic_game.model.network_security_game import (
    NetworkSecurityGame,
)
from strategic_game.verification.equilibrium import (
    is_pure_nash_equilibrium,
)


def test_minimal_set_is_pne():
    game = NetworkSecurityGame(nx.path_graph(3))

    profile = {0: 0, 1: 1, 2: 0}

    assert is_pure_nash_equilibrium(game, profile)


def test_invalid_profile_is_not_pne():
    game = NetworkSecurityGame(nx.path_graph(3))

    profile = {0: 0, 1: 0, 2: 0}

    assert not is_pure_nash_equilibrium(game, profile)
