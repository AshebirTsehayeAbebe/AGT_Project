import networkx as nx

from strategic_game.model.network_security_game import (
    NetworkSecurityGame,
)
from strategic_game.verification.network_security_equivalence import (
    verify_equilibrium_equivalence,
)


def test_exhaustive_equivalence():
    game = NetworkSecurityGame(nx.path_graph(5))

    result = verify_equilibrium_equivalence(game)

    assert result["equivalence"] is True
    assert len(result["equilibria"]) == 4
    assert len(result["equilibrium_sets"]) == 4
    assert len(result["minimal_security_sets"]) == 4

    equilibrium_sets = {
        frozenset(selected)
        for selected in result["equilibrium_sets"]
    }

    minimal_security_sets = {
        frozenset(selected)
        for selected in result["minimal_security_sets"]
    }

    assert equilibrium_sets == minimal_security_sets