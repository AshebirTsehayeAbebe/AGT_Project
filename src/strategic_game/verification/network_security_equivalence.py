from itertools import product

from strategic_game.model.network_security_game import NetworkSecurityGame
from strategic_game.verification.equilibrium import (
    is_pure_nash_equilibrium,
)
from network_security.validator import (
    is_minimal_network_security_set,
)


def verify_equilibrium_equivalence(
    game: NetworkSecurityGame,
) -> dict:
    players = game.players()

    action_spaces = [
        game.actions(player)
        for player in players
    ]

    equilibria = []
    equilibrium_sets = []

    for actions in product(*action_spaces):
        profile = dict(zip(players, actions))

        if is_pure_nash_equilibrium(game, profile):
            selected = game.selected_set(profile)

            equilibria.append(profile)
            equilibrium_sets.append(selected)

    minimal_security_sets = []

    for actions in product((0, 1), repeat=len(players)):
        selected = {
            player
            for player, action in zip(players, actions)
            if action == 1
        }

        if is_minimal_network_security_set(game.graph, selected):
            minimal_security_sets.append(selected)

    equilibrium_set_values = {
        frozenset(selected)
        for selected in equilibrium_sets
    }

    minimal_set_values = {
        frozenset(selected)
        for selected in minimal_security_sets
    }

    return {
        "equilibria": equilibria,
        "equilibrium_sets": equilibrium_sets,
        "minimal_security_sets": minimal_security_sets,
        "equivalence": equilibrium_set_values == minimal_set_values,
    }