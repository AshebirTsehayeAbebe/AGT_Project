from random import Random
from time import perf_counter

from strategic_game.model.base import ActionProfile
from strategic_game.model.network_security_game import NetworkSecurityGame


def _likelier_actions(guard_probability) -> dict:
    """Guard (1) if the probability of guarding is above one half."""
    actions = {}

    for player in guard_probability:
        if guard_probability[player] > 0.5:
            actions[player] = 1
        else:
            actions[player] = 0

    return actions


def _is_settled(game, profile, guard_probability) -> bool:
    """Check that no player will ever change its likelier action again."""
    for player in game.players():
        action = profile[player]
        beliefs = {}

        for neighbour in game.graph.neighbors(player):
            if profile[neighbour] == action:
                # It will become surer of this action: count it as certain.
                beliefs[neighbour] = action
            else:
                beliefs[neighbour] = guard_probability[neighbour]

        payoff = game.expected_payoff(beliefs, player, action)
        alternative_payoff = game.expected_payoff(beliefs, player, 1 - action)

        if payoff <= alternative_payoff:
            return False

    return True


def regret_matching(
    game: NetworkSecurityGame,
    initial_actions: ActionProfile,
    max_iterations: int = 10000,
    seed: int | None = None,
) -> dict:
    """
    Each player guards with a probability: its share of regret for guarding.

    regrets[player] holds two sums: the regret for not relaxing (0) and
    for not guarding (1). All players update at the same time.
    The history holds the likelier action of each player.
    """

    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")

    players = game.players()

    if set(initial_actions) != set(players):
        raise ValueError("Initial profile must contain every player")

    for player in players:
        if initial_actions[player] not in game.actions(player):
            raise ValueError(f"Invalid initial action for player {player}")

    # Start between 0.5 and 1 for a guard, and between 0 and 0.5 otherwise.
    # Different numbers are needed: equal players would copy each other.
    rng = Random(seed)
    guard_probability = {}

    for player in players:
        guard_probability[player] = (
            initial_actions[player] + rng.random()
        ) / 2

    profile = dict(initial_actions)
    history = [profile]
    regrets = {player: [0.0, 0.0] for player in players}

    start_time = perf_counter()
    settled = False

    for iteration in range(1, max_iterations + 1):

        # First, everybody updates its regret.
        for player in players:
            relax_payoff = game.expected_payoff(guard_probability, player, 0)
            guard_payoff = game.expected_payoff(guard_probability, player, 1)

            probability = guard_probability[player]
            current_payoff = (
                probability * guard_payoff + (1 - probability) * relax_payoff
            )

            regrets[player][0] += max(0, relax_payoff - current_payoff)
            regrets[player][1] += max(0, guard_payoff - current_payoff)

        # Then, everybody updates its probability.
        for player in players:
            total_regret = regrets[player][0] + regrets[player][1]

            # Without any regret, the player keeps its probability.
            if total_regret > 0:
                guard_probability[player] = regrets[player][1] / total_regret

        profile = _likelier_actions(guard_probability)
        history.append(profile)

        settled = _is_settled(game, profile, guard_probability)

        if settled:
            break

    return {
        "final_actions": profile,
        "final_probabilities": guard_probability,
        "history": history,
        "iterations": iteration,
        "execution_time": perf_counter() - start_time,
        "max_iterations_reached": not settled,
    }
