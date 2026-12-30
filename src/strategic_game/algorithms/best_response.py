from random import Random
from time import perf_counter

from strategic_game.model.base import (
    ActionProfile,
    StrategicGame,
)


def best_response_dynamics(
    game: StrategicGame,
    initial_actions: ActionProfile | None = None,
    update_order: str = "sequential",
    max_iterations: int = 10000,
    seed: int | None = None,
) -> dict:
    """Players take turns; each switches if the other action pays more."""

    if update_order not in ("sequential", "random"):
        raise ValueError("update_order must be 'sequential' or 'random'")

    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")

    players = game.players()

    if initial_actions is None:
        profile = {
            player: game.actions(player)[0]
            for player in players
        }
    else:
        profile = dict(initial_actions)

    if set(profile) != set(players):
        raise ValueError("Initial profile must contain every player")

    for player in players:
        if profile[player] not in game.actions(player):
            raise ValueError(f"Invalid action for player {player}")

    rng = Random(seed)
    history = [profile.copy()]
    start_time = perf_counter()

    iterations = 0
    terminated_without_improvement = False

    while iterations < max_iterations:
        iterations += 1
        changed = False

        order = list(players)

        if update_order == "random":
            rng.shuffle(order)

        for player in order:
            current_action = profile[player]
            current_payoff = game.payoff(profile, player)

            alternative = 1 - current_action

            changed_profile = profile.copy()
            changed_profile[player] = alternative

            alternative_payoff = game.payoff(changed_profile, player)

            if alternative_payoff > current_payoff:
                profile[player] = alternative
                changed = True

        history.append(profile.copy())

        if not changed:
            terminated_without_improvement = True
            break

    return {
        "final_actions": profile,
        "history": history,
        "iterations": iterations,
        "execution_time": perf_counter() - start_time,
        "terminated_without_improvement": terminated_without_improvement,
        "max_iterations_reached": not terminated_without_improvement,
    }