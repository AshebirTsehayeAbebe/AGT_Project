from time import perf_counter

from strategic_game.model.base import ActionProfile
from strategic_game.model.network_security_game import NetworkSecurityGame


def _advantage(game, beliefs, player, action) -> float:
    """How much better this action is than the other one."""
    return (
        game.expected_payoff(beliefs, player, action)
        - game.expected_payoff(beliefs, player, 1 - action)
    )

def _is_settled(game, profile, beliefs, margin) -> bool:
    """Check that no player will ever change again."""
    for player in game.players():
        action = profile[player]
        # Best against what the neighbours do now.
        if _advantage(game, profile, player, action) < 0:
            return False
        # Best against the past, with a small safety margin.
        if _advantage(game, beliefs, player, action) < margin:
            return False
    return True

def fictitious_play(
    game: NetworkSecurityGame,
    initial_actions: ActionProfile,
    max_iterations: int = 1000,
    simultaneous: bool = False,
) -> dict:
    """
    Each player reacts to how often each neighbour was a guard so far.

    Players take turns. simultaneous=True makes them all move at once,
    which may never settle.
    """
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")

    players = game.players()

    if set(initial_actions) != set(players):
        raise ValueError("Initial profile must contain every player")

    profile = dict(initial_actions)

    for player in players:
        if profile[player] not in game.actions(player):
            raise ValueError(f"Invalid initial action for player {player}")

    # The starting choices are the first observation.
    history = [profile.copy()]
    times_selected = profile.copy()
    beliefs = profile.copy()

    start_time = perf_counter()
    settled = False

    for iteration in range(1, max_iterations + 1):

        # Taking turns: a player sees the updates made before it.
        if simultaneous:
            observed = beliefs.copy()
        else:
            observed = beliefs

        for player in players:
            current_action = profile[player]
            alternative = 1 - current_action

            current_payoff = game.expected_payoff(
                observed, player, current_action
            )
            alternative_payoff = game.expected_payoff(
                observed, player, alternative
            )

            # 1e-9 ignores tiny rounding errors, so a tie changes nothing.
            if alternative_payoff > current_payoff + 1e-9:
                profile[player] = alternative

            times_selected[player] += profile[player]
            beliefs[player] = times_selected[player] / (iteration + 1)

        history.append(profile.copy())

        margin = game.investment_cost / (iteration + 1)
        settled = _is_settled(game, profile, beliefs, margin)

        if settled:
            break

    return {
        "final_actions": profile,
        "history": history,
        "iterations": iteration,
        "execution_time": perf_counter() - start_time,
        "max_iterations_reached": not settled,
    }
