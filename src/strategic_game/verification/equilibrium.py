from strategic_game.model.base import (
    ActionProfile,
    StrategicGame,
)


def is_pure_nash_equilibrium(
    game: StrategicGame,
    profile: ActionProfile,
) -> bool:
    """Check whether any player gains by switching between 0 and 1."""
    # Check each player's incentive to deviate from their current action
    for player in game.players():

        # Get the current action of the player. either 0 or 1
        current_action = profile[player]
        # Get the current payoff of the player given the profile. either -investment_cost or -penalty * unguarded
        current_payoff = game.payoff(profile, player)
        # Determine the alternative action (the opposite of the current action). if the current action is 0, the alternative is 1, and vice versa.
        alternative = 1 - current_action
        # Create a new profile where the player deviates to the alternative action. This is done by copying the original profile and changing the player's action to the alternative.
        deviated_profile = dict(profile)
        deviated_profile[player] = alternative
        # Calculate the payoff for the player under the deviated profile. This will be either -investment_cost or -penalty * unguarded, depending on the alternative action and the actions of the player's neighbors.
        alternative_payoff = game.payoff(deviated_profile, player)
        # If the alternative payoff is greater than the current payoff, it means the player has an incentive to deviate from their current action. In this case, the function returns False, indicating that the profile is not a pure Nash equilibrium.
        if alternative_payoff > current_payoff:
            return False

    return True