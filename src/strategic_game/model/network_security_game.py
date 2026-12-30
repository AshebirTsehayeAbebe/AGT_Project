from collections.abc import Mapping
from typing import Hashable

import networkx as nx

from strategic_game.model.base import (
    Action,
    ActionProfile,
    Player,
)


class NetworkSecurityGame:
    """Strategic game for the Network Security Set problem."""

    def __init__(
        self,
        graph: nx.Graph,
        penalty: float = 2,
        investment_cost: float = 1,
    ):
        if graph.is_directed() or graph.is_multigraph():
            raise ValueError(
                "Graph must be simple and undirected."
            )

        if nx.number_of_selfloops(graph) > 0:
            raise ValueError("Graph must not contain self-loops.")

        if penalty <= investment_cost or investment_cost <= 0:
            raise ValueError("Require penalty > investment_cost > 0.")

        self.graph = graph.copy()
        self.penalty = penalty
        self.investment_cost = investment_cost
        self._players = tuple(graph.nodes())

    def players(self) -> tuple[Player, ...]:
        return self._players

    def actions(self, player: Player) -> tuple[Action, ...]:
        if player not in self.graph:
            raise ValueError("Unknown player.")

        return (0, 1)

    def _validate_profile(
        self,
        profile: ActionProfile,
    ) -> None:
        if set(profile) != set(self._players):
            raise ValueError(
                "Profile must contain exactly the graph vertices."
            )

        if any(action not in (0, 1) for action in profile.values()):
            raise ValueError("Actions must be binary.")

    def uncovered_edges(self, profile: ActionProfile) -> int:
        self._validate_profile(profile)

        return sum(
            profile[u] == 0 and profile[v] == 0
            for u, v in self.graph.edges()
        )

    def expected_payoff(
        self,
        beliefs: Mapping[Player, float],
        player: Player,
        action: Action,
    ) -> float:
        """Payoff when beliefs[j] is how often neighbour j is selected."""
        if player not in self.graph:
            raise ValueError("Unknown player.")

        if action == 1:
            return -self.investment_cost

        unguarded = 0
        for neighbour in self.graph.neighbors(player):
            unguarded = unguarded + (1 - beliefs[neighbour])

        return -self.penalty * unguarded

    def payoff(
        self,
        profile: ActionProfile,
        player: Player,
    ) -> float:
        return self.expected_payoff(profile, player, profile[player])

    def best_response(
        self,
        profile: ActionProfile,
        player: Player,
    ) -> Action:
        self._validate_profile(profile)

        if player not in self.graph:
            raise ValueError("Unknown player.")

        for neighbour in self.graph.neighbors(player):

            if profile[neighbour] == 0:
                return 1

        return 0

    def potential(self, profile: ActionProfile) -> float:
        self._validate_profile(profile)

        total_investment = sum(profile.values())

        return (
            -self.penalty * self.uncovered_edges(profile)
            -self.investment_cost * total_investment
        )

    def selected_set(self, profile: ActionProfile) -> set[Hashable]:
        self._validate_profile(profile)

        return {
            player
            for player, action in profile.items()
            if action == 1
        }