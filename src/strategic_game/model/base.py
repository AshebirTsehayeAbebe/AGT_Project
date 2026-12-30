from typing import Hashable, Mapping, Protocol

Player = Hashable
Action = int
ActionProfile = Mapping[Player, Action]


class StrategicGame(Protocol):
    def players(self) -> tuple[Player, ...]:
        ...

    def actions(self, player: Player) -> tuple[Action, ...]:
        ...

    def payoff(self, profile: ActionProfile, player: Player) -> float:
        ...