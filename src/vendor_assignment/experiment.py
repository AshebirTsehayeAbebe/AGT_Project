from math import ceil
from random import Random

from strategic_game.experiments.comparison import run_algorithms
from vendor_assignment.assignment import assign_limited, assign_unlimited


def find_guards(graph, seed: int, algorithm: str = "best_response") -> list:
    """The minimal set that one algorithm of Part One finds."""
    results = run_algorithms(graph, seed, algorithms=(algorithm,))
    actions = results[algorithm]["final_actions"]

    return [node for node in graph if actions[node] == 1]


def random_budgets(guards: list, rng: Random) -> dict:
    """One budget from 1 to 100 for each guard."""
    budgets = {}

    for guard in guards:
        budgets[guard] = rng.randint(1, 100)

    return budgets


def random_vendors(
    number_of_vendors: int, number_of_guards: int, rng: Random
) -> dict:
    """Vendors V1, V2, ... with a random price and security level."""
    if number_of_vendors < 1:
        raise ValueError("There must be at least one vendor.")

    # Our choice: together, the vendors have about one item per guard.
    items = ceil(number_of_guards / number_of_vendors)
    vendors = {}

    for number in range(1, number_of_vendors + 1):
        vendors[f"V{number}"] = {
            "price": rng.randint(1, 100),
            "level": rng.randint(1, 10),
            "items": items,
        }

    return vendors


def solve(guards: list, number_of_vendors: int, seed: int) -> tuple:
    """Draw the budgets and vendors, and solve both cases."""
    rng = Random(f"market-{seed}")
    budgets = random_budgets(guards, rng)
    vendors = random_vendors(number_of_vendors, len(guards), rng)

    assignments = {
        "unlimited": assign_unlimited(budgets, vendors),
        "limited": assign_limited(budgets, vendors),
    }

    return budgets, vendors, assignments