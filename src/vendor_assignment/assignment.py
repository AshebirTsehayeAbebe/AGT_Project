import networkx as nx

# The flow solver needs whole-number costs, so 9.8 becomes 9800000.
SCALE = 10**6


def utility(budget: int, vendor: dict) -> float:
    """Security level, plus the share of the budget that is saved."""
    return vendor["level"] + (1 - vendor["price"] / budget)


def assign_unlimited(budgets: dict, vendors: dict) -> dict:
    """Every guard takes its best affordable vendor."""
    assignment = {}

    for guard, budget in budgets.items():
        best_vendor = None
        best_utility = 0  # buying nothing gives 0

        for name, vendor in vendors.items():
            if vendor["price"] <= budget:
                value = utility(budget, vendor)

                if value > best_utility:
                    best_vendor = name
                    best_utility = value

        assignment[guard] = best_vendor

    return assignment


def assign_limited(budgets: dict, vendors: dict) -> dict:
    """Best total utility when each vendor has a limited number of items."""
    network = nx.DiGraph()

    # Every guard sends one unit of flow from s to t.
    network.add_node("s", demand=-len(budgets))
    network.add_node("t", demand=len(budgets))

    for guard, budget in budgets.items():
        network.add_edge("s", ("guard", guard), capacity=1, weight=0)

        # The direct edge to t means that the guard buys nothing.
        network.add_edge(("guard", guard), "t", capacity=1, weight=0)

        for name, vendor in vendors.items():
            if vendor["price"] <= budget:
                cost = -round(utility(budget, vendor) * SCALE)
                network.add_edge(
                    ("guard", guard), ("vendor", name),
                    capacity=1, weight=cost,
                )

    for name, vendor in vendors.items():
        network.add_edge(
            ("vendor", name), "t", capacity=vendor["items"], weight=0
        )

    flow = nx.min_cost_flow(network)

    # A guard buys from the vendor that receives its unit of flow.
    assignment = {}

    for guard in budgets:
        assignment[guard] = None

        for name in vendors:
            if flow[("guard", guard)].get(("vendor", name), 0) == 1:
                assignment[guard] = name

    return assignment


def social_welfare(budgets: dict, vendors: dict, assignment: dict) -> float:
    """Sum of the utilities; a guard without a vendor adds 0."""
    total = 0

    for guard, name in assignment.items():
        if name is not None:
            total = total + utility(budgets[guard], vendors[name])

    return total