import pandas as pd

from graphs.generators import GRAPH_CLASSES, generate_graph
from vendor_assignment.assignment import social_welfare
from vendor_assignment.experiment import find_guards, solve


def measure(budgets: dict, vendors: dict, assignment: dict) -> dict:
    """Count the guards with and without a vendor, and the welfare."""
    cheapest = min(vendor["price"] for vendor in vendors.values())
    served = 0
    too_poor = 0
    sold_out = 0

    for guard, budget in budgets.items():
        if assignment[guard] is not None:
            served = served + 1
        elif budget < cheapest:
            too_poor = too_poor + 1
        else:
            sold_out = sold_out + 1

    return {
        "guards": len(budgets),
        "served": served,
        "too_poor": too_poor,
        "sold_out": sold_out,
        "welfare": social_welfare(budgets, vendors, assignment),
    }


def compare_cases(
    number_of_vendors: int, sizes=(20, 50, 100, 200), seeds=range(20)
) -> pd.DataFrame:
    """Solve both cases on the same graphs as in Part One."""
    rows = []

    for graph_class in GRAPH_CLASSES:
        for n in sizes:
            for seed in seeds:
                graph = generate_graph(graph_class, n, seed)
                guards = find_guards(graph, seed)
                budgets, vendors, assignments = solve(
                    guards, number_of_vendors, seed
                )

                for case, assignment in assignments.items():
                    rows.append({
                        "graph_class": graph_class,
                        "nodes": n,
                        "seed": seed,
                        "case": case,
                        **measure(budgets, vendors, assignment),
                    })

    return pd.DataFrame(rows)


def average_table(data: pd.DataFrame, groups: list) -> pd.DataFrame:
    """Average of each number over the networks in each group."""
    columns = ["guards", "served", "too_poor", "sold_out", "welfare"]

    return data.groupby(groups, sort=False)[columns].mean().round(1)