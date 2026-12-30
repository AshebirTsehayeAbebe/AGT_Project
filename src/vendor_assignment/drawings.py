import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D

from strategic_game.experiments.form import MAX_NODES_TO_DRAW, clear_layout
from vendor_assignment.assignment import social_welfare

# Red is kept for "buys nothing". After ten vendors the colors repeat,
# but the vendor's name is always written in the node.
COLORS = [
    "#8ec1f5", "#7fd6a8", "#ffd166", "#f4a6c6", "#c9a27e",
    "#b9a5ee", "#7fdbe0", "#ffa66b", "#c5d86d", "#c4c9d1",
]


def vendor_colors(vendors: dict) -> dict:
    """One color for each vendor."""
    colors = {}

    for number, name in enumerate(vendors):
        colors[name] = COLORS[number % len(COLORS)]

    return colors


def draw_assignment(axis, graph, positions, assignment, colors) -> None:
    """Draw each guard in the color of its vendor."""
    node_colors = []
    labels = {}

    for node in graph:
        if node not in assignment:  # not a guard
            node_colors.append("white")
            labels[node] = f"{node}"
        elif assignment[node] is None:  # a guard that buys nothing
            node_colors.append("tomato")
            labels[node] = f"{node}\nnone"
        else:
            node_colors.append(colors[assignment[node]])
            labels[node] = f"{node}\n{assignment[node]}"

    nx.draw_networkx(
        graph,
        positions,
        ax=axis,
        labels=labels,
        node_color=node_colors,
        edgecolors="black",
        node_size=750,
        font_size=9,
    )
    axis.set_axis_off()


def add_legend(figure, vendors, colors) -> None:
    """Explain the colors below the picture."""
    entries = []

    for name, vendor in vendors.items():
        text = f"{name}: price {vendor['price']}, level {vendor['level']}"
        entries.append((colors[name], text))

    entries.append(("tomato", "guard that buys nothing"))
    entries.append(("white", "not a guard"))
    circles = []

    for color, text in entries:
        circles.append(Line2D(
            [], [], linestyle="", marker="o", markersize=11,
            markerfacecolor=color, markeredgecolor="black", label=text,
        ))

    figure.legend(
        handles=circles, loc="outside lower center", ncols=4, frameon=False
    )


def draw_both_cases(graph, budgets, vendors, assignments) -> None:
    """Unlimited items on the left, limited items on the right."""
    if len(graph) > MAX_NODES_TO_DRAW:
        print(f"No picture: more than {MAX_NODES_TO_DRAW} nodes.")
        return

    positions = clear_layout(graph)
    colors = vendor_colors(vendors)
    figure, axes = plt.subplots(1, 2, figsize=(14, 7), layout="constrained")

    for axis, (case, assignment) in zip(axes, assignments.items()):
        draw_assignment(axis, graph, positions, assignment, colors)
        total = social_welfare(budgets, vendors, assignment)
        axis.set_title(f"{case} items\nsocial welfare {total:.2f}")

    add_legend(figure, vendors, colors)
    plt.show()