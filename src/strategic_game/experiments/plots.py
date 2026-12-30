from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from strategic_game.experiments.comparison import OUTPUT

FIGURES = Path("results/figures")

GRAPH_TITLES = {
    "regular": "Regular",
    "erdos_renyi": "Erdős–Rényi",
    "barabasi_albert": "Barabási–Albert",
}

# Label, colour and marker of each algorithm.
STYLES = {
    "best_response": ("Best Response", "#257de0", "o"),
    "fictitious_play": ("Fictitious Play", "#f47230", "s"),
    "regret_matching": ("Regret Matching", "#00b894", "^"),
}


def plot_measure(data: pd.DataFrame, measure: str, label: str) -> Figure:
    """Mean of a measure against graph size; bars cover the middle 80%."""
    figure = Figure(figsize=(10, 4), layout="constrained")
    panels = figure.subplots(1, len(GRAPH_TITLES), sharey=True)
    sizes = sorted(data["nodes"].unique())

    for panel, (graph_class, title) in zip(panels, GRAPH_TITLES.items()):
        for index, (algorithm, style) in enumerate(STYLES.items()):
            name, colour, marker = style
            groups = data[
                (data["graph_class"] == graph_class)
                & (data["algorithm"] == algorithm)
            ].groupby("nodes")[measure]

            # Shift the algorithms a little so the bars do not overlap.
            positions = [x + 0.2 * (index - 1) for x in range(len(sizes))]

            panel.vlines(
                positions,
                groups.quantile(0.1),
                groups.quantile(0.9),
                color=colour,
                alpha=0.5,
                linewidth=3,
            )
            panel.plot(
                positions,
                groups.mean(),
                color=colour,
                marker=marker,
                markersize=7,
                linewidth=2,
                label=name,
            )

        panel.set_title(title)
        panel.set_xticks(range(len(sizes)), sizes)
        panel.grid(axis="y", color="#e5e5e5")
        panel.set_axisbelow(True)
        panel.spines[["top", "right"]].set_visible(False)

    panels[0].set_ylabel(label)
    figure.supxlabel("Number of nodes")
    figure.legend(
        *panels[0].get_legend_handles_labels(),
        loc="outside upper center",
        ncols=len(STYLES),
        frameon=False,
    )

    return figure


def save_figures(data: pd.DataFrame, folder: Path = FIGURES) -> None:
    folder.mkdir(parents=True, exist_ok=True)

    data = data.assign(guard_share=data["guards"] / data["nodes"])

    guards = plot_measure(data, "guard_share", "Guards (share of all nodes)")
    guards.axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    guards.savefig(folder / "part1_guards.png", dpi=200)

    rounds = plot_measure(
        data, "last_change", "Last round with a change (log scale)"
    )
    rounds.axes[0].set_yscale("log")
    rounds.axes[0].set_yticks([1, 2, 5, 10, 20, 50, 100, 200])
    rounds.axes[0].yaxis.set_major_formatter("{x:g}")
    rounds.axes[0].minorticks_off()
    rounds.savefig(folder / "part1_rounds.png", dpi=200)


if __name__ == "__main__":
    save_figures(pd.read_csv(OUTPUT))
    print(f"Saved 2 figures to {FIGURES}")
