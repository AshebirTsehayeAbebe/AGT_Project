import gzip
from html import escape
from io import BytesIO

import ipywidgets as widgets
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from PIL import Image

from strategic_game.experiments.comparison import (
    last_change,
    measure,
    run_algorithms,
)
from strategic_game.experiments.drawings import (
    NAMES,
    draw_network,
    rounds_to_show,
)
from strategic_game.model.network_security_game import NetworkSecurityGame
from strategic_game.verification.equilibrium import is_pure_nash_equilibrium

# Larger networks are solved, but their picture would be unreadable.
MAX_NODES_TO_DRAW = 60

# A longer run plays its first rounds one by one, then jumps to its end.
MAX_ROUNDS_TO_PLAY = 40

MILLISECONDS_PER_ROUND = 1000

LAYOUTS_TO_TRY = 100


def read_graph(name: str, content: bytes) -> nx.Graph:
    """Read an uploaded file as a simple undirected graph."""
    name = name.lower()

    if name.endswith(".gz"):
        name, content = name[:-3], gzip.decompress(content)

    file = BytesIO(content)

    if name.endswith(".graphml"):
        graph = nx.read_graphml(file)
    elif name.endswith(".gml"):
        graph = nx.read_gml(file)
    else:
        graph = nx.read_edgelist(file, data=False)

    # A road is the same in both directions, and counts once.
    return nx.Graph(graph)


def uploaded_file(value) -> tuple[str, bytes]:
    """The name and content of the file in an upload field."""
    if not value:
        raise ValueError("Please choose a graph file.")

    if isinstance(value, dict):  # ipywidgets 7, used by Google Colab
        name, file = next(iter(value.items()))
    else:  # ipywidgets 8
        name, file = value[0]["name"], value[0]

    return name, bytes(file["content"])


def outcome(game, result) -> str:
    """Say in words how a run ended."""
    rounds = result["iterations"]

    if not result["max_iterations_reached"]:
        reached = last_change(result["history"])
        return (
            f"Equilibrium reached in round {reached} "
            f"(confirmed in round {rounds})"
        )

    if is_pure_nash_equilibrium(game, result["final_actions"]):
        return f"Stopped at the limit of {rounds}: equilibrium not confirmed"

    return f"Stopped at the limit of {rounds}: not an equilibrium"


def clearance(graph, positions) -> float:
    """The smallest gap between a node and another node or its edges."""
    points = np.array([positions[node] for node in graph])
    index = {node: i for i, node in enumerate(graph)}
    first, second = np.triu_indices(len(points), k=1)
    # Two circles need twice the room of a circle and a line.
    gaps = [np.linalg.norm(points[first] - points[second], axis=1) / 2]

    for u, v in graph.edges():
        start, end = points[index[u]], points[index[v]]
        others = np.delete(points, [index[u], index[v]], axis=0) - start
        edge = end - start
        # The nearest point of the edge: 0 is its start, 1 is its end.
        nearest = np.clip(others @ edge / max(edge @ edge, 1e-12), 0, 1)
        gaps.append(np.linalg.norm(others - np.outer(nearest, edge), axis=1))

    return min(np.concatenate(gaps), default=np.inf)


def clear_layout(graph) -> dict:
    """The clearest of many layouts, so that no edge hides behind a node."""
    layouts = (
        nx.spring_layout(graph, seed=seed) for seed in range(LAYOUTS_TO_TRY)
    )

    return max(layouts, key=lambda positions: clearance(graph, positions))


def draw_algorithm(game, positions, name, result, rounds) -> list:
    """Draw one algorithm at each of the given rounds."""
    figure = Figure(figsize=(6, 5.5), layout="constrained")
    axis = figure.subplots()
    images = {}

    # An algorithm that stops earlier keeps its final choices.
    shown = [min(number, result["iterations"]) for number in rounds]

    for number in sorted(set(shown)):
        draw_network(
            axis, game.graph, positions,
            f"{name}, round {number}", result["history"][number],
        )
        text, color = "Still playing", "gray"

        if number == result["iterations"]:
            text = outcome(game, result)
            color = "red" if result["max_iterations_reached"] else "green"

        axis.text(
            0.5, -0.03, text, color=color, fontsize=13,
            ha="center", va="top", transform=axis.transAxes,
        )
        file = BytesIO()
        figure.savefig(file, format="png", dpi=70)
        images[number] = Image.open(file).convert("RGB")

    return [images[number] for number in shown]


def side_by_side(images) -> Image.Image:
    """Join pictures of the same height into one."""
    joined = Image.new("RGB", (sum(i.width for i in images), images[0].height))
    left = 0

    for image in images:
        joined.paste(image, (left, 0))
        left += image.width

    return joined


def as_gif(frames) -> bytes:
    """A GIF that plays the frames once and stays on the last one."""
    file = BytesIO()
    frames[0].save(
        file, format="GIF", save_all=True, append_images=frames[1:],
        duration=MILLISECONDS_PER_ROUND,
    )

    return file.getvalue()


class ExperimentForm:
    """The inputs of an experiment, with its simulation right below."""

    def __init__(self):
        def field(kind, value, description):
            return kind(
                value=value,
                description=description,
                style={"description_width": "130px"},
                layout=widgets.Layout(width="95%"),
            )

        self.source = widgets.Dropdown(
            options=[
                ("Regular", "regular"),
                ("Erdős–Rényi", "erdos_renyi"),
                ("Barabási–Albert", "barabasi_albert"),
                ("Upload a file (custom or SNAP)", "upload"),
            ],
            description="Graph source:",
            style={"description_width": "130px"},
            layout=widgets.Layout(width="95%"),
        )
        self.nodes = field(widgets.IntText, 20, "Nodes:")
        self.degree = field(widgets.IntText, 4, "Neighbours:")
        self.probability = field(widgets.FloatText, 0.2, "Edge probability:")
        self.new_edges = field(widgets.IntText, 2, "Edges per new node:")
        self.upload = widgets.FileUpload(
            accept=".txt,.edgelist,.gml,.graphml,.gz",
            description="Choose graph file",
            layout=widgets.Layout(width="95%"),
        )
        self.cost = field(widgets.FloatText, 1, "Investment cost:")
        self.penalty = field(widgets.FloatText, 2, "Security penalty:")
        self.algorithms = {
            key: widgets.Checkbox(True, description=name, indent=False)
            for key, name in NAMES.items()
        }
        self.max_iterations = field(widgets.IntText, 10000, "Max iterations:")
        self.seed = field(widgets.IntText, 12, "Seed:")
        self.button = widgets.Button(
            description="Run experiment", icon="play", button_style="primary"
        )
        self.status = widgets.HTML()
        self.graph_fields = widgets.VBox()

        self.source.observe(self.show_graph_fields, names="value")
        self.button.on_click(self.run)
        self.show_graph_fields()

        column = {
            "width": "50%",
            "border": "1px solid #DCE2EA",
            "padding": "12px",
            "margin": "4px",
        }
        inputs = widgets.HBox([
            widgets.VBox([
                widgets.HTML("<b>Network</b>"),
                self.source,
                self.graph_fields,
                widgets.HTML("<b>Game</b>"),
                self.cost,
                self.penalty,
            ], layout=column),
            widgets.VBox([
                widgets.HTML("<b>Algorithms</b>"),
                *self.algorithms.values(),
                widgets.HTML("<b>Execution</b>"),
                self.max_iterations,
                self.seed,
                self.button,
                self.status,
            ], layout=column),
        ])

        self.size = widgets.HTML()
        self.simulation = widgets.VBox()
        self.view = widgets.VBox([inputs, self.size, self.simulation])

    def show_graph_fields(self, change=None) -> None:
        """Show only the fields that the chosen graph source needs."""
        self.graph_fields.children = {
            "regular": [self.nodes, self.degree],
            "erdos_renyi": [self.nodes, self.probability],
            "barabasi_albert": [self.nodes, self.new_edges],
            "upload": [self.upload],
        }[self.source.value]

    def create_graph(self) -> nx.Graph:
        n, seed = self.nodes.value, self.seed.value

        if self.source.value == "upload":
            return read_graph(*uploaded_file(self.upload.value))

        if self.source.value == "regular":
            degree = self.degree.value

            if not 0 <= degree < n:
                raise ValueError("Neighbours must be fewer than nodes.")

            if n * degree % 2:
                raise ValueError("Nodes x neighbours must be an even number.")

            return nx.random_regular_graph(degree, n, seed=seed)

        if self.source.value == "barabasi_albert":
            return nx.barabasi_albert_graph(n, self.new_edges.value, seed=seed)

        if not 0 <= self.probability.value <= 1:
            raise ValueError("Edge probability must be between 0 and 1.")

        return nx.gnp_random_graph(n, self.probability.value, seed=seed)

    def run(self, button=None) -> None:
        """Run the experiment, or explain what is wrong with the inputs."""
        self.size.value = ""
        self.simulation.children = []
        self.status.value = "Running..."
        self.button.disabled = True

        try:
            self.run_experiment()
            self.status.value = ""
        except Exception as error:
            self.status.value = f"<b>Please check:</b> {escape(str(error))}"
        finally:
            self.button.disabled = False

    def run_experiment(self) -> None:
        chosen = [key for key, box in self.algorithms.items() if box.value]

        if not chosen:
            raise ValueError("Choose at least one algorithm.")

        graph = self.create_graph()

        if len(graph) == 0:
            raise ValueError("The network needs at least one node.")

        game = NetworkSecurityGame(graph, self.penalty.value, self.cost.value)
        results = run_algorithms(
            graph,
            self.seed.value,
            self.max_iterations.value,
            self.penalty.value,
            self.cost.value,
            chosen,
        )
        self.graph = graph
        self.results = results
        edges = graph.number_of_edges()
        self.size.value = (
            f"{len(graph)} nodes, {edges} edges, "
            f"{2 * edges / len(graph):.1f} neighbours per node on average"
        )
        table = widgets.HTML(self.table(game, results))

        if len(graph) > MAX_NODES_TO_DRAW:
            endings = "".join(
                f"<br>{NAMES[algorithm]}: {outcome(game, result)}"
                for algorithm, result in results.items()
            )
            note = widgets.HTML(
                f"No picture: more than {MAX_NODES_TO_DRAW} nodes.{endings}"
            )
            self.simulation.children = [note, table]
        else:
            self.simulate(game, results, table)

    def simulate(self, game, results, table) -> None:
        """Draw every round now, so that the browser plays them alone."""
        positions = clear_layout(game.graph)
        rounds = rounds_to_show(
            [result["history"] for result in results.values()]
        )
        self.size.value += ". Rounds in which nobody changes are skipped."

        if len(rounds) > MAX_ROUNDS_TO_PLAY:
            rounds = [*rounds[:MAX_ROUNDS_TO_PLAY], rounds[-1]]

        columns = [
            draw_algorithm(game, positions, NAMES[algorithm], result, rounds)
            for algorithm, result in results.items()
        ]
        frames = [side_by_side(images) for images in zip(*columns)]
        picture = widgets.Image(value=as_gif(frames), format="gif")
        self.simulation.children = [picture, table]

    def table(self, game, results) -> str:
        """The six metrics, one row per algorithm."""
        rows = []

        for algorithm, result in results.items():
            metrics = measure(game, result)
            rows.append({
                "Algorithm": NAMES[algorithm],
                "Converged": metrics["settled"],
                "Is a PNE": metrics["is_pne"],
                "Is minimal": metrics["minimal"],
                "Iterations": metrics["rounds"],
                "Time (ms)": round(1000 * metrics["seconds"], 2),
                "Guards": metrics["guards"],
                "Selected set": metrics["selected_set"],
            })

        with pd.option_context("display.max_colwidth", 200):
            return pd.DataFrame(rows).to_html(index=False)
