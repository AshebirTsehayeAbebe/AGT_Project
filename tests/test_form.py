import gzip
import re
from io import BytesIO
from types import SimpleNamespace

import networkx as nx
import pytest
from PIL import Image

from strategic_game.algorithms.best_response import best_response_dynamics
from strategic_game.algorithms.fictitious_play import fictitious_play
from strategic_game.experiments.comparison import compare_algorithms
from strategic_game.experiments.form import (
    ExperimentForm,
    clear_layout,
    clearance,
    outcome,
    read_graph,
    uploaded_file,
)
from strategic_game.model.network_security_game import NetworkSecurityGame


def upload(form, name, content):
    form.source.value = "upload"
    form.upload = SimpleNamespace(value=({"name": name, "content": content},))


@pytest.mark.parametrize(
    "source", ["regular", "erdos_renyi", "barabasi_albert"]
)
def test_simulation_plays_every_round_once(source):
    form = ExperimentForm()
    form.source.value = source
    form.run()

    picture, table = form.simulation.children
    animation = Image.open(BytesIO(picture.value))

    # The whole numbers in the table are iterations and guards, in turns.
    numbers = [int(n) for n in re.findall(r"<td>(\d+)</td>", table.value)]

    assert "20 nodes" in form.size.value
    assert table.value.count("<tr") == 4

    # Without a loop instruction, the browser stays on the last picture.
    assert "loop" not in animation.info
    assert animation.n_frames == max(numbers[::2]) + 1


def test_clearance_finds_an_edge_behind_a_node():
    graph = nx.Graph([("A", "B")])
    graph.add_node("C")
    hidden = {"A": (0, 0), "B": (2, 0), "C": (1, 0)}
    clear = {"A": (0, 0), "B": (2, 0), "C": (1, 1)}

    assert clearance(graph, hidden) == 0
    assert clearance(graph, clear) == pytest.approx(2 ** 0.5 / 2)


def test_layout_of_the_default_network_is_clear():
    graph = nx.random_regular_graph(4, 20, seed=12)

    # A node is drawn with a radius of about 0.05.
    assert clearance(graph, clear_layout(graph)) > 0.05


def test_outcome_says_how_the_run_ended():
    graph = nx.path_graph(2)
    game = NetworkSecurityGame(graph)
    start = {0: 0, 1: 0}

    # All at once, two neighbours copy each other forever.
    endless = fictitious_play(
        game, start, max_iterations=5, simultaneous=True
    )
    settled = best_response_dynamics(game, start)

    assert "not an equilibrium" in outcome(game, endless)
    assert "Equilibrium reached in round 1" in outcome(game, settled)


def test_iteration_limit_is_shown():
    form = ExperimentForm()
    form.max_iterations.value = 1
    form.run()

    assert "False" in form.simulation.children[-1].value


def test_long_run_is_shortened(monkeypatch):
    monkeypatch.setattr(
        "strategic_game.experiments.form.MAX_ROUNDS_TO_PLAY", 5
    )
    form = ExperimentForm()
    form.run()

    picture, table = form.simulation.children

    # Rounds 0 to 4, and the last round.
    assert Image.open(BytesIO(picture.value)).n_frames == 6


def test_large_network_has_no_picture():
    form = ExperimentForm()
    form.nodes.value = 100
    form.run()
    note, table = form.simulation.children

    assert note.value.count("Equilibrium reached") == 3
    assert table.value.count("<tr") == 4


def test_form_gives_the_same_result_as_the_comparison():
    form = ExperimentForm()
    form.run()

    row = compare_algorithms(sizes=(20,), seeds=[12]).iloc[0]

    assert row["selected_set"] in form.simulation.children[-1].value


def test_any_number_of_neighbours_and_chosen_algorithms():
    form = ExperimentForm()
    form.degree.value = 7
    form.algorithms["regret_matching"].value = False
    form.run()

    assert "70 edges" in form.size.value
    assert "Regret Matching" not in form.simulation.children[-1].value


def test_uploaded_edge_list():
    form = ExperimentForm()
    upload(form, "roads.txt", b"# comment\nA B 5\nB A 5\nB C 1\n")
    form.run()

    assert "3 nodes, 2 edges" in form.size.value


def test_upload_of_both_widget_versions_is_read():
    version_7 = {"a.txt": {"metadata": {}, "content": b"1 2"}}
    version_8 = ({"name": "a.txt", "content": memoryview(b"1 2")},)

    assert uploaded_file(version_7) == ("a.txt", b"1 2")
    assert uploaded_file(version_8) == ("a.txt", b"1 2")


def test_empty_file_is_explained():
    form = ExperimentForm()
    upload(form, "empty.txt", b"")
    form.run()

    assert "at least one node" in form.status.value


def test_compressed_file_is_read():
    graph = read_graph("snap.txt.gz", gzip.compress(b"1 2\n2 3\n"))

    assert graph.number_of_edges() == 2


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("nodes", 0, "Please check"),
        ("degree", 25, "fewer than nodes"),
        ("cost", 2, "penalty"),
        ("max_iterations", 0, "max_iterations"),
    ],
)
def test_wrong_input_is_explained(field, value, message):
    form = ExperimentForm()
    getattr(form, field).value = value
    form.run()

    assert message in form.status.value
    assert form.simulation.children == ()
    assert form.button.disabled is False
