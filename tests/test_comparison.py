import pytest

from graphs.generators import GRAPH_CLASSES, generate_graph
from strategic_game.experiments.comparison import (
    compare_algorithms,
    last_change,
)


@pytest.mark.parametrize("graph_class", GRAPH_CLASSES)
def test_same_seed_gives_same_graph(graph_class):
    first = generate_graph(graph_class, n=20, seed=1)
    second = generate_graph(graph_class, n=20, seed=1)

    assert len(first) == 20
    assert set(first.edges()) == set(second.edges())


def test_regular_graph_has_equal_degrees():
    graph = generate_graph("regular", n=20, seed=1)

    assert all(degree == 4 for _, degree in graph.degree())


def test_last_change():
    assert last_change([{0: 0}, {0: 1}, {0: 1}]) == 1
    assert last_change([{0: 0}, {0: 0}]) == 0


def test_comparison_is_complete_and_repeatable():
    first = compare_algorithms(sizes=(10,), seeds=range(2))
    second = compare_algorithms(sizes=(10,), seeds=range(2))

    # 3 graph classes x 1 size x 2 seeds x 3 algorithms.
    assert len(first) == 18
    assert first["settled"].all()
    assert first["is_pne"].all()
    assert first["minimal"].all()
    assert (first["selected_set"].str.split().str.len() == first["guards"]).all()
    assert first.drop(columns="seconds").equals(
        second.drop(columns="seconds")
    )