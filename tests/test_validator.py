import networkx as nx
import pytest

from network_security.validator import (
    is_network_security_set,
    is_minimal_network_security_set,
)


def test_valid_minimal_set():
    G = nx.path_graph(5)
    S = {0, 2, 4}

    assert is_network_security_set(G, S)
    assert is_minimal_network_security_set(G, S)


def test_valid_but_not_minimal_set():
    G = nx.path_graph(3)
    S = {0, 1, 2}

    assert is_network_security_set(G, S)
    assert not is_minimal_network_security_set(G, S)


def test_invalid_set():
    G = nx.path_graph(3)
    S = {0}

    assert not is_network_security_set(G, S)
    assert not is_minimal_network_security_set(G, S)


def test_empty_set_for_isolated_graph():
    G = nx.empty_graph(2)
    S = set()

    assert is_network_security_set(G, S)
    assert is_minimal_network_security_set(G, S)


def test_selected_isolated_vertex_is_not_minimal():
    G = nx.empty_graph(2)
    S = {0}

    assert is_network_security_set(G, S)
    assert not is_minimal_network_security_set(G, S)


def test_unknown_vertex():
    G = nx.path_graph(3)

    with pytest.raises(ValueError):
        is_network_security_set(G, {5})


def test_directed_graph_rejected():
    G = nx.DiGraph()
    G.add_edge(0, 1)

    with pytest.raises(ValueError):
        is_network_security_set(G, {0, 1})