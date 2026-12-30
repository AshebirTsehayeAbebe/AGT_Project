import networkx as nx

GRAPH_CLASSES = ("regular", "erdos_renyi", "barabasi_albert")


def generate_graph(
    graph_class: str,
    n: int,
    seed: int,
    degree: int = 4,
) -> nx.Graph:
    """Random graph with n nodes and about `degree` neighbours per node."""
    if graph_class == "regular":
        return nx.random_regular_graph(degree, n, seed=seed)

    if graph_class == "erdos_renyi":
        return nx.gnp_random_graph(n, degree / (n - 1), seed=seed)

    if graph_class == "barabasi_albert":
        return nx.barabasi_albert_graph(n, degree // 2, seed=seed)

    raise ValueError(f"Unknown graph class: {graph_class}")