import networkx as nx


def is_network_security_set(G: nx.Graph, S: set) -> bool:
    """
    Check whether S is a Network Security Set.

    A set S is valid if every vertex v is either:
    - Selected (v belongs to S), or
    - All its neighbors belong to S.
    """
    if G.is_directed() or G.is_multigraph():
        raise ValueError("G must be a simple undirected graph.")

    if nx.number_of_selfloops(G) > 0:
        raise ValueError("Self-loops are not allowed.")

    if not S.issubset(G.nodes):
        raise ValueError("S contains vertices not present in G.")

    for v in G.nodes:
        if v not in S and not set(G.neighbors(v)).issubset(S):
            return False

    return True


def is_minimal_network_security_set(G: nx.Graph, S: set) -> bool:
    """
    Check whether S is an inclusion-minimal Network Security Set.

    A valid set is minimal if no selected vertex can be removed
    without violating the Network Security Set property.
    """
    if not is_network_security_set(G, S):
        return False

    for v in S:
        if set(G.neighbors(v)).issubset(S):
            return False

    return True