import time


def prune_dominating_set(
    graph: dict[int, set[int]],
    selected_nodes: list[int],
) -> tuple[list[int], float]:
    """
    Remove redundant nodes from a feasible dominating set.

    A selected node is removed if the remaining selected nodes still cover
    all vertices.

    Parameters
    ----------
    graph : dict[int, set[int]]
        Closed-neighborhood graph representation.
    selected_nodes : list[int]
        Feasible dominating set.

    Returns
    -------
    pruned_nodes : list[int]
        Reduced dominating set after pruning redundant nodes.
    elapsed : float
        Execution time in seconds.
    """
    start = time.time()

    selected = set(selected_nodes)
    n = len(graph)

    # Coverage count: number of selected nodes covering each vertex
    cover_count = [0] * n
    for node in selected:
        for v in graph[node]:
            cover_count[v] += 1

    # Remove least "useful" nodes first (small neighborhoods)
    removal_order = sorted(selected, key=lambda i: len(graph[i]))

    for node in removal_order:
        # Check if all vertices covered by this node
        # are still covered by other selected nodes
        can_remove = True
        for v in graph[node]:
            if cover_count[v] <= 1:
                can_remove = False
                break

        if can_remove:
            selected.remove(node)
            for v in graph[node]:
                cover_count[v] -= 1

    elapsed = time.time() - start
    return sorted(selected), elapsed