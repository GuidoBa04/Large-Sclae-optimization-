import time


def merge_core_only_cluster_solutions(cluster_results: dict[int, dict]) -> set[int]:
    """
    Merge all local core-only selected nodes into one global set.

    Parameters
    ----------
    cluster_results : dict[int, dict]
        Results of local cluster solves.

    Returns
    -------
    set[int]
        Global merged set of selected core nodes.
    """
    merged_selected = set()

    for k in sorted(cluster_results):
        result = cluster_results[k]
        if result["status"] == "ok":
            merged_selected.update(result["selected_global_core_only"])

    return merged_selected


def get_covered_nodes(
    graph: dict[int, set[int]],
    selected_nodes,
) -> set[int]:
    """
    Return the set of nodes covered by the selected nodes.
    """
    covered = set()
    for node in selected_nodes:
        covered.update(graph[node])
    return covered


def check_cover(
    graph: dict[int, set[int]],
    selected_nodes,
) -> tuple[bool, int, int]:
    """
    Check whether all nodes are covered.

    Returns
    -------
    ok : bool
        True if all nodes are covered.
    n_covered : int
        Number of covered nodes.
    n_total : int
        Total number of nodes.
    """
    n_total = len(graph)
    covered = get_covered_nodes(graph, selected_nodes)
    n_covered = len(covered)
    return n_covered == n_total, n_covered, n_total


def check_cover_flexible(
    graph: dict[int, set[int]],
    selected_nodes,
) -> tuple[bool, int, int, set[int]]:
    """
    Return a robust coverage check with uncovered nodes.

    Always returns:
        ok, n_covered, n_total, uncovered
    """
    ok, n_covered, n_total = check_cover(graph, selected_nodes)
    covered = get_covered_nodes(graph, selected_nodes)
    uncovered = set(graph.keys()) - covered
    return ok, n_covered, n_total, uncovered


def greedy_repair_dominating_set(
    graph: dict[int, set[int]],
    initial_selected=None,
) -> set[int]:
    """
    Greedy global repair:
    add nodes until all nodes are covered.

    At each step, choose the node that covers the largest number
    of currently uncovered nodes.
    """
    if initial_selected is None:
        selected = set()
    else:
        selected = set(initial_selected)

    all_nodes = set(graph.keys())
    covered = get_covered_nodes(graph, selected)
    uncovered = all_nodes - covered

    while uncovered:
        best_node = None
        best_gain = -1

        for candidate in graph:
            gain = len(graph[candidate] & uncovered)
            if gain > best_gain:
                best_gain = gain
                best_node = candidate

        if best_node is None or best_gain <= 0:
            raise RuntimeError(
                "Repair failed: no candidate can cover remaining uncovered nodes."
            )

        selected.add(best_node)
        covered.update(graph[best_node])
        uncovered = all_nodes - covered

    return selected