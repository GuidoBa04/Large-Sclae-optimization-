from src.decomposition.mapping import build_local_mappings


def extract_local_subgraph(
    global_graph: dict[int, set[int]],
    extended_global_nodes: list[int],
    global_to_local: dict[int, int],
) -> dict[int, set[int]]:
    """
    Extract the induced local subgraph from the global graph.

    Parameters
    ----------
    global_graph : dict[int, set[int]]
        Global graph.
    extended_global_nodes : list[int]
        Global node indices included in the local extended cluster.
    global_to_local : dict[int, int]
        Mapping from global node id to local node id.

    Returns
    -------
    dict[int, set[int]]
        Local induced subgraph with local indexing.
    """
    extended_set = set(extended_global_nodes)
    local_graph = {}

    for g_node in extended_global_nodes:
        l_node = global_to_local[g_node]

        local_neighbors = {
            global_to_local[g_neigh]
            for g_neigh in global_graph[g_node]
            if g_neigh in extended_set
        }

        local_graph[l_node] = local_neighbors

    return local_graph


def build_local_subproblems(
    global_graph: dict[int, set[int]],
    buffered_clusters: dict[int, dict],
) -> dict[int, dict]:
    """
    Build all local subproblems from buffered clusters.

    Parameters
    ----------
    global_graph : dict[int, set[int]]
        Global graph.
    buffered_clusters : dict[int, dict]
        Buffered clusters description.

    Returns
    -------
    dict[int, dict]
        For each cluster k:
            {
                "cluster_id": k,
                "core_global_nodes": set[int],
                "buffer_global_nodes": set[int],
                "extended_global_nodes": list[int],
                "global_to_local": dict[int, int],
                "local_to_global": dict[int, int],
                "local_graph": dict[int, set[int]]
            }
    """
    local_problems = build_local_mappings(buffered_clusters)
    subproblems = {}

    for k, info in local_problems.items():
        local_graph = extract_local_subgraph(
            global_graph=global_graph,
            extended_global_nodes=info["extended_global_nodes"],
            global_to_local=info["global_to_local"],
        )

        subproblems[k] = {
            **info,
            "local_graph": local_graph,
        }

    return subproblems