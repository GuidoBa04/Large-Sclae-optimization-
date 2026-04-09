def build_local_mappings(buffered_clusters: dict[int, dict]) -> dict[int, dict]:
    """
    Build local/global index mappings for each buffered cluster.

    Parameters
    ----------
    buffered_clusters : dict[int, dict]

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
                "local_to_global": dict[int, int]
            }
    """
    local_problems = {}

    for k, info in buffered_clusters.items():
        extended_global_nodes = sorted(info["extended_nodes"])

        global_to_local = {g: i for i, g in enumerate(extended_global_nodes)}
        local_to_global = {i: g for i, g in enumerate(extended_global_nodes)}

        local_problems[k] = {
            "cluster_id": k,
            "core_global_nodes": set(info["core_nodes"]),
            "buffer_global_nodes": set(info["buffer_nodes"]),
            "extended_global_nodes": extended_global_nodes,
            "global_to_local": global_to_local,
            "local_to_global": local_to_global,
        }

    return local_problems