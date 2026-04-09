import numpy as np
import pandas as pd


def build_buffered_clusters_from_graph(
    df_clustered: pd.DataFrame,
    graph: dict[int, set[int]],
    cluster_col: str = "cluster",
    buffer_depth: int = 1,
) -> dict[int, dict]:
    """
    Build buffered clusters using multi-hop graph expansion.

    For each cluster k:
        - core_nodes: nodes assigned to cluster k
        - buffer_nodes: nodes reachable from the core in <= buffer_depth hops
                        excluding the core nodes
        - extended_nodes: union of core_nodes and buffer_nodes

    Parameters
    ----------
    df_clustered : pd.DataFrame
        Must contain the cluster column.
    graph : dict[int, set[int]]
        Global closed-neighborhood graph.
    cluster_col : str
        Name of the cluster column.
    buffer_depth : int
        Number of graph hops for the buffer. Must be >= 0.

    Returns
    -------
    dict[int, dict]
        Buffered cluster description for each cluster.
    """
    if buffer_depth < 0:
        raise ValueError("buffer_depth must be >= 0")

    labels = df_clustered[cluster_col].to_numpy()
    clusters = np.unique(labels)

    buffered_clusters = {}

    for k in clusters:
        core_nodes = set(np.where(labels == k)[0].tolist())

        visited = set(core_nodes)
        frontier = set(core_nodes)

        for _ in range(buffer_depth):
            next_frontier = set()

            for node in frontier:
                for neigh in graph[node]:
                    if neigh not in visited:
                        next_frontier.add(neigh)

            visited.update(next_frontier)
            frontier = next_frontier

            if not frontier:
                break

        buffer_nodes = visited - core_nodes
        extended_nodes = visited

        buffered_clusters[int(k)] = {
            "cluster_id": int(k),
            "core_nodes": core_nodes,
            "buffer_nodes": buffer_nodes,
            "extended_nodes": extended_nodes,
        }

    return buffered_clusters


def summarize_buffered_clusters(buffered_clusters: dict[int, dict]) -> pd.DataFrame:
    """
    Summarize buffered cluster sizes.

    Parameters
    ----------
    buffered_clusters : dict[int, dict]
        Output of build_buffered_clusters_from_graph.

    Returns
    -------
    pd.DataFrame
        Summary table with core, buffer, and extended sizes.
    """
    rows = []

    for k, info in buffered_clusters.items():
        core_size = len(info["core_nodes"])
        buffer_size = len(info["buffer_nodes"])
        extended_size = len(info["extended_nodes"])

        rows.append(
            {
                "cluster": k,
                "core_size": core_size,
                "buffer_size": buffer_size,
                "extended_size": extended_size,
                "buffer_ratio_vs_core": buffer_size / core_size if core_size > 0 else np.nan,
                "extended_ratio_vs_core": extended_size / core_size if core_size > 0 else np.nan,
            }
        )

    return pd.DataFrame(rows).sort_values("cluster").reset_index(drop=True)