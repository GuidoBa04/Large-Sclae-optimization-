import time
from collections import defaultdict

import numpy as np
import pandas as pd


def build_cluster_structures(
    labels: np.ndarray,
    graph: dict[int, set[int]],
) -> tuple[dict[int, set[int]], dict[int, int], dict[int, int], set[int]]:
    """
    Build cluster-level structures from labels and graph.

    Returns
    -------
    cluster_nodes : dict[int, set[int]]
        Nodes in each cluster.
    cluster_sizes : dict[int, int]
        Cluster sizes.
    internal_edges : dict[int, int]
        Number of internal undirected edges in each cluster.
    boundary_nodes : set[int]
        Nodes adjacent to at least one node from another cluster.
    """
    cluster_nodes = defaultdict(set)
    for u, c in enumerate(labels):
        cluster_nodes[int(c)].add(u)

    cluster_sizes = {c: len(nodes) for c, nodes in cluster_nodes.items()}

    internal_edges = {c: 0 for c in cluster_nodes}
    for u in range(len(labels)):
        cu = int(labels[u])
        for v in graph[u]:
            if v > u and labels[v] == cu:
                internal_edges[cu] += 1

    boundary_nodes = set()
    for u in range(len(labels)):
        cu = labels[u]
        if any(labels[v] != cu for v in graph[u]):
            boundary_nodes.add(u)

    return cluster_nodes, cluster_sizes, internal_edges, boundary_nodes


def compute_loads_density(
    cluster_sizes: dict[int, int],
    internal_edges: dict[int, int],
    lambda_density: float = 20.0,
) -> dict[int, float]:
    """
    Compute a load score:
        load = size + lambda_density * avg_internal_degree
             = size + lambda_density * (2E / size)
    """
    loads = {}
    for c in cluster_sizes:
        size = cluster_sizes[c]
        e = internal_edges[c]
        avg_deg = (2.0 * e / size) if size > 0 else 0.0
        loads[c] = size + lambda_density * avg_deg
    return loads


def neighbor_clusters_of_node(
    u: int,
    labels: np.ndarray,
    graph: dict[int, set[int]],
) -> set[int]:
    """
    Return the set of neighboring cluster ids of node u, excluding its own cluster.
    """
    cu = labels[u]
    return {int(labels[v]) for v in graph[u] if labels[v] != cu}


def delta_internal_edges_if_move(
    u: int,
    old_c: int,
    new_c: int,
    labels: np.ndarray,
    graph: dict[int, set[int]],
) -> tuple[int, int]:
    """
    Compute the change in internal edge counts if node u moves from old_c to new_c.

    Returns
    -------
    delta_old_edges : int
        Variation to apply to old_c internal edge count.
    delta_new_edges : int
        Variation to apply to new_c internal edge count.
    """
    to_old = 0
    to_new = 0

    for v in graph[u]:
        if v == u:
            continue
        if labels[v] == old_c:
            to_old += 1
        elif labels[v] == new_c:
            to_new += 1

    return -to_old, +to_new


def compute_cluster_score_summary(df_clustered, graph, cluster_col="cluster", lambda_edge=0.05):
    labels = df_clustered[cluster_col].to_numpy()
    cluster_nodes = defaultdict(list)

    for u, c in enumerate(labels):
        cluster_nodes[c].append(u)

    rows = []
    for c in sorted(cluster_nodes):
        nodes = cluster_nodes[c]
        node_set = set(nodes)

        internal_edges = 0
        for u in nodes:
            for v in graph[u]:
                if v > u and v in node_set:
                    internal_edges += 1

        size = len(nodes)
        load = size + lambda_edge * internal_edges

        rows.append({
            "cluster": c,
            "size": size,
            "internal_edges": internal_edges,
            "load": load
        })

    df_scores = pd.DataFrame(rows).sort_values("cluster").reset_index(drop=True)

    max_load = df_scores["load"].max()
    min_load = df_scores["load"].min()
    target = df_scores["load"].mean()

    print(df_scores)
    print("\nGlobal score check:")
    print(f"Target load      : {target:.2f}")
    print(f"Max load         : {max_load:.2f}")
    print(f"Min load         : {min_load:.2f}")
    print(f"Max / Min ratio  : {max_load / max(min_load, 1e-12):.4f}")
    print(f"Relative imbalance: {(max_load - target) / max(target, 1e-12):.3%}")

    return df_scores


def rebalance_clusters_fast_density(
    df_clustered: pd.DataFrame,
    graph: dict[int, set[int]],
    cluster_col: str = "cluster",
    lambda_density: float = 20.0,
    tolerance: float = 0.10,
    max_iter: int = 500,
    time_limit_sec: float = 180,
    max_candidates_per_iter: int = 300,
    min_relative_gain: float = 1e-6,
    random_state: int = 42,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Rebalance clusters by moving boundary nodes from the heaviest cluster to lighter neighboring clusters.

    The load is defined by:
        load = size + lambda_density * avg_internal_degree
    """
    start_time = time.time()
    rng = np.random.default_rng(random_state)

    labels = df_clustered[cluster_col].to_numpy(copy=True)
    n_clusters = len(np.unique(labels))

    cluster_nodes, cluster_sizes, internal_edges, boundary_nodes = build_cluster_structures(labels, graph)
    loads = compute_loads_density(
        cluster_sizes,
        internal_edges,
        lambda_density=lambda_density,
    )

    def target_load() -> float:
        return sum(loads.values()) / n_clusters

    iteration = 0
    while iteration < max_iter:
        elapsed = time.time() - start_time
        if elapsed >= time_limit_sec:
            break

        target = target_load()
        heaviest = max(loads, key=loads.get)
        lightest = min(loads, key=loads.get)
        max_load_before = loads[heaviest]
        imbalance_ratio = (max_load_before - target) / max(target, 1e-12)

        if verbose:
            print(
                f"[Iter {iteration}] "
                f"max_load={max_load_before:.2f}, "
                f"min_load={loads[lightest]:.2f}, "
                f"target={target:.2f}, "
                f"imbalance={imbalance_ratio:.3%}, "
                f"elapsed={elapsed:.1f}s"
            )

        if imbalance_ratio <= tolerance:
            break

        candidates = [u for u in boundary_nodes if labels[u] == heaviest]
        if not candidates:
            break

        if len(candidates) > max_candidates_per_iter:
            candidates = list(
                rng.choice(candidates, size=max_candidates_per_iter, replace=False)
            )

        best_move = None
        best_obj = np.inf

        for u in candidates:
            old_c = int(labels[u])
            if cluster_sizes[old_c] <= 1:
                continue

            neigh_clusters = sorted(
                neighbor_clusters_of_node(u, labels, graph),
                key=lambda c: loads[c],
            )
            if not neigh_clusters:
                continue

            new_c = neigh_clusters[0]

            delta_old_edges, delta_new_edges = delta_internal_edges_if_move(
                u,
                old_c,
                new_c,
                labels,
                graph,
            )

            new_sizes = cluster_sizes.copy()
            new_edges = internal_edges.copy()

            new_sizes[old_c] -= 1
            new_sizes[new_c] += 1
            new_edges[old_c] += delta_old_edges
            new_edges[new_c] += delta_new_edges

            new_loads = compute_loads_density(
                new_sizes,
                new_edges,
                lambda_density=lambda_density,
            )

            obj = max(new_loads.values())
            if obj < best_obj:
                best_obj = obj
                best_move = (
                    u,
                    old_c,
                    new_c,
                    delta_old_edges,
                    delta_new_edges,
                    new_loads,
                )

        if best_move is None:
            break

        u, old_c, new_c, delta_old_edges, delta_new_edges, new_loads = best_move

        gain = loads[heaviest] - max(new_loads.values())
        relative_gain = gain / max(loads[heaviest], 1e-12)

        if relative_gain < min_relative_gain and gain <= 0:
            break

        labels[u] = new_c
        cluster_nodes[old_c].remove(u)
        cluster_nodes[new_c].add(u)

        cluster_sizes[old_c] -= 1
        cluster_sizes[new_c] += 1

        internal_edges[old_c] += delta_old_edges
        internal_edges[new_c] += delta_new_edges

        loads = new_loads

        impacted = set(graph[u]) | {u}
        for w in impacted:
            cw = labels[w]
            if any(labels[z] != cw for z in graph[w]):
                boundary_nodes.add(w)
            else:
                boundary_nodes.discard(w)

        iteration += 1

    df_out = df_clustered.copy()
    df_out[cluster_col] = labels

    rows = []
    for c in sorted(cluster_sizes):
        size = cluster_sizes[c]
        e = internal_edges[c]
        avg_deg = (2.0 * e / size) if size > 0 else 0.0
        load = loads[c]
        rows.append(
            {
                "cluster": c,
                "size": size,
                "internal_edges": e,
                "avg_internal_degree": avg_deg,
                "load": load,
            }
        )

    df_summary = pd.DataFrame(rows)
    return df_out, df_summary