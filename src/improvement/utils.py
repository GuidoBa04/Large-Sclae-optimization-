from src.postprocess.merge import check_cover_flexible


def get_cluster_labels_from_results(results: dict) -> dict[int, int]:
    """
    Extract node -> cluster mapping from pipeline results.
    """
    df_clustered = results["df_clustered_refined"]
    return dict(enumerate(df_clustered["cluster"].to_numpy()))


def get_adjacent_cluster_pairs(
    graph: dict[int, set[int]],
    clusters: dict[int, int],
) -> list[tuple[int, int]]:
    """
    Return sorted adjacent cluster pairs {(a,b), ...}
    where at least one graph edge connects a node in a to a node in b.
    """
    pairs = set()

    for i in graph:
        ci = clusters[i]
        for j in graph[i]:
            cj = clusters[j]
            if ci != cj:
                pairs.add(tuple(sorted((ci, cj))))

    return sorted(pairs)


def identify_pairwise_boundary_nodes(
    graph: dict[int, set[int]],
    clusters: dict[int, int],
    cluster_a: int,
    cluster_b: int,
) -> set[int]:
    """
    Nodes belonging to cluster_a or cluster_b that touch the other cluster.
    """
    boundary = set()

    for i in graph:
        ci = clusters[i]
        if ci not in (cluster_a, cluster_b):
            continue

        for j in graph[i]:
            cj = clusters[j]
            if (ci == cluster_a and cj == cluster_b) or (ci == cluster_b and cj == cluster_a):
                boundary.add(i)
                break

    return boundary


def expand_nodes(
    graph: dict[int, set[int]],
    nodes: set[int],
    hops: int = 1,
) -> set[int]:
    """
    Expand a node set by graph hops.
    """
    expanded = set(nodes)
    frontier = set(nodes)

    for _ in range(hops):
        new_frontier = set()
        for i in frontier:
            new_frontier.update(graph[i])
        expanded.update(new_frontier)
        frontier = new_frontier

    return expanded


def compute_covered_nodes(
    graph: dict[int, set[int]],
    selected_nodes,
) -> set[int]:
    """
    Compute covered nodes for a selected set.
    """
    covered = set()
    for s in selected_nodes:
        covered.update(graph[s])
    return covered