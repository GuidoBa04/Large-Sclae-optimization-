from concurrent.futures import ThreadPoolExecutor, as_completed

from src.optimization.local_solver import solve_one_cluster_subproblem_ilp, solve_one_cluster_subproblem_ilp_weighted


def count_internal_edges_of_subproblem(subproblem: dict) -> int:
    """
    Count internal undirected edges of a local subproblem, ignoring self-loops.

    Parameters
    ----------
    subproblem : dict
        Must contain subproblem["local_graph"].

    Returns
    -------
    int
        Number of internal edges counted once.
    """
    local_graph = subproblem["local_graph"]

    edge_count = 0
    for u, neighs in local_graph.items():
        for v in neighs:
            if v == u:
                continue
            if v > u:
                edge_count += 1

    return edge_count


def solve_all_cluster_subproblems_parallel(
    subproblems: dict[int, dict],
    global_graph: dict[int, set[int]],
    alpha_list=None,
    easy_time_limit: float = 300,
    hard_time_limit: float = 600,
    internal_edges_threshold: int = 300000,
    lp_msg: bool = False,
    max_workers: int | None = None,
    coverage_tolerance: int = 10,
    max_du_per_cluster=None
) -> dict[int, dict]:
    """
    Solve all cluster subproblems in parallel with adaptive time limits.

    A cluster is considered difficult if:
        internal_edges > internal_edges_threshold

    Parameters
    ----------
    subproblems : dict[int, dict]
        Local subproblems indexed by cluster id.
    global_graph : dict[int, set[int]]
        Global graph.
    alpha_list : ignored for now
        Kept only for compatibility with older code.
    easy_time_limit : float
        Time limit for easy clusters.
    hard_time_limit : float
        Time limit for difficult clusters.
    internal_edges_threshold : int
        Threshold used to classify clusters as easy or hard.
    lp_msg : bool
        Whether to display solver logs.
    max_workers : int | None
        Number of worker threads.
    coverage_tolerance : int
        Kept only for compatibility with older code.

    Returns
    -------
    dict[int, dict]
        Cluster results indexed by cluster id.
    """
    del alpha_list
    del coverage_tolerance

    cluster_results = {}
    futures = {}
    if max_du_per_cluster is None:
        solver = solve_one_cluster_subproblem_ilp
    else:
        solver = solve_one_cluster_subproblem_ilp_weighted

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for k in sorted(subproblems):
            subproblem = subproblems[k]
            internal_edges = count_internal_edges_of_subproblem(subproblem)

            if internal_edges > internal_edges_threshold:
                cluster_time_limit = hard_time_limit
                difficulty = "hard"
            else:
                cluster_time_limit = easy_time_limit
                difficulty = "easy"

            print(
                f"Submitting cluster {k} | difficulty={difficulty} "
                f"| internal_edges={internal_edges} "
                f"| time_limit={cluster_time_limit}"
            )

            future = executor.submit(
                solver,
                subproblem=subproblem,
                global_graph=global_graph,
                max_du_per_cluster=max_du_per_cluster,
                time_limit=cluster_time_limit,
                msg=lp_msg,
                gurobi_threads=1
            )

            futures[future] = {
                "cluster_id": k,
                "difficulty": difficulty,
                "internal_edges": internal_edges,
                "time_limit": cluster_time_limit,
            }

        for future in as_completed(futures):
            info = futures[future]
            k = info["cluster_id"]

            result = future.result()
            cluster_results[k] = result
            cluster_results[k]["difficulty"] = info["difficulty"]
            cluster_results[k]["internal_edges"] = info["internal_edges"]
            cluster_results[k]["time_limit_used"] = info["time_limit"]

            if result["status"] == "ok":
                print(
                    f"Cluster {k} done | diff={info['difficulty']} "
                    f"| internal_edges={info['internal_edges']} "
                    f"| time_limit={info['time_limit']} "
                    f"| best_alpha={result['best_alpha']} "
                    f"| local_pruned={len(result['pruned_local'])} "
                    f"| core_only={len(result['selected_global_core_only'])} "
                    f"| core_covered={result['core_covered_by_core_only']}/{result['core_size']} "
                    f"| total_time={result['total_time']:.2f}s"
                )
            else:
                print(
                    f"Cluster {k} failed | diff={info['difficulty']} "
                    f"| internal_edges={info['internal_edges']} "
                    f"| time_limit={info['time_limit']}"
                )

    return dict(sorted(cluster_results.items(), key=lambda x: x[0]))