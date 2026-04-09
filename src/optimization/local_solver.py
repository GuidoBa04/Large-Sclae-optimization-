import time

from src.optimization.ilp import solve_mds_ilp_gurobi
from src.optimization.pruning import prune_dominating_set

from src.optimization.ilp import solve_mds_ilp_gurobi_with_budget


def solve_one_cluster_subproblem_ilp(
    subproblem: dict,
    global_graph: dict[int, set[int]],
    time_limit: float | None = None,
    msg: bool = False,
    gurobi_threads: int = 1,
) -> dict:
    """
    Solve one buffered cluster subproblem with local ILP, then prune the solution.

    Parameters
    ----------
    subproblem : dict
        Local subproblem description.
    global_graph : dict[int, set[int]]
        Global graph with global indexing.
    time_limit : float | None
        Time limit for the local ILP.
    msg : bool
        Whether to display Gurobi logs.
    gurobi_threads : int
        Number of Gurobi threads for this local solve.

    Returns
    -------
    dict
        Cluster-level result summary.
    """
    cluster_id = subproblem["cluster_id"]
    local_graph = subproblem["local_graph"]
    local_to_global = subproblem["local_to_global"]
    core_global_nodes = set(subproblem["core_global_nodes"])

    print(
        f"[START] cluster={cluster_id} "
        f"local_n={len(local_graph)} "
        f"core_n={len(core_global_nodes)}"
    )

    start_total = time.time()

    mdl, selected_local, obj, solve_time = solve_mds_ilp_gurobi(
        local_graph,
        time_limit=time_limit,
        log_output=msg,
        threads=gurobi_threads,
    )

    print(
        f"[SOLVED] cluster={cluster_id} "
        f"status_obj={obj} "
        f"solve_time={solve_time:.2f}s "
        f"selected={0 if selected_local is None else len(selected_local)}"
    )

    if selected_local is None:
        return {
            "cluster_id": cluster_id,
            "status": "ilp_failed",
            "total_time": time.time() - start_total,
        }

    pruned_local, prune_time = prune_dominating_set(
        local_graph,
        selected_local,
    )

    selected_global_all = {local_to_global[i] for i in pruned_local}
    selected_global_core_only = selected_global_all & core_global_nodes

    covered = set()
    for node in selected_global_core_only:
        covered.update(global_graph[node])

    core_covered = len(core_global_nodes & covered)
    total_time = time.time() - start_total

    return {
        "cluster_id": cluster_id,
        "status": "ok",
        "best_alpha": None,
        "selected_local": selected_local,
        "pruned_local": pruned_local,
        "selected_global_all": selected_global_all,
        "selected_global_core_only": selected_global_core_only,
        "core_covered_by_core_only": core_covered,
        "core_size": len(core_global_nodes),
        "buffer_size": len(subproblem["buffer_global_nodes"]),
        "extended_size": len(subproblem["extended_global_nodes"]),
        "lp_obj": obj,
        "lp_time": solve_time,
        "greedy_time": 0.0,
        "prune_time": prune_time,
        "total_time": total_time,
    }

def solve_one_cluster_subproblem_ilp_weighted(
    subproblem,
    global_graph,
    max_du_per_cluster,
    time_limit=None,
    msg=False,
    gurobi_threads=1
):
    import time

    cluster_id = subproblem["cluster_id"]
    local_graph = subproblem["local_graph"]
    local_to_global = subproblem["local_to_global"]
    core_global_nodes = set(subproblem["core_global_nodes"])

    start_total = time.time()

    # --- Solve ILP with additional constraint ---
    model, selected_local, obj, solve_time = solve_mds_ilp_gurobi_with_budget(
        local_graph,
        max_du=max_du_per_cluster,
        time_limit=time_limit,
        log_output=msg,
        threads=gurobi_threads
    )

    if selected_local is None:
        return {
            "cluster_id": cluster_id,
            "status": "ilp_failed",
            "total_time": time.time() - start_total,
        }

    # --- prune ---
    pruned_local, prune_time = prune_dominating_set(
        local_graph,
        selected_local
    )

    # --- map to global ---
    selected_global_all = {local_to_global[i] for i in pruned_local}
    selected_global_core_only = selected_global_all & core_global_nodes

    # --- coverage ---
    covered = set()
    for node in selected_global_core_only:
        covered.update(global_graph[node])

    core_covered = len(core_global_nodes & covered)

    total_time = time.time() - start_total

    return {
        "cluster_id": cluster_id,
        "status": "ok",
        "selected_local": selected_local,
        "pruned_local": pruned_local,
        "selected_global_all": selected_global_all,
        "selected_global_core_only": selected_global_core_only,
        "core_covered_by_core_only": core_covered,
        "core_size": len(core_global_nodes),
        "lp_obj": obj,
        "lp_time": solve_time,
        "prune_time": prune_time,
        "total_time": total_time,
    }