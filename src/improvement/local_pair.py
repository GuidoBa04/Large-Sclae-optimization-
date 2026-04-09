import time

import gurobipy as gp
from gurobipy import GRB

from src.optimization.pruning import prune_dominating_set
from src.postprocess.merge import check_cover_flexible
from src.improvement.utils import (
    identify_pairwise_boundary_nodes,
    expand_nodes,
    compute_covered_nodes,
)


def solve_boundary_ilp_with_warmstart(
    graph: dict[int, set[int]],
    nodes_to_cover: set[int],
    candidate_nodes: set[int],
    warm_start=None,
    time_limit: float = 300,
    threads: int = 4,
    log_output: bool = True,
):
    start = time.time()
    candidate_nodes = sorted(set(candidate_nodes))
    candidate_set = set(candidate_nodes)

    for i in nodes_to_cover:
        if len(graph[i] & candidate_set) == 0:
            return None, None, None, time.time() - start

    with gp.Env(empty=True) as env:
        if not log_output:
            env.setParam("OutputFlag", 0)
        env.start()

        with gp.Model("PairwiseBoundaryMDS", env=env) as mdl:
            mdl.setParam("TimeLimit", time_limit)
            mdl.setParam("Threads", threads)

            y = mdl.addVars(candidate_nodes, vtype=GRB.BINARY, name="y")

            mdl.setObjective(
                gp.quicksum(y[j] for j in candidate_nodes),
                GRB.MINIMIZE,
            )

            for i in nodes_to_cover:
                neigh = sorted(graph[i] & candidate_set)
                mdl.addConstr(
                    gp.quicksum(y[j] for j in neigh) >= 1,
                    name=f"cover_{i}",
                )

            if warm_start is not None:
                warm_start = set(warm_start) & candidate_set
                for j in candidate_nodes:
                    y[j].Start = 1.0 if j in warm_start else 0.0

            mdl.optimize()
            elapsed = time.time() - start

            if mdl.SolCount == 0:
                return None, None, None, elapsed

            selected = {j for j in candidate_nodes if y[j].X > 0.5}
            return selected, float(mdl.ObjVal), int(mdl.Status), elapsed


def improve_one_cluster_pair(
    graph: dict[int, set[int]],
    clusters: dict[int, int],
    current_selected,
    cluster_a: int,
    cluster_b: int,
    hops_boundary: int = 1,
    hops_candidate: int = 1,
    time_limit: float = 300,
    threads: int = 4,
    do_prune: bool = True,
    log_output: bool = True,
    verbose: bool = True,
):
    s0 = set(current_selected)

    boundary_nodes = identify_pairwise_boundary_nodes(
        graph,
        clusters,
        cluster_a,
        cluster_b,
    )
    if len(boundary_nodes) == 0:
        if verbose:
            print(f"\nPair ({cluster_a}, {cluster_b}) -> no boundary nodes, skipped.")
        return s0, {
            "pair": (cluster_a, cluster_b),
            "status": "skipped_no_boundary",
            "accepted": False,
            "gain": 0,
            "local_nodes": [],
        }

    boundary_band = expand_nodes(graph, boundary_nodes, hops=hops_boundary)

    s_fixed = s0 - boundary_band
    s_pair_old = s0 & boundary_band

    covered_by_fixed = compute_covered_nodes(graph, s_fixed)
    uncovered_after_fixing = set(graph.keys()) - covered_by_fixed

    candidate_nodes = expand_nodes(graph, boundary_band, hops=hops_candidate)

    uncoverable = [i for i in uncovered_after_fixing if len(graph[i] & candidate_nodes) == 0]
    if len(uncoverable) > 0:
        if verbose:
            print(f"\nPair ({cluster_a}, {cluster_b}) -> infeasible restricted set, skipped.")
            print(f"  uncoverable nodes: {len(uncoverable)}")
        return s0, {
            "pair": (cluster_a, cluster_b),
            "status": "skipped_infeasible_candidate_set",
            "accepted": False,
            "gain": 0,
            "boundary_size": len(boundary_nodes),
            "band_size": len(boundary_band),
            "candidate_size": len(candidate_nodes),
            "uncovered_after_fixing": len(uncovered_after_fixing),
            "uncoverable_nodes": len(uncoverable),
            "old_size": len(s_pair_old),
            "new_size": len(s_pair_old),
            "local_nodes": list(candidate_nodes),
        }

    if verbose:
        print(f"\nPair ({cluster_a}, {cluster_b})")
        print(f"  boundary size: {len(boundary_nodes)}")
        print(f"  band size: {len(boundary_band)}")
        print(f"  old selected in band: {len(s_pair_old)}")
        print(f"  fixed selected: {len(s_fixed)}")
        print(f"  globally uncovered after fixing: {len(uncovered_after_fixing)}")
        print(f"  candidate size: {len(candidate_nodes)}")

    warm_start = s0 & candidate_nodes

    s_pair_new, local_obj, local_status, local_time = solve_boundary_ilp_with_warmstart(
        graph=graph,
        nodes_to_cover=uncovered_after_fixing,
        candidate_nodes=candidate_nodes,
        warm_start=warm_start,
        time_limit=time_limit,
        threads=threads,
        log_output=log_output,
    )

    if s_pair_new is None:
        if verbose:
            print("  local ILP failed or no solution, skipped.")
        return s0, {
            "pair": (cluster_a, cluster_b),
            "status": "skipped_ilp_failed",
            "accepted": False,
            "gain": 0,
            "boundary_size": len(boundary_nodes),
            "band_size": len(boundary_band),
            "candidate_size": len(candidate_nodes),
            "uncovered_after_fixing": len(uncovered_after_fixing),
            "local_time": local_time,
            "old_size": len(s_pair_old),
            "new_size": len(s_pair_old),
            "local_nodes": list(candidate_nodes),
        }

    s1 = s_fixed | set(s_pair_new)

    prune_time = 0.0
    if do_prune:
        t0 = time.time()
        s1_pruned, _ = prune_dominating_set(graph, list(s1))
        s1 = set(s1_pruned)
        prune_time = time.time() - t0

    ok, n_cov, n_total, uncovered = check_cover_flexible(graph, list(s1))
    gain = len(s0) - len(s1)

    accepted = ok and (len(s1) < len(s0))
    if accepted:
        s_out = s1
        status = "accepted"
    else:
        s_out = s0
        status = "rejected_not_better_or_infeasible"
        gain = 0

    if verbose:
        print(f"  local new size in band objective: {len(s_pair_new)}")
        print(f"  candidate global size after merge/prune: {len(s1)}")
        print(f"  accepted: {accepted}")
        print(f"  gain: {gain}")
        print(f"  coverage ok: {ok}")

    info = {
        "pair": (cluster_a, cluster_b),
        "status": status,
        "accepted": accepted,
        "gain": gain,
        "boundary_size": len(boundary_nodes),
        "band_size": len(boundary_band),
        "old_selected_in_band": len(s_pair_old),
        "fixed_selected": len(s_fixed),
        "uncovered_after_fixing": len(uncovered_after_fixing),
        "candidate_size": len(candidate_nodes),
        "local_selected_new": len(s_pair_new),
        "result_size_after_merge_prune": len(s1),
        "coverage_ok": ok,
        "covered": n_cov,
        "n_total": n_total,
        "uncovered_final": len(uncovered),
        "local_obj": local_obj,
        "local_status": local_status,
        "local_time": local_time,
        "prune_time": prune_time,
        "old_size": len(s_pair_old),
        "new_size": len(s_pair_new),
        "local_nodes": list(candidate_nodes),
    }

    return s_out, info