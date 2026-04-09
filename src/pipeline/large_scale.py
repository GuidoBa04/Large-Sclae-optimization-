import time
import pandas as pd

from src.graph.construct import construct_graph
from src.clustering.kmeans import run_kmeans_clustering
from src.clustering.split import split_heavy_clusters
from src.clustering.balance import rebalance_clusters_fast_density
from src.decomposition.buffer import build_buffered_clusters_from_graph
from src.decomposition.subproblem import build_local_subproblems
from src.optimization.parallel import solve_all_cluster_subproblems_parallel
from src.optimization.pruning import prune_dominating_set
from src.postprocess.merge import (
    merge_core_only_cluster_solutions,
    greedy_repair_dominating_set,
    check_cover_flexible,
)
from src.pipeline.summary import (
            summarize_cluster_results,
            summarize_alpha_trials,
        )


def large_scale_mds_pipeline(
    df_nodes: pd.DataFrame,
    d_min: float = 10,
    initial_k: int = 10,
    alpha_list=(0.1, 0.25, 0.5, 1.0),
    max_core_size: int = 5000,
    random_state: int = 42,
    n_init: int = 20,
    easy_time_limit: float = 300,
    hard_time_limit: float = 600,
    internal_edges_threshold: int = 300000,
    lp_msg: bool = False,
    max_workers: int | None = None,
    coverage_tolerance: int = 10,
    do_repair: bool = True,
    do_global_prune: bool = True,
    buffer_depth: int = 3,
    split_lambda_edge: float = 0.05,
    split_heavy_factor: float = 1.5,
    balance_lambda_density: float = 20.0,
    balance_tolerance: float = 0.10,
    balance_max_iter: int = 300,
    balance_time_limit_sec: float = 180,
    balance_max_candidates_per_iter: int = 300,
    balance_min_relative_gain: float = 1e-4,
    verbose: bool = True,
    weighted=False,
    save_cluster_buffer_info: bool = False
) -> dict:
    """
    Full large-scale MDS pipeline.

    Steps
    -----
    1) Build global graph
    2) Initial KMeans clustering
    3) Split heavy clusters and rebalance clusters
    4) Build graph-based buffers
    5) Build local buffered subproblems
    6) Solve all local subproblems in parallel
    7) Merge core-only local solutions
    8) Global repair if needed
    9) Global pruning

    Returns
    -------
    dict
        Full pipeline outputs and summaries.
    """
    start_total = time.time()

    if weighted:
        n_clusters = df_clustered_refined["cluster"].nunique()
        approx_total_du = len(df_nodes) // 10 
        max_du_per_cluster = int(approx_total_du / n_clusters * 1.2)
    else:
        max_du_per_cluster = None

    # Step 1: global graph
    t0 = time.time()
    global_graph = construct_graph(df_nodes, d_min=d_min)
    graph_time = time.time() - t0

    # Step 2: initial KMeans
    t0 = time.time()
    df_clustered_initial, kmeans, xy = run_kmeans_clustering(
        df_nodes,
        n_clusters=initial_k,
        random_state=random_state,
        n_init=n_init,
    )
    initial_clustering_time = time.time() - t0

    # Step 3: split + rebalance
    t0 = time.time()
    df_split, scores_before, scores_after = split_heavy_clusters(
        df_clustered_initial,
        xy,
        global_graph,
        cluster_col="cluster",
        lambda_edge=split_lambda_edge,
        heavy_factor=split_heavy_factor,
        local_n_init=n_init,
        random_state=random_state,
        verbose=verbose,
    )

    df_clustered_refined, score_summary = rebalance_clusters_fast_density(
        df_split,
        global_graph,
        cluster_col="cluster",
        lambda_density=balance_lambda_density,
        tolerance=balance_tolerance,
        max_iter=balance_max_iter,
        time_limit_sec=balance_time_limit_sec,
        max_candidates_per_iter=balance_max_candidates_per_iter,
        min_relative_gain=balance_min_relative_gain,
        random_state=random_state,
        verbose=False,
    )
    refined_clustering_time = time.time() - t0

    # Step 4: graph-based buffers
    t0 = time.time()
    buffered_clusters = build_buffered_clusters_from_graph(
        df_clustered=df_clustered_refined,
        graph=global_graph,
        cluster_col="cluster",
        buffer_depth=buffer_depth,
    )
    buffer_time = time.time() - t0

    # Step 5: local subproblems
    t0 = time.time()
    subproblems = build_local_subproblems(
        global_graph=global_graph,
        buffered_clusters=buffered_clusters,
    )
    subproblem_time = time.time() - t0

    # Step 6: parallel local solves
    t0 = time.time()
    cluster_results = solve_all_cluster_subproblems_parallel(
        subproblems=subproblems,
        global_graph=global_graph,
        alpha_list=list(alpha_list),
        easy_time_limit=easy_time_limit,
        hard_time_limit=hard_time_limit,
        internal_edges_threshold=internal_edges_threshold,
        lp_msg=lp_msg,
        max_workers=max_workers,
        coverage_tolerance=coverage_tolerance,
        max_du_per_cluster=max_du_per_cluster
    )
    local_solve_time = time.time() - t0

    # Summaries (optional external functions if you already have them)
    try:
        from src.pipeline.summary import (
            summarize_cluster_results,
            summarize_alpha_trials,
        )

        cluster_results_summary = summarize_cluster_results(cluster_results)
        if any("alpha_trials" in r for r in cluster_results.values()):
            alpha_trials_summary = summarize_alpha_trials(cluster_results)
        else:
            alpha_trials_summary = pd.DataFrame()
    except ImportError:
        cluster_results_summary = pd.DataFrame()
        alpha_trials_summary = pd.DataFrame()

    # Step 7: merge core-only local solutions
    merged_selected_core_only = merge_core_only_cluster_solutions(cluster_results)

    ok_merge, n_cov_merge, n_total, uncovered_merge = check_cover_flexible(
        global_graph,
        merged_selected_core_only,
    )

    # Step 8: global repair
    t0 = time.time()
    if do_repair and not ok_merge:
        repaired_selected = greedy_repair_dominating_set(
            global_graph,
            initial_selected=merged_selected_core_only,
        )
    else:
        repaired_selected = set(merged_selected_core_only)
    repair_time = time.time() - t0

    ok_repair, n_cov_repair, _, uncovered_repair = check_cover_flexible(
        global_graph,
        repaired_selected,
    )

    # Step 9: global pruning
    t0 = time.time()
    if do_global_prune:
        final_selected_list, global_prune_time_internal = prune_dominating_set(
            global_graph,
            list(repaired_selected),
        )
        final_selected = set(final_selected_list)
    else:
        final_selected = set(repaired_selected)
        global_prune_time_internal = 0.0
    global_prune_time = time.time() - t0

    ok_final, n_cov_final, _, uncovered_final = check_cover_flexible(
        global_graph,
        final_selected,
    )

    total_time = time.time() - start_total

    pipeline_summary = {
        "n_nodes": len(df_nodes),
        "initial_k": initial_k,
        "final_k_after_split": int(df_clustered_refined["cluster"].nunique()),
        "alpha_list": list(alpha_list),
        "max_core_size": max_core_size,
        "graph_time": graph_time,
        "initial_clustering_time": initial_clustering_time,
        "refined_clustering_time": refined_clustering_time,
        "buffer_time": buffer_time,
        "subproblem_time": subproblem_time,
        "local_solve_time": local_solve_time,
        "repair_time": repair_time,
        "global_prune_time": global_prune_time,
        "global_prune_time_internal": global_prune_time_internal,
        "total_time": total_time,
        "merged_core_only_size": len(merged_selected_core_only),
        "repaired_size": len(repaired_selected),
        "final_size": len(final_selected),
        "coverage_ok_after_merge": ok_merge,
        "covered_after_merge": n_cov_merge,
        "uncovered_after_merge": len(uncovered_merge),
        "coverage_ok_after_repair": ok_repair,
        "covered_after_repair": n_cov_repair,
        "uncovered_after_repair": len(uncovered_repair),
        "coverage_ok_final": ok_final,
        "covered_final": n_cov_final,
        "uncovered_final": len(uncovered_final),
    }

    return {
        "global_graph": global_graph,
        "xy": xy,
        "df_clustered_initial": df_clustered_initial,
        "df_clustered_refined": df_clustered_refined,
        "scores_before_split": scores_before,
        "scores_after_split": scores_after,
        "score_summary_rebalanced": score_summary,
        "buffered_clusters": buffered_clusters,
        "subproblems": subproblems,
        "cluster_results": cluster_results,
        "cluster_results_summary": cluster_results_summary,
        "alpha_trials_summary": alpha_trials_summary,
        "merged_selected_core_only": merged_selected_core_only,
        "repaired_selected": repaired_selected,
        "final_selected": final_selected,
        "uncovered_after_merge": uncovered_merge,
        "uncovered_after_repair": uncovered_repair,
        "uncovered_final": uncovered_final,
        "pipeline_summary": pipeline_summary,
    }