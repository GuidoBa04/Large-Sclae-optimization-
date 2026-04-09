import os
import time
from itertools import product

import pandas as pd

from src.pipeline.large_scale import large_scale_mds_pipeline
from src.improvement.pairwise import improve_solution_by_cluster_pairs_threaded


def _safe_get(d: dict, key: str, default=None):
    return d[key] if key in d else default


def run_pipeline_experiments(
    df_nodes: pd.DataFrame,
    k_values,
    pipeline_time_limits,
    d_min: float = 10,
    random_state: int = 42,
    n_init: int = 20,
    internal_edges_threshold: int = 400000,
    max_workers: int | None = None,
    lp_msg: bool = False,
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
    cluster_split_verbose: bool = False,
    rebalancing_verbose: bool = False,
    output_csv_path: str = "outputs/pipeline_experiments.csv",
):
    """
    Run the main pipeline for multiple values of k and time limits.

    Parameters
    ----------
    pipeline_time_limits : iterable[tuple[float, float]]
        Sequence of (easy_time_limit, hard_time_limit).

    Returns
    -------
    results_table : pd.DataFrame
    full_results : list[dict]
        Each item contains {"config": ..., "results": ...}.
    """
    rows = []
    full_results = []

    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)

    experiment_id = 0
    for k, (easy_t, hard_t) in product(k_values, pipeline_time_limits):
        experiment_id += 1
        print(f"\n=== PIPELINE EXP {experiment_id} | k={k} | easy={easy_t} | hard={hard_t} ===")

        t0 = time.time()
        try:
            results = large_scale_mds_pipeline(
                df_nodes=df_nodes,
                d_min=d_min,
                initial_k=k,
                random_state=random_state,
                n_init=n_init,
                easy_time_limit=easy_t,
                hard_time_limit=hard_t,
                internal_edges_threshold=internal_edges_threshold,
                lp_msg=lp_msg,
                max_workers=max_workers,
                do_repair=do_repair,
                do_global_prune=do_global_prune,
                buffer_depth=buffer_depth,
                split_lambda_edge=split_lambda_edge,
                split_heavy_factor=split_heavy_factor,
                balance_lambda_density=balance_lambda_density,
                balance_tolerance=balance_tolerance,
                balance_max_iter=balance_max_iter,
                balance_time_limit_sec=balance_time_limit_sec,
                balance_max_candidates_per_iter=balance_max_candidates_per_iter,
                balance_min_relative_gain=balance_min_relative_gain
            )

            summary = results["pipeline_summary"]
            row = {
                "experiment_id": experiment_id,
                "stage": "pipeline",
                "status": "ok",
                "k": k,
                "easy_time_limit": easy_t,
                "hard_time_limit": hard_t,
                "pair_hops_boundary": None,
                "pair_hops_candidate": None,
                "pair_time_limit": None,
                "pipeline_final_k": _safe_get(summary, "final_k_after_split"),
                "merged_core_only_size": _safe_get(summary, "merged_core_only_size"),
                "repaired_size": _safe_get(summary, "repaired_size"),
                "final_size": _safe_get(summary, "final_size"),
                "coverage_ok_final": _safe_get(summary, "coverage_ok_final"),
                "uncovered_final": _safe_get(summary, "uncovered_final"),
                "graph_time": _safe_get(summary, "graph_time"),
                "initial_clustering_time": _safe_get(summary, "initial_clustering_time"),
                "refined_clustering_time": _safe_get(summary, "refined_clustering_time"),
                "buffer_time": _safe_get(summary, "buffer_time"),
                "subproblem_time": _safe_get(summary, "subproblem_time"),
                "local_solve_time": _safe_get(summary, "local_solve_time"),
                "repair_time": _safe_get(summary, "repair_time"),
                "global_prune_time": _safe_get(summary, "global_prune_time"),
                "total_time": _safe_get(summary, "total_time"),
                "error_message": None,
            }
            rows.append(row)

            full_results.append(
                {
                    "experiment_id": experiment_id,
                    "config": {
                        "k": k,
                        "easy_time_limit": easy_t,
                        "hard_time_limit": hard_t,
                    },
                    "results": results,
                }
            )

        except Exception as e:
            row = {
                "experiment_id": experiment_id,
                "stage": "pipeline",
                "status": "failed",
                "k": k,
                "easy_time_limit": easy_t,
                "hard_time_limit": hard_t,
                "pair_hops_boundary": None,
                "pair_hops_candidate": None,
                "pair_time_limit": None,
                "pipeline_final_k": None,
                "merged_core_only_size": None,
                "repaired_size": None,
                "final_size": None,
                "coverage_ok_final": None,
                "uncovered_final": None,
                "graph_time": None,
                "initial_clustering_time": None,
                "refined_clustering_time": None,
                "buffer_time": None,
                "subproblem_time": None,
                "local_solve_time": None,
                "repair_time": None,
                "global_prune_time": None,
                "total_time": time.time() - t0,
                "error_message": str(e),
            }
            rows.append(row)

        pd.DataFrame(rows).to_csv(output_csv_path, index=False)

    results_table = pd.DataFrame(rows)
    results_table.to_csv(output_csv_path, index=False)
    return results_table, full_results


def run_pairwise_experiments(
    base_results_list,
    pair_hops_values,
    pair_time_limits,
    max_workers: int = 4,
    threads: int = 1,
    do_prune: bool = True,
    log_output: bool = False,
    verbose: bool = True,
    output_csv_path: str = "outputs/pairwise_experiments.csv",
):
    """
    Run pairwise improvement experiments on top of pipeline outputs.

    Parameters
    ----------
    base_results_list : list[dict]
        Output of run_pipeline_experiments(...)[1]
    pair_hops_values : iterable[int] or iterable[tuple[int, int]]
        If int, uses same value for hops_boundary and hops_candidate.
        If tuple, interpreted as (hops_boundary, hops_candidate).
    pair_time_limits : iterable[float]

    Returns
    -------
    results_table : pd.DataFrame
    improved_results : list[dict]
    """
    rows = []
    improved_results = []

    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)

    experiment_id = 0
    for base in base_results_list:
        base_exp_id = base["experiment_id"]
        base_results = base["results"]
        base_summary = base_results["pipeline_summary"]

        for hops_value, pair_t in product(pair_hops_values, pair_time_limits):
            experiment_id += 1

            if isinstance(hops_value, tuple):
                hops_boundary, hops_candidate = hops_value
            else:
                hops_boundary = hops_value
                hops_candidate = hops_value

            print(
                f"\n=== PAIRWISE EXP {experiment_id} | "
                f"base_pipeline_id={base_exp_id} | "
                f"hops_boundary={hops_boundary} | hops_candidate={hops_candidate} | "
                f"time={pair_t} ==="
            )

            t0 = time.time()
            try:
                improved = improve_solution_by_cluster_pairs_threaded(
                    results=base_results,
                    initial_selected=base_results["final_selected"],
                    hops_boundary=hops_boundary,
                    hops_candidate=hops_candidate,
                    time_limit=pair_t,
                    threads=threads,
                    max_workers=max_workers,
                    do_prune=do_prune,
                    log_output=log_output,
                    verbose=verbose,
                )

                summary = improved["summary"]

                row = {
                    "experiment_id": experiment_id,
                    "base_pipeline_experiment_id": base_exp_id,
                    "stage": "pairwise",
                    "status": "ok",
                    "k": _safe_get(base_summary, "initial_k"),
                    "easy_time_limit": None,
                    "hard_time_limit": None,
                    "pair_hops_boundary": hops_boundary,
                    "pair_hops_candidate": hops_candidate,
                    "pair_time_limit": pair_t,
                    "pipeline_final_size": _safe_get(base_summary, "final_size"),
                    "improved_final_size": _safe_get(summary, "final_size"),
                    "total_gain_vs_pipeline": (
                        _safe_get(base_summary, "final_size") - _safe_get(summary, "final_size")
                        if _safe_get(base_summary, "final_size") is not None
                        and _safe_get(summary, "final_size") is not None
                        else None
                    ),
                    "coverage_ok": _safe_get(summary, "coverage_ok"),
                    "covered": _safe_get(summary, "covered"),
                    "n_total": _safe_get(summary, "n_total"),
                    "uncovered_final": _safe_get(summary, "uncovered_final"),
                    "n_pairs": _safe_get(summary, "n_pairs"),
                    "n_batches": _safe_get(summary, "n_batches"),
                    "total_time": time.time() - t0,
                    "error_message": None,
                }
                rows.append(row)

                improved_results.append(
                    {
                        "experiment_id": experiment_id,
                        "base_pipeline_experiment_id": base_exp_id,
                        "config": {
                            "hops_boundary": hops_boundary,
                            "hops_candidate": hops_candidate,
                            "pair_time_limit": pair_t,
                        },
                        "results": improved,
                    }
                )

            except Exception as e:
                row = {
                    "experiment_id": experiment_id,
                    "base_pipeline_experiment_id": base_exp_id,
                    "stage": "pairwise",
                    "status": "failed",
                    "k": _safe_get(base_summary, "initial_k"),
                    "easy_time_limit": None,
                    "hard_time_limit": None,
                    "pair_hops_boundary": hops_boundary,
                    "pair_hops_candidate": hops_candidate,
                    "pair_time_limit": pair_t,
                    "pipeline_final_size": _safe_get(base_summary, "final_size"),
                    "improved_final_size": None,
                    "total_gain_vs_pipeline": None,
                    "coverage_ok": None,
                    "covered": None,
                    "n_total": None,
                    "uncovered_final": None,
                    "n_pairs": None,
                    "n_batches": None,
                    "total_time": time.time() - t0,
                    "error_message": str(e),
                }
                rows.append(row)

            pd.DataFrame(rows).to_csv(output_csv_path, index=False)

    results_table = pd.DataFrame(rows)
    results_table.to_csv(output_csv_path, index=False)
    return results_table, improved_results


def run_full_experiment_grid(
    df_nodes: pd.DataFrame,
    k_values,
    pipeline_time_limits,
    pair_hops_values,
    pair_time_limits,
    pipeline_output_csv: str = "outputs/pipeline_experiments.csv",
    pairwise_output_csv: str = "outputs/pairwise_experiments.csv",
    **pipeline_kwargs,
):
    """
    Full grid:
    1) pipeline over multiple k and time limits
    2) pairwise improvement over multiple hops and pairwise time limits
    """
    pipeline_df, pipeline_full_results = run_pipeline_experiments(
        df_nodes=df_nodes,
        k_values=k_values,
        pipeline_time_limits=pipeline_time_limits,
        output_csv_path=pipeline_output_csv,
        **pipeline_kwargs,
    )

    pairwise_df, pairwise_full_results = run_pairwise_experiments(
        base_results_list=pipeline_full_results,
        pair_hops_values=pair_hops_values,
        pair_time_limits=pair_time_limits,
        output_csv_path=pairwise_output_csv,
    )

    return {
        "pipeline_df": pipeline_df,
        "pairwise_df": pairwise_df,
        "pipeline_full_results": pipeline_full_results,
        "pairwise_full_results": pairwise_full_results,
    }