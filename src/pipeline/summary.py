import numpy as np
import pandas as pd


def summarize_cluster_results(cluster_results: dict[int, dict]) -> pd.DataFrame:
    """
    Build a summary DataFrame of all cluster-level results.

    Parameters
    ----------
    cluster_results : dict[int, dict]
        Output of solve_all_cluster_subproblems_parallel.

    Returns
    -------
    pd.DataFrame
        One row per cluster with key metrics.
    """
    rows = []

    for k in sorted(cluster_results):
        r = cluster_results[k]

        rows.append(
            {
                "cluster": k,
                "status": r.get("status"),
                "core_size": r.get("core_size"),
                "buffer_size": r.get("buffer_size"),
                "extended_size": r.get("extended_size"),
                "lp_obj": r.get("lp_obj"),
                "best_alpha": r.get("best_alpha"),
                "core_covered_by_core_only": r.get("core_covered_by_core_only"),
                "local_solution_size_before_prune": (
                    len(r["selected_local"]) if r.get("selected_local") is not None else np.nan
                ),
                "local_solution_size_after_prune": (
                    len(r["pruned_local"]) if r.get("pruned_local") is not None else np.nan
                ),
                "global_selected_all": (
                    len(r["selected_global_all"]) if r.get("selected_global_all") is not None else np.nan
                ),
                "global_selected_core_only": (
                    len(r["selected_global_core_only"]) if r.get("selected_global_core_only") is not None else np.nan
                ),
                "lp_time": r.get("lp_time"),
                "greedy_time": r.get("greedy_time"),
                "prune_time": r.get("prune_time"),
                "total_time": r.get("total_time"),
                "difficulty": r.get("difficulty"),
                "internal_edges": r.get("internal_edges"),
                "time_limit_used": r.get("time_limit_used"),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values("cluster")
        .reset_index(drop=True)
    )


def summarize_alpha_trials(cluster_results: dict[int, dict]) -> pd.DataFrame:
    """
    Build a summary of alpha trials (if present).

    Parameters
    ----------
    cluster_results : dict[int, dict]

    Returns
    -------
    pd.DataFrame
        One row per (cluster, alpha) trial.
        Returns empty DataFrame if no alpha_trials exist.
    """
    rows = []

    for k in sorted(cluster_results):
        r = cluster_results[k]

        for trial in r.get("alpha_trials", []):
            rows.append(
                {
                    "cluster": k,
                    "alpha": trial.get("alpha"),
                    "core_covered_by_core_only": trial.get("core_covered_by_core_only"),
                    "local_solution_size_after_prune": (
                        len(trial["pruned_local"]) if trial.get("pruned_local") is not None else np.nan
                    ),
                    "global_selected_core_only": (
                        len(trial["selected_global_core_only"])
                        if trial.get("selected_global_core_only") is not None
                        else np.nan
                    ),
                }
            )

    if not rows:
        return pd.DataFrame()

    return (
        pd.DataFrame(rows)
        .sort_values(["cluster", "alpha"])
        .reset_index(drop=True)
    )