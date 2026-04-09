from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import pandas as pd

from src.graph.construct import construct_graph
from src.optimization.ilp import solve_mds_ilp_gurobi
from src.postprocess.merge import check_cover


@dataclass
class SecondLevelMDSResult:
    df_du: pd.DataFrame
    graph_du: dict[int, set[int]]
    selected_du_global_indices: list[int]
    selected_cu_local_indices: list[int]
    selected_cu_global_indices: list[int]
    objective_value: float | None
    solve_time: float
    coverage_ok: bool
    covered: int
    n_total: int
    d_du: float


def solve_second_level_cu_mds(
    df_ru: pd.DataFrame,
    selected_du_global_indices: list[int],
    d_du: float = 40.0,
    time_limit: float | None = 36000,
    log_output: bool = False,
    threads: int = 1,
) -> SecondLevelMDSResult:
    """
    Build the DU graph from the selected DUs and solve a second MDS
    to determine CU placement.

    Parameters
    ----------
    df_ru : pd.DataFrame
        Original RU/site dataframe.
    selected_du_global_indices : list[int]
        Global RU indices selected as DUs.
    d_du : float
        DU-CU coverage threshold in kilometers.
    time_limit : float | None
        Gurobi time limit for the second-level MDS.
    log_output : bool
        Whether to enable Gurobi logs.
    threads : int
        Number of Gurobi threads.

    Returns
    -------
    SecondLevelMDSResult
    """
    selected_du_global_indices = sorted(selected_du_global_indices)

    df_du = df_ru.iloc[selected_du_global_indices].copy()
    df_du["original_node_id"] = df_du.index
    df_du = df_du.reset_index(drop=True)

    graph_du = construct_graph(df_du, d_min=d_du)

    _, selected_cu_local, obj_cu, elapsed_cu = solve_mds_ilp_gurobi(
        graph_du,
        time_limit=time_limit,
        log_output=log_output,
        threads=threads,
    )

    if selected_cu_local is None:
        raise RuntimeError("Second-level CU ILP failed: no feasible solution returned.")

    selected_cu_local = sorted(selected_cu_local)

    coverage_ok, covered, n_total = check_cover(graph_du, selected_cu_local)

    selected_cu_global = (
        df_du.loc[selected_cu_local, "original_node_id"]
        .astype(int)
        .tolist()
    )

    return SecondLevelMDSResult(
        df_du=df_du,
        graph_du=graph_du,
        selected_du_global_indices=selected_du_global_indices,
        selected_cu_local_indices=selected_cu_local,
        selected_cu_global_indices=selected_cu_global,
        objective_value=obj_cu,
        solve_time=elapsed_cu,
        coverage_ok=coverage_ok,
        covered=covered,
        n_total=n_total,
        d_du=d_du,
    )


def attach_second_level_results(
    results: dict[str, Any],
    second_level: SecondLevelMDSResult,
) -> dict[str, Any]:
    """
    Return a shallow copy of `results` enriched with second-level CU outputs.
    """
    out = dict(results)

    out.update({
        "df_du": second_level.df_du,
        "graph_du": second_level.graph_du,
        "selected_du_global_indices": second_level.selected_du_global_indices,
        "selected_cu_local_indices": second_level.selected_cu_local_indices,
        "selected_cu_global_indices": second_level.selected_cu_global_indices,
        "second_level_summary": {
            "n_du": len(second_level.selected_du_global_indices),
            "n_cu": len(second_level.selected_cu_local_indices),
            "avg_du_per_cu": len(second_level.df_du) / len(second_level.selected_cu_local_indices),
            "coverage_ok": second_level.coverage_ok,
            "covered": second_level.covered,
            "n_total": second_level.n_total,
            "d_du": second_level.d_du,
            "objective_value": second_level.objective_value,
            "solve_time": second_level.solve_time,
        },
    })

    return out