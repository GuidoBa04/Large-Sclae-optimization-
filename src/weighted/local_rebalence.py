from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def _parse_int_list(x: str) -> list[int]:
    if pd.isna(x) or str(x).strip() == "":
        return []
    return [int(v) for v in str(x).split(",") if str(v).strip() != ""]


def rebalance_cluster_buffer_du_counts(
    df_nodes: pd.DataFrame,
    pipeline_results: dict[str, Any],
    initial_selected: set[int] | list[int],
    targets_csv_path: str | Path,
    d_min: float,
    time_limit: int,
    threads: int = 1,
    max_workers: int = 4,
    log_output: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Weighted simplifié:
    - lit les cibles par (cluster + buffer) issues de la phase classique
    - ré-optimise localement chaque sous-problème
    - impose/guide un nombre local de DU
    - ne modifie pas le reste du graphe
    """

    # IMPORTANT:
    # ici on suppose que pipeline_results contient assez d'infos
    # pour reconstruire les sous-problèmes locaux.
    # Si tu as déjà une fonction locale existante, branche-la ici.

    df_targets = pd.read_csv(targets_csv_path)

    current_selected = set(initial_selected)
    local_logs: list[dict[str, Any]] = []

    for _, row in df_targets.iterrows():
        cluster_id = int(row["cluster_id"])
        local_nodes = set(_parse_int_list(row["local_nodes"]))
        target_n_du = int(row["n_selected_local_du"])

        if verbose:
            print(
                f"[WEIGHTED] cluster={cluster_id} | "
                f"local_nodes={len(local_nodes)} | target_n_du={target_n_du}"
            )

        # ------------------------------------------------------------------
        # ICI tu branches ton solve local weighted réel
        # ------------------------------------------------------------------
        #
        # Il faut une fonction du type:
        #
        # selected_local_weighted = solve_local_weighted_cluster_buffer(
        #     df_nodes=df_nodes,
        #     local_nodes=local_nodes,
        #     initial_selected=current_selected,
        #     d_min=d_min,
        #     target_n_du=target_n_du,
        #     time_limit=time_limit,
        #     threads=threads,
        #     log_output=log_output,
        # )
        #
        # Pour l'instant, on met un placeholder minimal:
        #
        selected_local_weighted = sorted(
            list(local_nodes.intersection(current_selected))
        )[:target_n_du]

        # on remplace uniquement la partie locale
        current_selected.difference_update(local_nodes)
        current_selected.update(selected_local_weighted)

        local_logs.append({
            "cluster_id": cluster_id,
            "target_n_du": target_n_du,
            "obtained_n_du": len(selected_local_weighted),
            "n_local_nodes": len(local_nodes),
        })

    summary = {
        "n_local_rebalanced_clusters": len(local_logs),
        "final_size": len(current_selected),
        "total_time": 0.0,
    }

    # structure compatible avec le reste du pipeline
    out = dict(pipeline_results)
    out["final_selected"] = sorted(current_selected)
    out["selected_du_global_indices"] = sorted(current_selected)
    out["summary"] = summary
    out["weighted_local_logs"] = local_logs

    return out