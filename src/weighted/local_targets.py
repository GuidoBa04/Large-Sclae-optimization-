from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def extract_cluster_buffer_du_targets(pipeline_results: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Transforme pipeline_results['cluster_buffer_records']
    en lignes tabulaires pour sauvegarde CSV.
    """
    records = pipeline_results.get("cluster_buffer_records", [])
    rows: list[dict[str, Any]] = []

    for rec in records:
        cluster_id = rec["cluster_id"]
        buffer_clusters = rec.get("buffer_clusters", [])
        local_nodes = rec.get("local_nodes", [])
        selected_local_du = rec.get("selected_local_du", [])

        rows.append({
            "cluster_id": cluster_id,
            "buffer_clusters": ",".join(map(str, buffer_clusters)),
            "cluster_plus_buffer": ",".join(map(str, [cluster_id] + list(buffer_clusters))),
            "n_local_nodes": len(local_nodes),
            "n_selected_local_du": len(selected_local_du),
            "selected_local_du": ",".join(map(str, selected_local_du)),
            "local_nodes": ",".join(map(str, local_nodes)),
        })

    return rows


def save_cluster_buffer_targets_csv(
    target_rows: list[dict[str, Any]],
    output_dir: str | Path,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(target_rows)
    out_path = output_dir / "cluster_buffer_du_targets.csv"
    df.to_csv(out_path, index=False)
    return out_path