from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import matplotlib.pyplot as plt


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def make_run_folder(base_output_dir: str | Path, d_du: float, d_cu: float) -> Path:
    run_name = f"dDU_{d_du}_dCU_{d_cu}".replace(".", "p")
    run_dir = Path(base_output_dir) / "hierarchy_runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def build_hierarchy_metrics(
    ru_du_results: dict[str, Any],
    du_cu_results: dict[str, Any],
    pipeline_results: dict[str, Any],
    pairwise_results: dict[str, Any],
    second_level_summary: dict[str, Any],
    d_du: float,
    d_cu: float,
) -> dict[str, Any]:
    ru_du_assignment = ru_du_results["assignment_df"]
    du_cu_assignment = du_cu_results["assignment_df"]

    pipeline_time = float(pipeline_results["pipeline_summary"].get("total_time", 0.0))
    pairwise_time = float(pairwise_results["summary"].get("total_time", 0.0))
    cu_time = float(second_level_summary.get("solve_time", 0.0))

    metrics = {
        "d_du": d_du,
        "d_cu": d_cu,

        "n_ru": int(ru_du_results["n_ru"]),
        "n_du": int(ru_du_results["n_du"]),
        "n_cu": int(du_cu_results["n_cu"]),

        "avg_ru_per_du": float(ru_du_results["avg_ru_per_du"]),
        "avg_du_per_cu": float(du_cu_results["avg_du_per_cu"]),

        "max_ru_du_distance_km": float(ru_du_results["max_ru_du_distance_km"]),
        "mean_ru_du_distance_km": float(ru_du_results["mean_ru_du_distance_km"]),
        "median_ru_du_distance_km": float(ru_du_results["median_ru_du_distance_km"]),
        "total_ru_du_distance_km": float(ru_du_assignment["distance_km"].sum()),

        "max_du_cu_distance_km": float(du_cu_results["max_du_cu_distance_km"]),
        "mean_du_cu_distance_km": float(du_cu_results["mean_du_cu_distance_km"]),
        "median_du_cu_distance_km": float(du_cu_results["median_du_cu_distance_km"]),
        "total_du_cu_distance_km": float(du_cu_assignment["distance_km"].sum()),

        "pipeline_total_time": pipeline_time,
        "pairwise_total_time": pairwise_time,
        "cu_total_time": cu_time,
        "overall_total_time": pipeline_time + pairwise_time + cu_time,

        "pipeline_final_du_before_pairwise": int(len(pipeline_results["final_selected"])),
        "pairwise_final_du": int(len(pairwise_results["final_selected"])),
        "pairwise_gain": int(
            len(pipeline_results["final_selected"]) - len(pairwise_results["final_selected"])
        ),

        "du_coverage_ok": bool(pairwise_results["summary"].get("coverage_ok", False)),
        "du_covered": int(pairwise_results["summary"].get("covered", 0)),
        "du_n_total": int(pairwise_results["summary"].get("n_total", 0)),
        "du_uncovered_final": int(pairwise_results["summary"].get("uncovered_final", 0)),

        "cu_coverage_ok": bool(second_level_summary.get("coverage_ok", False)),
        "cu_covered": int(second_level_summary.get("covered", 0)),
        "cu_n_total": int(second_level_summary.get("n_total", 0)),
    }

    return metrics


def save_json(data: dict[str, Any], output_path: str | Path) -> None:
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def save_metrics_files(metrics: dict[str, Any], run_dir: str | Path) -> None:
    run_dir = Path(run_dir)

    save_json(metrics, run_dir / "summary_metrics.json")
    pd.DataFrame([metrics]).to_csv(run_dir / "summary_metrics.csv", index=False)


def save_node_tables(
    df_ru: pd.DataFrame,
    df_du: pd.DataFrame,
    selected_du_global_indices: list[int],
    selected_cu_local_indices: list[int],
    selected_cu_global_indices: list[int],
    run_dir: str | Path,
) -> None:
    run_dir = Path(run_dir)

    df_ru_out = df_ru.copy().reset_index().rename(columns={"index": "ru_global_id"})
    df_ru_out.to_csv(run_dir / "ru_nodes.csv", index=False)

    df_du_out = df_du.copy().reset_index().rename(columns={"index": "du_local_id"})
    if "original_node_id" in df_du_out.columns:
        df_du_out = df_du_out.rename(columns={"original_node_id": "du_global_id"})
    else:
        df_du_out["du_global_id"] = selected_du_global_indices
    df_du_out["is_selected_du"] = True
    df_du_out.to_csv(run_dir / "du_nodes.csv", index=False)

    df_cu_out = df_du_out[df_du_out["du_local_id"].isin(selected_cu_local_indices)].copy()
    df_cu_out["cu_local_id"] = df_cu_out["du_local_id"]
    df_cu_out["cu_global_id"] = selected_cu_global_indices
    df_cu_out.to_csv(run_dir / "cu_nodes.csv", index=False)


def save_assignment_tables(
    ru_du_results: dict[str, Any],
    du_cu_results: dict[str, Any],
    run_dir: str | Path,
) -> None:
    run_dir = Path(run_dir)

    ru_du_results["assignment_df"].to_csv(run_dir / "ru_to_du_assignment.csv", index=False)
    du_cu_results["assignment_df"].to_csv(run_dir / "du_to_cu_assignment.csv", index=False)

    ru_du_results["load_per_du"].to_csv(run_dir / "ru_du_loads.csv", index=False)
    du_cu_results["load_per_cu"].to_csv(run_dir / "du_cu_loads.csv", index=False)


def append_experiment_summary(
    metrics: dict[str, Any],
    summary_csv_path: str | Path,
) -> None:
    summary_csv_path = Path(summary_csv_path)
    summary_csv_path.parent.mkdir(parents=True, exist_ok=True)

    df_new = pd.DataFrame([metrics])

    if summary_csv_path.exists():
        df_old = pd.read_csv(summary_csv_path)
        df_all = pd.concat([df_old, df_new], ignore_index=True)
        df_all = df_all.drop_duplicates(subset=["d_du", "d_cu"], keep="last")
    else:
        df_all = df_new

    df_all.to_csv(summary_csv_path, index=False)


def export_hierarchy_run(
    df_ru: pd.DataFrame,
    df_du: pd.DataFrame,
    selected_du_global_indices: list[int],
    selected_cu_local_indices: list[int],
    selected_cu_global_indices: list[int],
    ru_du_results: dict[str, Any],
    du_cu_results: dict[str, Any],
    pipeline_results: dict[str, Any],
    pairwise_results: dict[str, Any],
    second_level_summary: dict[str, Any],
    d_du: float,
    d_cu: float,
    base_output_dir: str | Path = "outputs",
) -> dict[str, Any]:
    ensure_dir(base_output_dir)
    run_dir = make_run_folder(base_output_dir, d_du=d_du, d_cu=d_cu)

    metrics = build_hierarchy_metrics(
        ru_du_results=ru_du_results,
        du_cu_results=du_cu_results,
        pipeline_results=pipeline_results,
        pairwise_results=pairwise_results,
        second_level_summary=second_level_summary,
        d_du=d_du,
        d_cu=d_cu,
    )

    metadata = {
        "d_du": d_du,
        "d_cu": d_cu,
        "n_ru": len(df_ru),
        "n_du": len(selected_du_global_indices),
        "n_cu": len(selected_cu_local_indices),
    }

    save_json(metadata, run_dir / "metadata.json")
    save_metrics_files(metrics, run_dir)

    save_node_tables(
        df_ru=df_ru,
        df_du=df_du,
        selected_du_global_indices=selected_du_global_indices,
        selected_cu_local_indices=selected_cu_local_indices,
        selected_cu_global_indices=selected_cu_global_indices,
        run_dir=run_dir,
    )

    save_assignment_tables(
        ru_du_results=ru_du_results,
        du_cu_results=du_cu_results,
        run_dir=run_dir,
    )

    append_experiment_summary(
        metrics=metrics,
        summary_csv_path=Path(base_output_dir) / "experiments_summary.csv",
    )

    return {
        "run_dir": str(run_dir),
        "metrics": metrics,
    }