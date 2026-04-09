from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree


def haversine_distances_to_selected(
    df_all: pd.DataFrame,
    df_selected: pd.DataFrame,
    lat_col: str = "latitude",
    lon_col: str = "longitude",
) -> tuple[np.ndarray, np.ndarray]:
    """
    For each point in df_all, return:
    - distance to the nearest selected point (km)
    - local index in df_selected of that nearest point
    """
    if len(df_selected) == 0:
        raise ValueError("df_selected must not be empty.")

    coords_all = np.radians(df_all[[lat_col, lon_col]].to_numpy())
    coords_sel = np.radians(df_selected[[lat_col, lon_col]].to_numpy())

    tree = BallTree(coords_sel, metric="haversine")
    distances_rad, indices = tree.query(coords_all, k=1)

    distances_km = distances_rad[:, 0] * 6371.0
    nearest_selected_local_idx = indices[:, 0]

    return distances_km, nearest_selected_local_idx


def assign_to_nearest_selected(
    df_all: pd.DataFrame,
    df_selected: pd.DataFrame,
    selected_global_ids: list[int] | np.ndarray | None = None,
    max_distance_km: float | None = None,
    lat_col: str = "latitude",
    lon_col: str = "longitude",
) -> pd.DataFrame:
    """
    Assign each point in df_all to the nearest point in df_selected.
    """
    distances_km, nearest_local = haversine_distances_to_selected(
        df_all=df_all,
        df_selected=df_selected,
        lat_col=lat_col,
        lon_col=lon_col,
    )

    if selected_global_ids is None:
        selected_global_ids = list(df_selected.index)

    selected_global_ids = np.asarray(selected_global_ids)

    assignment_df = pd.DataFrame({
        "point_local_id": np.arange(len(df_all)),
        "assigned_selected_local_id": nearest_local,
        "assigned_selected_global_id": selected_global_ids[nearest_local],
        "distance_km": distances_km,
    })

    if max_distance_km is not None:
        bad = assignment_df[assignment_df["distance_km"] > max_distance_km]
        if len(bad) > 0:
            raise ValueError(
                f"{len(bad)} points are at distance > {max_distance_km} km from their nearest selected site."
            )

    return assignment_df


def summarize_ru_du(
    df_ru: pd.DataFrame,
    du_indices_global: list[int],
    max_distance_km: float | None = None,
    lat_col: str = "latitude",
    lon_col: str = "longitude",
) -> dict[str, Any]:
    """
    Summary for the first level RU -> DU.
    """
    du_indices_global = list(du_indices_global)
    df_du_global = df_ru.iloc[du_indices_global].copy()

    assignment_df = assign_to_nearest_selected(
        df_all=df_ru,
        df_selected=df_du_global,
        selected_global_ids=du_indices_global,
        max_distance_km=max_distance_km,
        lat_col=lat_col,
        lon_col=lon_col,
    )

    load_per_du = (
        assignment_df["assigned_selected_global_id"]
        .value_counts()
        .sort_index()
        .rename("n_ru_served")
        .reset_index()
        .rename(columns={"index": "du_global_id"})
    )

    distance_stats = assignment_df["distance_km"].agg(["mean", "max", "min", "median"])

    return {
        "n_ru": len(df_ru),
        "n_du": len(du_indices_global),
        "avg_ru_per_du": len(df_ru) / len(du_indices_global),
        "max_ru_du_distance_km": float(distance_stats["max"]),
        "mean_ru_du_distance_km": float(distance_stats["mean"]),
        "median_ru_du_distance_km": float(distance_stats["median"]),
        "assignment_df": assignment_df,
        "load_per_du": load_per_du,
    }


def summarize_du_cu(
    df_du: pd.DataFrame,
    cu_indices_local: list[int],
    max_distance_km: float | None = None,
    lat_col: str = "latitude",
    lon_col: str = "longitude",
) -> dict[str, Any]:
    """
    Summary for the second level DU -> CU.

    df_du must be the local DU dataframe, indexed from 0 to n_du-1.
    """
    cu_indices_local = list(cu_indices_local)
    df_cu_local = df_du.iloc[cu_indices_local].copy()

    assignment_df = assign_to_nearest_selected(
        df_all=df_du,
        df_selected=df_cu_local,
        selected_global_ids=cu_indices_local,
        max_distance_km=max_distance_km,
        lat_col=lat_col,
        lon_col=lon_col,
    )

    load_per_cu = (
        assignment_df["assigned_selected_global_id"]
        .value_counts()
        .sort_index()
        .rename("n_du_served")
        .reset_index()
        .rename(columns={"index": "cu_local_id"})
    )

    distance_stats = assignment_df["distance_km"].agg(["mean", "max", "min", "median"])

    return {
        "n_du": len(df_du),
        "n_cu": len(cu_indices_local),
        "avg_du_per_cu": len(df_du) / len(cu_indices_local),
        "max_du_cu_distance_km": float(distance_stats["max"]),
        "mean_du_cu_distance_km": float(distance_stats["mean"]),
        "median_du_cu_distance_km": float(distance_stats["median"]),
        "assignment_df": assignment_df,
        "load_per_cu": load_per_cu,
    }