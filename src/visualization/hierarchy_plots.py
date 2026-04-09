from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


def plot_ru_du_cu(
    df_nodes,
    du_indices,
    cu_indices_global,
    title="France - RU / DU / CU",
    figsize=(11, 11),
    ru_size=5,
    du_size=18,
    cu_size=90,
    save_path: str | Path | None = None,
    show: bool = False,
):
    du_indices = list(du_indices)
    cu_indices_global = list(cu_indices_global)

    plt.figure(figsize=figsize)

    plt.scatter(
        df_nodes["longitude"],
        df_nodes["latitude"],
        s=ru_size,
        alpha=0.20,
        label="RU"
    )

    plt.scatter(
        df_nodes.iloc[du_indices]["longitude"],
        df_nodes.iloc[du_indices]["latitude"],
        s=du_size,
        alpha=0.85,
        label="DU"
    )

    plt.scatter(
        df_nodes.iloc[cu_indices_global]["longitude"],
        df_nodes.iloc[cu_indices_global]["latitude"],
        s=cu_size,
        alpha=1.0,
        marker="^",
        edgecolors="black",
        linewidths=0.8,
        label="CU"
    )

    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title(title)
    plt.axis("equal")
    plt.legend()
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()

    plt.close()


def plot_distance_histogram(
    distances_km,
    title,
    bins=30,
    save_path: str | Path | None = None,
    show: bool = False,
):
    plt.figure(figsize=(8, 5))
    plt.hist(distances_km, bins=bins, edgecolor="black", alpha=0.8)
    plt.xlabel("Distance (km)")
    plt.ylabel("Count")
    plt.title(title)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()

    plt.close()


def save_hierarchy_plots(
    df_nodes,
    du_indices,
    cu_indices_global,
    ru_du_results,
    du_cu_results,
    run_dir,
    bins=30,
):
    run_dir = Path(run_dir)

    plot_ru_du_cu(
        df_nodes=df_nodes,
        du_indices=du_indices,
        cu_indices_global=cu_indices_global,
        title="France - RU, DU and CU",
        save_path=run_dir / "ru_du_cu_map.png",
        show=False,
    )

    plot_distance_histogram(
        ru_du_results["assignment_df"]["distance_km"],
        title="Histogram of RU-DU distances",
        bins=bins,
        save_path=run_dir / "ru_du_histogram.png",
        show=False,
    )

    plot_distance_histogram(
        du_cu_results["assignment_df"]["distance_km"],
        title="Histogram of DU-CU distances",
        bins=bins,
        save_path=run_dir / "du_cu_histogram.png",
        show=False,
    )