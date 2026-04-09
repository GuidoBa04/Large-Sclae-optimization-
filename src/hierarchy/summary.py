from __future__ import annotations


def format_hierarchy_summary(
    ru_du_results: dict,
    du_cu_results: dict,
) -> dict[str, float | int]:
    """
    Build a compact hierarchy summary dictionary.
    """
    return {
        "n_ru": ru_du_results["n_ru"],
        "n_du": ru_du_results["n_du"],
        "avg_ru_per_du": ru_du_results["avg_ru_per_du"],
        "max_ru_du_distance_km": ru_du_results["max_ru_du_distance_km"],
        "mean_ru_du_distance_km": ru_du_results["mean_ru_du_distance_km"],
        "median_ru_du_distance_km": ru_du_results["median_ru_du_distance_km"],
        "n_cu": du_cu_results["n_cu"],
        "avg_du_per_cu": du_cu_results["avg_du_per_cu"],
        "max_du_cu_distance_km": du_cu_results["max_du_cu_distance_km"],
        "mean_du_cu_distance_km": du_cu_results["mean_du_cu_distance_km"],
        "median_du_cu_distance_km": du_cu_results["median_du_cu_distance_km"],
    }


def print_hierarchy_summary(
    ru_du_results: dict,
    du_cu_results: dict,
) -> None:
    print("=== RU -> DU ===")
    print(f"Number of DUs: {ru_du_results['n_du']}")
    print(f"Average number of RUs served per DU: {ru_du_results['avg_ru_per_du']:.3f}")
    print(f"Maximum RU-DU distance (km): {ru_du_results['max_ru_du_distance_km']:.3f}")
    print(f"Mean RU-DU distance (km): {ru_du_results['mean_ru_du_distance_km']:.3f}")
    print(f"Median RU-DU distance (km): {ru_du_results['median_ru_du_distance_km']:.3f}")
    print()

    print("=== DU -> CU ===")
    print(f"Number of CUs: {du_cu_results['n_cu']}")
    print(f"Average number of DUs served per CU: {du_cu_results['avg_du_per_cu']:.3f}")
    print(f"Maximum DU-CU distance (km): {du_cu_results['max_du_cu_distance_km']:.3f}")
    print(f"Mean DU-CU distance (km): {du_cu_results['mean_du_cu_distance_km']:.3f}")
    print(f"Median DU-CU distance (km): {du_cu_results['median_du_cu_distance_km']:.3f}")