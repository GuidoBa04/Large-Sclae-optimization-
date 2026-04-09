from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from src.data.load import load_and_clean_sites, filter_operator
from src.pipeline.large_scale import large_scale_mds_pipeline
from src.improvement.pairwise import improve_solution_by_cluster_pairs_threaded

from src.hierarchy.cu import solve_second_level_cu_mds, attach_second_level_results
from src.hierarchy.assignment import summarize_ru_du, summarize_du_cu
from src.hierarchy.summary import print_hierarchy_summary

from src.outputs.export import export_hierarchy_run
from src.visualization.hierarchy_plots import save_hierarchy_plots


PIPELINE_K = 10

PAIR_HOPS_BOUNDARY = 5
PAIR_HOPS_CANDIDATE = 5
PAIR_TIME_LIMIT = 120

TEST_CONFIGS = [
    (5, 20),
    (8, 30),
    (10, 40),
    (15, 60),
    (20, 80),
    (30, 90),
    (40, 100)
]


def get_pipeline_time_limits(d_du: float) -> tuple[int, int]:
    if d_du <= 8:
        return 240, 900
    if d_du <= 10:
        return 300, 1200
    if d_du <= 15:
        return 420, 1500
    if d_du <= 20:
        return 600, 1800
    return 900, 2400


def get_cu_time_limit(d_cu: float) -> int:
    if d_cu <= 30:
        return 600
    if d_cu <= 40:
        return 1200
    if d_cu <= 60:
        return 1800
    return 3600


def run_one_configuration(
    df_orange: pd.DataFrame,
    d_du: float,
    d_cu: float,
    base_output_dir: str | Path,
) -> dict:
    easy_time_limit, hard_time_limit = get_pipeline_time_limits(d_du)
    cu_time_limit = get_cu_time_limit(d_cu)

    print("\n" + "=" * 80)
    print(f"RUN CONFIGURATION | d_DU={d_du} km | d_CU={d_cu} km")
    print(f"Pipeline time limits: easy={easy_time_limit}, hard={hard_time_limit}")
    print(f"CU time limit: {cu_time_limit}")
    print("=" * 80)

    # --------------------------------------------------
    # 1) First-level MDS: RU -> DU
    # --------------------------------------------------
    results = large_scale_mds_pipeline(
        df_nodes=df_orange,
        d_min=d_du,
        initial_k=PIPELINE_K,
        random_state=42,
        n_init=20,
        easy_time_limit=easy_time_limit,
        hard_time_limit=hard_time_limit,
        internal_edges_threshold=400000,
        lp_msg=False,
        max_workers=6,
        do_repair=True,
        do_global_prune=True,
        buffer_depth=3,
    )

    print("\n=== PIPELINE SUMMARY ===")
    for key, value in results["pipeline_summary"].items():
        print(f"{key}: {value}")

    # --------------------------------------------------
    # 2) Pairwise improvement on DU placement
    # --------------------------------------------------
    improved = improve_solution_by_cluster_pairs_threaded(
        results=results,
        initial_selected=results["final_selected"],
        hops_boundary=PAIR_HOPS_BOUNDARY,
        hops_candidate=PAIR_HOPS_CANDIDATE,
        time_limit=PAIR_TIME_LIMIT,
        threads=1,
        max_workers=4,
        do_prune=True,
        log_output=False,
        verbose=True,
    )

    print("\n=== PAIRWISE SUMMARY ===")
    for key, value in improved["summary"].items():
        print(f"{key}: {value}")

    # --------------------------------------------------
    # 3) Second-level MDS: DU -> CU
    # --------------------------------------------------
    second_level = solve_second_level_cu_mds(
        df_ru=df_orange,
        selected_du_global_indices=sorted(improved["final_selected"]),
        d_du=d_cu,
        time_limit=cu_time_limit,
        log_output=False,
        threads=1,
    )

    improved = attach_second_level_results(improved, second_level)

    print("\n=== SECOND-LEVEL CU SUMMARY ===")
    for key, value in improved["second_level_summary"].items():
        print(f"{key}: {value}")

    # --------------------------------------------------
    # 4) Hierarchy summaries
    # --------------------------------------------------
    ru_du_results = summarize_ru_du(
        df_ru=df_orange,
        du_indices_global=improved["selected_du_global_indices"],
        max_distance_km=d_du,
    )

    du_cu_results = summarize_du_cu(
        df_du=improved["df_du"],
        cu_indices_local=improved["selected_cu_local_indices"],
        max_distance_km=d_cu,
    )

    print()
    print_hierarchy_summary(ru_du_results, du_cu_results)

    # --------------------------------------------------
    # 5) Export all outputs
    # --------------------------------------------------
    export_info = export_hierarchy_run(
        df_ru=df_orange,
        df_du=improved["df_du"],
        selected_du_global_indices=improved["selected_du_global_indices"],
        selected_cu_local_indices=improved["selected_cu_local_indices"],
        selected_cu_global_indices=improved["selected_cu_global_indices"],
        ru_du_results=ru_du_results,
        du_cu_results=du_cu_results,
        pipeline_results=results,
        pairwise_results=improved,
        second_level_summary=improved["second_level_summary"],
        d_du=d_du,
        d_cu=d_cu,
        base_output_dir=base_output_dir,
    )

    save_hierarchy_plots(
        df_nodes=df_orange,
        du_indices=improved["selected_du_global_indices"],
        cu_indices_global=improved["selected_cu_global_indices"],
        ru_du_results=ru_du_results,
        du_cu_results=du_cu_results,
        run_dir=export_info["run_dir"],
        bins=30,
    )

    pipeline_final_size = len(results["final_selected"])
    improved_final_size = len(improved["final_selected"])
    n_cu = len(improved["selected_cu_local_indices"])

    total_time = (
        results["pipeline_summary"].get("total_time", 0.0)
        + improved["summary"].get("total_time", 0.0)
        + improved["second_level_summary"].get("solve_time", 0.0)
    )

    print("\n=== FINAL COMBINED RESULT ===")
    print(f"Pipeline final DU size : {pipeline_final_size}")
    print(f"Improved final DU size : {improved_final_size}")
    print(f"Final CU size          : {n_cu}")
    print(f"Total DU gain          : {pipeline_final_size - improved_final_size}")
    print(f"Approx total time      : {total_time:.6f} s")
    print(f"Exported to            : {export_info['run_dir']}")

    return {
        "d_du": d_du,
        "d_cu": d_cu,
        "run_dir": export_info["run_dir"],
        "metrics": export_info["metrics"],
    }


def main() -> None:
    file_path = r"C:\Users\bapti\Documents\projet central\Large Scale Opt\assigment_2\2025_T3_sites_Metropole.csv"

    run_tag = datetime.now().strftime("batch_%Y%m%d_%H%M%S")
    base_output_dir = Path("outputs") / run_tag
    base_output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Batch outputs will be saved in: {base_output_dir}")

    df = load_and_clean_sites(file_path)
    df_orange = filter_operator(df, operator="Orange")

    all_results = []

    for d_du, d_cu in TEST_CONFIGS:
        try:
            run_result = run_one_configuration(
                df_orange=df_orange,
                d_du=d_du,
                d_cu=d_cu,
                base_output_dir=base_output_dir,
            )
            all_results.append(run_result["metrics"])
        except Exception as exc:
            print(f"\n[ERROR] Run failed for d_DU={d_du}, d_CU={d_cu}")
            print(type(exc).__name__, exc)

    if all_results:
        df_summary = pd.DataFrame(all_results)
        summary_path = base_output_dir / "batch_summary.csv"
        df_summary.to_csv(summary_path, index=False)

        print("\n" + "=" * 80)
        print("BATCH FINISHED")
        print(f"Successful runs: {len(all_results)}/{len(TEST_CONFIGS)}")
        print(f"Batch summary saved to: {summary_path}")
        print("=" * 80)


if __name__ == "__main__":
    main()