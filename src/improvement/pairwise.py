import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.optimization.pruning import prune_dominating_set
from src.postprocess.merge import check_cover_flexible
from src.improvement.utils import (
    get_cluster_labels_from_results,
    get_adjacent_cluster_pairs,
)
from src.improvement.local_pair import improve_one_cluster_pair
from time import perf_counter


def _run_one_cluster_pair_job_safe(args: tuple) -> dict:
    """
    Safe wrapper for one pairwise improvement job.

    Returns a structured result, including traceback on failure.
    """
    try:
        (
            graph,
            clusters,
            current_selected,
            pair,
            hops_boundary,
            hops_candidate,
            time_limit,
            threads,
            do_prune,
            log_output,
            verbose,
        ) = args

        a, b = pair

        new_selected, info = improve_one_cluster_pair(
            graph=graph,
            clusters=clusters,
            current_selected=current_selected,
            cluster_a=a,
            cluster_b=b,
            hops_boundary=hops_boundary,
            hops_candidate=hops_candidate,
            time_limit=time_limit,
            threads=threads,
            do_prune=do_prune,
            log_output=log_output,
            verbose=verbose,
        )

        return {
            "ok": True,
            "pair": pair,
            "new_selected": set(new_selected),
            "info": info,
        }

    except Exception as e:
        return {
            "ok": False,
            "pair": args[3] if len(args) > 3 else None,
            "error_type": type(e).__name__,
            "error_message": str(e),
            "traceback": traceback.format_exc(),
        }


def _build_disjoint_pair_batches(
    cluster_pairs: list[tuple[int, int]],
) -> list[list[tuple[int, int]]]:
    """
    Partition cluster pairs into batches of disjoint pairs.

    Within each batch, no cluster appears in more than one pair.
    """
    remaining = list(cluster_pairs)
    batches = []

    while remaining:
        used_clusters = set()
        batch = []
        next_remaining = []

        for a, b in remaining:
            if a not in used_clusters and b not in used_clusters:
                batch.append((a, b))
                used_clusters.add(a)
                used_clusters.add(b)
            else:
                next_remaining.append((a, b))

        batches.append(batch)
        remaining = next_remaining

    return batches


def improve_solution_by_cluster_pairs_threaded(
    results: dict,
    initial_selected=None,
    cluster_pairs: list[tuple[int, int]] | None = None,
    hops_boundary: int = 1,
    hops_candidate: int = 1,
    time_limit: float = 300,
    threads: int = 1,
    max_workers: int = 4,
    do_prune: bool = True,
    log_output: bool = True,
    verbose: bool = True,
) -> dict:
    """
    Improve a global solution by solving local pairwise cluster refinements
    in parallel over batches of disjoint cluster pairs.

    This version uses ThreadPoolExecutor and is notebook-friendly on Windows.

    Parameters
    ----------
    results : dict
        Output of large_scale_mds_pipeline.
    initial_selected : iterable[int] | None
        Initial global solution to improve. If None, uses results["final_selected"].
    cluster_pairs : list[tuple[int, int]] | None
        Pairs of adjacent clusters to refine. If None, inferred automatically.
    hops_boundary : int
        Expansion radius around the pair boundary.
    hops_candidate : int
        Candidate expansion radius.
    time_limit : float
        Time limit for each pairwise solve.
    threads : int
        Number of solver threads inside each worker.
    max_workers : int
        Number of external worker threads.
    do_prune : bool
        Whether to prune after each batch merge.
    log_output : bool
        Whether to display solver logs inside workers.
    verbose : bool
        Whether to print batch-level progress.

    Returns
    -------
    dict
        Final improved solution, history, and summary.
    """
    t0 = perf_counter()
    graph = results["global_graph"]
    clusters = get_cluster_labels_from_results(results)

    if initial_selected is None:
        current_selected = set(results["final_selected"])
        base_selected = set(results["final_selected"])
    else:
        current_selected = set(initial_selected)
        base_selected = set(initial_selected)

    if cluster_pairs is None:
        cluster_pairs = get_adjacent_cluster_pairs(graph, clusters)

    if verbose:
        print("Initial global size:", len(current_selected))
        print("Cluster pairs:", cluster_pairs)

    pair_batches = _build_disjoint_pair_batches(cluster_pairs)
    history = []

    for batch_idx, batch in enumerate(pair_batches):
        if verbose:
            print(f"\n=== Batch {batch_idx + 1}/{len(pair_batches)} ===")
            print("Pairs:", batch)
            print("Global size before batch:", len(current_selected))

        batch_outputs = []

        job_args = [
            (
                graph,
                clusters,
                set(current_selected),
                pair,
                hops_boundary,
                hops_candidate,
                time_limit,
                threads,
                do_prune,
                log_output,
                False,
            )
            for pair in batch
        ]

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(_run_one_cluster_pair_job_safe, args)
                for args in job_args
            ]

            for fut in as_completed(futures):
                res = fut.result()

                if not res["ok"]:
                    print("\n[WORKER ERROR]")
                    print("pair:", res["pair"])
                    print("type:", res["error_type"])
                    print("message:", res["error_message"])
                    print(res["traceback"])
                    continue

                pair = res["pair"]
                new_selected_pair = res["new_selected"]
                info = res["info"]

                batch_outputs.append((pair, new_selected_pair, info))
                history.append(info)

                if verbose:
                    old_size = info.get("old_size", "?")
                    new_size = info.get("new_size", "?")
                    gain = info.get("gain", "?")
                    print(
                        f"  pair={pair} old_size={old_size} "
                        f"new_size={new_size} gain={gain}"
                    )

        for pair, pair_selected_global, info in sorted(batch_outputs, key=lambda x: x[0]):
            local_nodes = set(info["local_nodes"]) if "local_nodes" in info else None

            if local_nodes is None:
                raise ValueError(
                    f"info returned by improve_one_cluster_pair for pair {pair} "
                    "must contain 'local_nodes' to merge threaded results safely."
                )

            current_selected.difference_update(local_nodes)
            current_selected.update(pair_selected_global.intersection(local_nodes))

        if do_prune:
            pruned_selected, _ = prune_dominating_set(graph, list(current_selected))
            current_selected = set(pruned_selected)

        ok, n_cov, n_total, uncovered = check_cover_flexible(graph, list(current_selected))

        if verbose:
            print("Global size after batch:", len(current_selected))
            print(
                f"Coverage after batch: ok={ok}, "
                f"covered={n_cov}/{n_total}, uncovered={len(uncovered)}"
            )

    ok, n_cov, n_total, uncovered = check_cover_flexible(graph, list(current_selected))

    total_time = perf_counter() - t0

    summary = {
        "initial_size": len(base_selected),
        "final_size": len(current_selected),
        "total_gain": len(base_selected) - len(current_selected),
        "coverage_ok": ok,
        "covered": n_cov,
        "n_total": n_total,
        "uncovered_final": len(uncovered),
        "n_pairs": len(cluster_pairs),
        "n_batches": len(pair_batches),
        "total_time": total_time,
    }

    return {
        "final_selected": current_selected,
        "history": history,
        "summary": summary,
        "cluster_pairs": cluster_pairs,
        "pair_batches": pair_batches,
    }