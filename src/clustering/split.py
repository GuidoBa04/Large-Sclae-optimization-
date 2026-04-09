import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from src.clustering.balance import compute_cluster_score_summary


def relabel_clusters_contiguously(labels: np.ndarray) -> tuple[np.ndarray, dict[int, int]]:
    """
    Relabel cluster ids to contiguous integers: 0, 1, 2, ...
    """
    unique_old = sorted(np.unique(labels))
    mapping = {int(old): new for new, old in enumerate(unique_old)}
    new_labels = np.array([mapping[int(c)] for c in labels], dtype=int)
    return new_labels, mapping


def split_heavy_clusters(
    df_clustered: pd.DataFrame,
    xy: np.ndarray,
    graph: dict[int, set[int]],
    cluster_col: str = "cluster",
    lambda_edge: float = 0.05,
    heavy_factor: float = 1.5,
    local_n_init: int = 20,
    random_state: int = 42,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split clusters whose load exceeds heavy_factor * target_load.

    Load is defined as:
        load = size + lambda_edge * internal_edges
    """
    df_out = df_clustered.copy()
    labels = df_out[cluster_col].to_numpy(copy=True)

    df_scores_before = compute_cluster_score_summary(
        df_out,
        graph,
        cluster_col=cluster_col,
        lambda_edge=lambda_edge,
    )

    target = df_scores_before["load"].mean()
    heavy_clusters = df_scores_before.loc[
        df_scores_before["load"] > heavy_factor * target, "cluster"
    ].tolist()

    if verbose:
        print(f"Target load: {target:.2f}")
        print(f"Heavy threshold: {heavy_factor * target:.2f}")
        print(f"Heavy clusters: {heavy_clusters}")

    if not heavy_clusters:
        return df_out, df_scores_before, df_scores_before.copy()

    next_cluster_id = int(labels.max()) + 1

    for c in heavy_clusters:
        idx = np.where(labels == c)[0]

        if len(idx) < 4:
            if verbose:
                print(f"Cluster {c} too small to split, skipped.")
            continue

        xy_local = xy[idx]

        km_local = KMeans(
            n_clusters=2,
            random_state=random_state,
            n_init=local_n_init,
        )
        local_labels = km_local.fit_predict(xy_local)

        new_c = next_cluster_id
        next_cluster_id += 1

        labels[idx[local_labels == 0]] = c
        labels[idx[local_labels == 1]] = new_c

        if verbose:
            n0 = int(np.sum(local_labels == 0))
            n1 = int(np.sum(local_labels == 1))
            print(f"Split cluster {c} into {c} ({n0} nodes) and {new_c} ({n1} nodes)")

    labels, _ = relabel_clusters_contiguously(labels)
    df_out[cluster_col] = labels

    df_scores_after = compute_cluster_score_summary(
        df_out,
        graph,
        cluster_col=cluster_col,
        lambda_edge=lambda_edge,
    )

    return df_out, df_scores_before, df_scores_after