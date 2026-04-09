import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


def compute_cluster_radii(
    df_clustered: pd.DataFrame,
    kmeans: KMeans,
    xy: np.ndarray,
    cluster_col: str = "cluster",
) -> dict[int, float]:
    """
    Compute the radius of each cluster in projected XY coordinates.

    Radius = maximum Euclidean distance (in km) from the cluster centroid
    to any node belonging to the cluster core.

    Parameters
    ----------
    df_clustered : pd.DataFrame
        Must contain the cluster column.
    kmeans : KMeans
        Fitted KMeans model.
    xy : np.ndarray of shape (n, 2)
        Projected coordinates in kilometers.
    cluster_col : str
        Name of the cluster column.

    Returns
    -------
    dict[int, float]
        Radius of each cluster.
    """
    labels = df_clustered[cluster_col].to_numpy()
    centers = kmeans.cluster_centers_

    cluster_radii = {}

    for k in range(kmeans.n_clusters):
        idx = np.where(labels == k)[0]
        if len(idx) == 0:
            cluster_radii[k] = 0.0
            continue

        points = xy[idx]
        center = centers[k]

        dists = np.linalg.norm(points - center, axis=1)
        cluster_radii[k] = float(dists.max())

    return cluster_radii