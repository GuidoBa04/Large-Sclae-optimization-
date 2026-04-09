import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from src.clustering.projection import latlon_to_local_xy_km


def run_kmeans_clustering(
    df_nodes: pd.DataFrame,
    n_clusters: int = 10,
    random_state: int = 42,
    n_init: int = 20,
    cluster_col: str = "cluster",
) -> tuple[pd.DataFrame, KMeans, np.ndarray]:
    """
    Run KMeans on projected planar coordinates.

    Parameters
    ----------
    df_nodes : pd.DataFrame
        Must contain 'latitude' and 'longitude'.
    n_clusters : int
        Number of clusters.
    random_state : int
        Random seed.
    n_init : int
        Number of KMeans initializations.
    cluster_col : str
        Name of the output cluster column.

    Returns
    -------
    df_clustered : pd.DataFrame
        Copy of df_nodes with a cluster column added.
    kmeans : KMeans
        Fitted KMeans model.
    xy : np.ndarray
        Projected coordinates in kilometers.
    """
    xy, _, _ = latlon_to_local_xy_km(df_nodes)

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=n_init,
    )
    labels = kmeans.fit_predict(xy)

    df_clustered = df_nodes.copy()
    df_clustered[cluster_col] = labels

    return df_clustered, kmeans, xy