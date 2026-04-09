import numpy as np
from sklearn.neighbors import BallTree


def construct_graph(df_nodes, d_min=10):
    """
    Build a coverage graph using haversine distance.

    Parameters
    ----------
    df_nodes : pd.DataFrame
        Must contain 'latitude' and 'longitude' in degrees.
    d_min : float
        Distance threshold in kilometers.

    Returns
    -------
    graph : dict[int, set[int]]
        graph[i] = nodes that cover node i (closed neighborhood).
    """
    coords = np.radians(df_nodes[["latitude", "longitude"]].values)

    tree = BallTree(coords, metric="haversine")
    radius = d_min / 6371.0  # Earth radius in km

    neighbors = tree.query_radius(coords, r=radius)

    graph = {i: set(neigh) for i, neigh in enumerate(neighbors)}

    return graph