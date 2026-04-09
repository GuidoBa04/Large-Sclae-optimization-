import numpy as np
import pandas as pd


def latlon_to_local_xy_km(df_nodes: pd.DataFrame) -> tuple[np.ndarray, float, float]:
    """
    Convert latitude/longitude coordinates to a local planar approximation in kilometers.

    Parameters
    ----------
    df_nodes : pd.DataFrame
        Must contain 'latitude' and 'longitude' columns in degrees.

    Returns
    -------
    xy : np.ndarray of shape (n, 2)
        Projected coordinates in kilometers, with columns [x_km, y_km].
    lat0 : float
        Reference latitude.
    lon0 : float
        Reference longitude.
    """
    lat = df_nodes["latitude"].to_numpy()
    lon = df_nodes["longitude"].to_numpy()

    lat0 = float(lat.mean())
    lon0 = float(lon.mean())

    x = (lon - lon0) * 111.320 * np.cos(np.radians(lat0))
    y = (lat - lat0) * 110.574

    xy = np.column_stack([x, y])
    return xy, lat0, lon0