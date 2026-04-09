import pandas as pd


def load_and_clean_sites(file_path):
    """
    Load and clean telecom site data.

    Returns
    -------
    df_clean : pd.DataFrame
    """
    df = pd.read_csv(file_path, sep=";", encoding="utf-8")

    df_clean = df.copy()

    # Convert coordinates
    df_clean["latitude"] = (
        df_clean["latitude"].str.replace(",", ".").astype(float)
    )
    df_clean["longitude"] = (
        df_clean["longitude"].str.replace(",", ".").astype(float)
    )

    return df_clean


def filter_operator(df, operator="Orange"):
    """
    Filter dataset for a specific operator.
    """
    df_op = df[df["nom_op"] == operator].copy()

    df_op = df_op[
        ["id_station_anfr", "latitude", "longitude"]
    ].dropna()

    return df_op