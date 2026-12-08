from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np


"""Clustering KMeans sans graphe.

Combine les features temporelles et géographiques.

Args:
    df:          DataFrame avec colonnes [fetched_at, station_id, col].
    n_clusters:  nombre de clusters KMeans.
    col:         colonne de valeurs temporelles.
    coords:      DataFrame avec [station_id, lat, lon]. Optionnel.
    alpha:       poids des features temporelles.
                    1.0 = seulement temporel, 0.0 = seulement géographique.
    random_state: seed pour la reproductibilité.

Returns:
    DataFrame avec colonnes [station_id, cluster].
"""


def clustering_kmeans(
    df: pd.DataFrame,
    n_clusters: int = 5,
    col: str = "taux_remplissage",
    coords: pd.DataFrame | None = None,
    alpha: float = 1.0,
    random_state: int = 42,
) -> pd.DataFrame:

    pivot = (
        df.pivot_table(index="fetched_at", columns="station_id", values=col)
        .fillna(0)
    )
    stations = list(pivot.columns)

    # (n_stations, T) — chaque ligne = série brute d'une station
    features_temporelles = StandardScaler().fit_transform(pivot.T.values)
    features_temporelles_norm = features_temporelles / np.sqrt(features_temporelles.shape[1])

    if coords is not None and alpha < 1.0:
        coords_aligned = (
            coords.set_index("station_id")
            .reindex(stations)[["lat", "lon"]]
            .fillna(coords[["lat", "lon"]].mean())
        )
        features_geo = StandardScaler().fit_transform(coords_aligned.values)
        features_geo_norm = features_geo / np.sqrt(features_geo.shape[1])

        features = np.hstack([
            alpha       * features_temporelles_norm,
            (1 - alpha) * features_geo_norm,
        ])
    else:
        features = features_temporelles_norm

    labels = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10).fit_predict(features)

    clusters = pd.DataFrame({"station_id": stations, "cluster": labels})
    print(f"  Répartition : {clusters['cluster'].value_counts().sort_index().to_dict()}")
    return clusters


def choisir_n_clusters_kmeans(
    df: pd.DataFrame,
    col: str = "taux_remplissage",
    coords: pd.DataFrame | None = None,
    alpha: float = 1.0,
    k_max: int = 15,
    random_state: int = 42,
) -> int:
    """Choisit le nombre optimal de clusters KMeans via la méthode du coude."""

    pivot = df.pivot_table(index="fetched_at", columns="station_id", values=col).fillna(0)
    stations = list(pivot.columns)

    features_temporelles = StandardScaler().fit_transform(pivot.T.values)
    features_temporelles_norm = features_temporelles / np.sqrt(features_temporelles.shape[1])

    if coords is not None and alpha < 1.0:
        coords_aligned = (
            coords.set_index("station_id")
            .reindex(stations)[["lat", "lon"]]
            .fillna(coords[["lat", "lon"]].mean())
        )
        features_geo = StandardScaler().fit_transform(coords_aligned.values)
        features_geo_norm = features_geo / np.sqrt(features_geo.shape[1])

        features = np.hstack([
            alpha       * features_temporelles_norm,
            (1 - alpha) * features_geo_norm,
        ])
    else:
        features = features_temporelles_norm

    inerties = []
    k_range = range(2, min(k_max + 1, len(stations)))
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        km.fit(features)
        inerties.append(km.inertia_)

    gaps = np.diff(inerties)
    coude = np.argmax(np.diff(gaps)) + 2
    print(f"Nombre de clusters KMeans suggéré : {coude}")
    return int(coude)