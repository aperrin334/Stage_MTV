"""Pipeline `revin` (LSTM + RevIN version originale Kim et al., 2022).

Les utilitaires (seed, chargement, split, carte, etc.) sont réutilisés depuis
src.pipeline. Seuls walk_forward et run_pipeline sont redéfinis, avec :
- lstm_revin ;
- un dossier de cache dédié (`output/modeles_base_revin`) et un suffixe
  `_revin` dans les noms de fichiers et clés de caches.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models import lstm_revin
from src.models.cluster import clustering_kmeans
from src.timing import timer
from src.pipeline import (
    RACINE,
    DOSSIER_VILLES,
    SEED_DEFAUT,
    fixer_seed,
    nb_pas_depuis_heures,
    lire_mae_depuis_entete,
    cloner_modele,
    charger_ville,
    temporal_split,
    retirer_stations_sans_coords,
    afficher_carte_clusters,
)


def walk_forward(
    X_tr, y_tr, X_val, y_val, X_te, y_te,
    station_ids, capacites, cluster_id,
    pivot_index, positions_te,
    horizon: int,
    delai: int,
    taille_fenetre_train: int,
    retrain_every: int,
    n_trials: int = 10,
    epochs_init: int = 150,
    epochs: int = 5,
    learning_rate: float = 1e-4,
    cache_key: str | None = None,
    seed: int = SEED_DEFAUT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retourne (rows_sans_reentrainement, rows_avec_reentrainement). Voir src.pipeline."""

    import tensorflow as tf

    cache_path = None
    if cache_key is not None:
        cache_path = RACINE / "output" / "modeles_base_revin" / f"{cache_key}.keras"
        cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path is not None and cache_path.exists():
        print(f"Cluster {cluster_id} : modèle de base rechargé depuis {cache_path.name}")
        model_base = tf.keras.models.load_model(
            cache_path,
            custom_objects={"RevIN": lstm_revin.RevIN},
        )
    else:
        with timer(f"Cluster {cluster_id}", "train_init"):
            model_base = lstm_revin.train_lstm_revin(
                X_train=X_tr, y_train=y_tr,
                X_val=X_val, y_val=y_val,
                n_trials=n_trials,
                epochs=epochs_init,
                seed=seed,
            )
        if cache_path is not None:
            model_base.save(cache_path)
    fixer_seed(seed)

    model_sans = cloner_modele(model_base)
    model_avec = model_base

    rows_sans = []
    rows_avec = []
    X_train_courant = X_tr.copy()
    y_train_courant = y_tr.copy()

    for idx in range(len(X_te)):
        x_fenetre = X_te[idx: idx + 1]
        y_true = y_te[idx]
        pos_start = positions_te[idx]

        y_pred_sans = lstm_revin.predict_lstm_revin(model_sans, x_fenetre)
        y_pred_avec = lstm_revin.predict_lstm_revin(model_avec, x_fenetre)

        for h in range(horizon):
            target_time = pivot_index[pos_start + h]
            for s_idx, sid in enumerate(station_ids):
                bikes_true = float(y_true[h, s_idx]) * capacites[s_idx]

                rows_sans.append({
                    "station_id": sid,
                    "cluster": cluster_id,
                    "horizon_h": h + 1,
                    "target_time": target_time,
                    "bikes_pred": float(y_pred_sans[0, h, s_idx]) * capacites[s_idx],
                    "bikes_true": bikes_true,
                })
                rows_avec.append({
                    "station_id": sid,
                    "cluster": cluster_id,
                    "horizon_h": h + 1,
                    "target_time": target_time,
                    "bikes_pred": float(y_pred_avec[0, h, s_idx]) * capacites[s_idx],
                    "bikes_true": bikes_true,
                })

        idx_disponible = idx - delai
        if idx_disponible >= 0:
            X_train_courant = np.concatenate(
                [X_train_courant, X_te[idx_disponible: idx_disponible + 1]], axis=0
            )[-taille_fenetre_train:]
            y_train_courant = np.concatenate(
                [y_train_courant, y_te[idx_disponible: idx_disponible + 1]], axis=0
            )[-taille_fenetre_train:]

            if (idx + 1) % retrain_every == 0:
                model_avec.optimizer.learning_rate.assign(learning_rate)
                model_avec.fit(X_train_courant, y_train_courant, epochs=epochs, verbose=0)

    return pd.DataFrame(rows_sans), pd.DataFrame(rows_avec)


def run_pipeline(
    ville: str,
    freq: str = "15min",
    horizon: int = 96,
    historique: int = 96,
    alpha: float = 0.8,
    k: int = 2,
    taille_fenetre_train: int = 200,
    retrain_every: int = 1,
    n_trials_lstm: int = 20,
    epochs_init: int = 150,
    epochs: int = 5,
    learning_rate: float = 1e-4,
    faire_carte: bool = False,
    sauvegarder: bool = True,
    seed: int = SEED_DEFAUT,
    verifier_cache: bool = True,
    fichier_test_extra: str | None = None,
) -> float:

    delai = horizon
    out_suffix = (
        f"{ville}_{freq}_h{horizon}_hist{historique}_a{alpha}_k{k}"
        f"_tft{taille_fenetre_train}_re{retrain_every}_ep{epochs}_lr{learning_rate}_revin"
    )
    if fichier_test_extra:
        out_suffix += f"_plus_{fichier_test_extra}"

    out_dir = RACINE / "output" / "predictions"
    csv_path_sans = out_dir / f"predictions_sans_reentrainement_{out_suffix}.csv"
    csv_path_avec = out_dir / f"predictions_avec_reentrainement_{out_suffix}.csv"

    if verifier_cache:
        mae_cache = lire_mae_depuis_entete(csv_path_avec, "MAE_TAUX_avec_reentrainement")
        if mae_cache is not None:
            print(f"[{out_suffix}] Déjà calculé -> résultat repris du cache "
                  f"(MAE_TAUX_avec_reentrainement = {mae_cache:.4f} %), calcul évité.")
            return mae_cache

    fixer_seed(seed)

    df, capacity = charger_ville(ville, ["fetched_at", "station_id", "num_bikes_available"])
    df = df.merge(capacity, on="station_id", how="left")
    df["taux_remplissage"] = (df["num_bikes_available"] / df["capacity"]).clip(0, 1)

    coords = (
        pd.read_parquet(DOSSIER_VILLES / f"{ville}.parquet", columns=["station_id", "lat", "lon"])
        .drop_duplicates("station_id")
    )
    coords["station_id"] = coords["station_id"].astype(int)

    df, capacity, coords = retirer_stations_sans_coords(df, capacity, coords)

    pas = pd.Timedelta(freq)
    debut = df["fetched_at"].min().floor(freq)
    n_pas = int((df["fetched_at"].max() - debut) / pas) + 1
    n_fenetres = n_pas - historique - horizon + 1
    cut = int(n_fenetres * 0.66)
    date_coupure = debut + (cut + historique) * pas

    fin_orig = df["fetched_at"].max()
    df_train = df[df["fetched_at"] < date_coupure]

    if fichier_test_extra:
        df2, _ = charger_ville(fichier_test_extra, ["fetched_at", "station_id", "num_bikes_available"])
        df2 = df2[(df2["fetched_at"] > fin_orig) & (df2["station_id"].isin(capacity["station_id"]))]
        if df2.empty:
            raise ValueError(f"{fichier_test_extra} : aucune ligne après {fin_orig}")
        df2 = df2.merge(capacity, on="station_id", how="left")
        df2["taux_remplissage"] = (df2["num_bikes_available"] / df2["capacity"]).clip(0, 1)

        trou = df2["fetched_at"].min() - fin_orig
        if trou > 2 * pas:
            print(f"⚠️  Trou de {trou} entre les deux fichiers : il sera comblé par interpolation.")
        df = pd.concat([df, df2], ignore_index=True)

    try:
        clusters = clustering_kmeans(
            df_train, n_clusters=k, col="taux_remplissage", coords=coords, alpha=alpha,
            random_state=seed,
        )
    except TypeError:
        clusters = clustering_kmeans(
            df_train, n_clusters=k, col="taux_remplissage", coords=coords, alpha=alpha
        )

    if faire_carte:
        afficher_carte_clusters(ville, clusters, out_suffix)

    if sauvegarder:
        out_dir.mkdir(parents=True, exist_ok=True)
        clusters.to_csv(out_dir / f"clusters_{out_suffix}.csv", index=False)

    all_rows_sans = []
    all_rows_avec = []

    for cluster_id in range(k):
        stations_cluster = clusters[clusters["cluster"] == cluster_id]["station_id"].tolist()

        pivot = (
            df[df["station_id"].isin(stations_cluster)]
            .pivot_table(index="fetched_at", columns="station_id", values="taux_remplissage")
            .resample(freq).mean()
            .interpolate("time")
        )
        pivot = pivot.astype(float).bfill().ffill()
        features = pivot.values.astype(np.float32)
        cible = pivot.values.astype(np.float32)

        capacites_cluster = np.array([
            capacity[capacity["station_id"] == sid]["capacity"].values[0]
            for sid in pivot.columns
        ], dtype=np.float32)

        if len(features) < historique + horizon:
            print(f"Cluster {cluster_id} ignoré : pas assez de données.")
            continue

        X, y, positions = [], [], []
        for i in range(0, len(features) - historique - horizon + 1):
            X.append(features[i: i + historique])
            y.append(cible[i + historique: i + historique + horizon, :])
            positions.append(i + historique)
        X, y = np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)
        positions = np.array(positions, dtype=np.int64)

        if len(X) < 10:
            print(f"Pas assez de fenêtres pour le cluster {cluster_id}, ignoré.")
            continue

        n_pas_orig = int((pivot.index <= fin_orig).sum())
        n_ref = n_pas_orig - historique - horizon + 1

        X_tr, y_tr, X_val, y_val, X_te, y_te = temporal_split(
            X, y, historique + horizon - 1, n_ref=n_ref
        )
        cut = int(n_ref * 0.66)
        positions_te = positions[cut:]

        cache_key = (
            f"{ville}_{freq}_h{horizon}_hist{historique}_a{alpha}_k{k}"
            f"_c{cluster_id}_nt{n_trials_lstm}_ei{epochs_init}_s{seed}_revin"
        )

        rows_sans, rows_avec = walk_forward(
            X_tr=X_tr, y_tr=y_tr,
            X_val=X_val, y_val=y_val,
            X_te=X_te, y_te=y_te,
            station_ids=pivot.columns.tolist(),
            capacites=capacites_cluster,
            cluster_id=cluster_id,
            pivot_index=pivot.index,
            positions_te=positions_te,
            horizon=horizon,
            delai=delai,
            taille_fenetre_train=taille_fenetre_train,
            retrain_every=retrain_every,
            n_trials=n_trials_lstm,
            epochs_init=epochs_init,
            epochs=epochs,
            learning_rate=learning_rate,
            cache_key=cache_key,
            seed=seed,
        )

        if not rows_sans.empty:
            all_rows_sans.append(rows_sans)
        if not rows_avec.empty:
            all_rows_avec.append(rows_avec)

    if not all_rows_avec:
        raise ValueError(f"Aucune prédiction générée pour ville={ville}, params={out_suffix}")

    predictions_avec = pd.concat(all_rows_avec, ignore_index=True)
    predictions_sans = pd.concat(all_rows_sans, ignore_index=True) if all_rows_sans else pd.DataFrame()

    capacite_index = capacity.set_index("station_id")["capacity"]

    mae_taux_avec = float(
        (np.abs(predictions_avec["bikes_pred"] - predictions_avec["bikes_true"])
         / predictions_avec["station_id"].map(capacite_index)).mean() * 100
    )

    if not predictions_sans.empty:
        mae_taux_sans = float(
            (np.abs(predictions_sans["bikes_pred"] - predictions_sans["bikes_true"])
             / predictions_sans["station_id"].map(capacite_index)).mean() * 100
        )
    else:
        mae_taux_sans = float("nan")

    if sauvegarder:
        out_dir.mkdir(parents=True, exist_ok=True)

        ligne_HP_commune = (
            f"Ville : {ville}, freq : {freq}, horizon : {horizon}, historique : {historique}, "
            f"alpha : {alpha}, k : {k}, taille fenetre train : {taille_fenetre_train}, "
            f"retrain every : {retrain_every}, epochs : {epochs}, learning rate : {learning_rate}, "
            f"seed : {seed}, modele : LSTM+RevIN"
        )

        with open(csv_path_sans, "w", encoding="utf-8") as f:
            f.write(ligne_HP_commune + f", MAE_TAUX_sans_reentrainement : {mae_taux_sans:.4f}\n")
        predictions_sans.to_csv(csv_path_sans, mode="a", index=False)

        with open(csv_path_avec, "w", encoding="utf-8") as f:
            f.write(ligne_HP_commune + f", MAE_TAUX_avec_reentrainement : {mae_taux_avec:.4f}\n")
        predictions_avec.to_csv(csv_path_avec, mode="a", index=False)

    print(
        f"[{out_suffix}] MAE_TAUX sans réentraînement = {mae_taux_sans:.4f} % "
        f"| avec réentraînement = {mae_taux_avec:.4f} %"
    )

    return mae_taux_avec


def main():
    run_pipeline(ville="toulouse")


if __name__ == "__main__":
    main()