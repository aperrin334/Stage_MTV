from __future__ import annotations
import os
import random
import pathlib
import numpy as np
import pandas as pd
import folium
from src.models import lstm_tuned
from src.models.cluster import clustering_kmeans
from src.timing import timer

RACINE = pathlib.Path(__file__).resolve().parents[1]
DOSSIER_VILLES = RACINE / "data"

SEED_DEFAUT = 42


def fixer_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)  # sans effet sur un process déjà démarré, gardé par sûreté
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:
            pass  # pas critique, mais améliore encore la reproductibilité si dispo
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def nb_pas_depuis_heures(heures: float, freq: str) -> int:
    """
    Convertit une durée en heures en nombre de pas de temps, selon la
    fréquence d'échantillonnage `freq` (ex: "15min", "1h", "1min").

    Utile pour exprimer HORIZON et HISTORIQUE en durée réelle (indépendante
    de freq) plutôt qu'en nombre de pas brut : ex. nb_pas_depuis_heures(24, "15min") -> 96.

    Lève une ValueError si la durée n'est pas un multiple exact du pas de
    temps (ex: 12h avec freq="7min" ne tombe pas juste) — utile pour laisser
    Optuna "prune" un essai incohérent plutôt que de planter silencieusement.
    """
    pas = pd.Timedelta(freq)
    duree = pd.Timedelta(hours=heures)
    n = duree / pas
    if abs(n - round(n)) > 1e-9:
        raise ValueError(
            f"{heures}h n'est pas un multiple exact de freq={freq} (obtenu {n} pas)."
        )
    return int(round(n))


def lire_mae_depuis_entete(csv_path: pathlib.Path, cle: str):
    """
    Lit un MAE déjà calculé depuis la ligne d'en-tête d'un CSV de prédictions
    généré par run_pipeline (voir ligne_HP_commune), sans recharger tout le
    fichier. Retourne None si le fichier n'existe pas ou si la clé demandée
    n'y figure pas (ex: fichier d'une version antérieure du script).
    """
    if not csv_path.exists():
        return None
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            premiere_ligne = f.readline()
        for morceau in premiere_ligne.split(","):
            if cle in morceau:
                return float(morceau.split(":")[-1].strip())
    except (OSError, ValueError):
        return None
    return None


def cloner_modele(model):
    """
    Clone un modèle Keras (architecture + poids initiaux).

    Permet d'obtenir, à partir d'UN SEUL entraînement de base
    (train_lstm_tuned appelé une fois), deux modèles indépendants :
    - un modèle figé, utilisé pour les prédictions "sans réentraînement"
    - un modèle évolutif, mis à jour au fil du walk-forward ("avec
      réentraînement")
    sans jamais dupliquer l'entraînement initial.
    """
    import tensorflow as tf
    clone = tf.keras.models.clone_model(model)
    clone.set_weights(model.get_weights())
    return clone


# ---------------------------------------------------------
# Fonctions utilitaires (inchangées)
# ---------------------------------------------------------

def charger_ville(ville, colonnes=["fetched_at", "station_id", "num_bikes_available"]):
    chemin = DOSSIER_VILLES / f"{ville}.parquet"
    df = pd.read_parquet(chemin, columns=colonnes)
    df["station_id"] = df["station_id"].astype(int)
    df["fetched_at"] = pd.to_datetime(df["fetched_at"])
    df_cap = pd.read_parquet(chemin, columns=["station_id", "num_bikes_available", "capacity"])

    rows = []
    for station_id, groupe in df_cap.groupby("station_id"):
        cap = groupe["capacity"].dropna()
        if not cap.empty:
            capacite = int(cap.iloc[0])
        else:
            capacite = int(groupe["num_bikes_available"].max())
        rows.append({"station_id": int(station_id), "capacity": capacite})

    capacity = pd.DataFrame(rows).sort_values(["station_id"]).reset_index(drop=True)
    return df, capacity


def temporal_split(X, y, gap, test_frac=0.66, n_ref=None):
    n = len(X) if n_ref is None else n_ref
    cut = int(n * test_frac)
    cut_val = int(cut * 0.85)
    return (
        X[:cut_val - gap], y[:cut_val - gap],
        X[cut_val:cut - gap], y[cut_val:cut - gap],
        X[cut:], y[cut:],
    )

def retirer_stations_sans_coords(df, capacity, coords):
    """Retire de df, capacity et coords les stations sans lat/lon (NaN ou absentes de coords)."""
    coords_ok = coords.dropna(subset=["lat", "lon"])
    stations_ok = set(coords_ok["station_id"])

    retirees = set(df["station_id"].unique()) - stations_ok
    if retirees:
        print(f"Stations retirées (sans coordonnées) : {sorted(retirees)}")

    df = df[df["station_id"].isin(stations_ok)].copy()
    capacity = capacity[capacity["station_id"].isin(stations_ok)].reset_index(drop=True)
    return df, capacity, coords_ok

def afficher_carte_clusters(ville: str, clusters: pd.DataFrame, out_suffix: str) -> folium.Map:
    chemin = DOSSIER_VILLES / f"{ville}.parquet"

    coords = pd.read_parquet(chemin, columns=["station_id", "lat", "lon"]).drop_duplicates("station_id")
    coords["station_id"] = coords["station_id"].astype(int)

    df_carte = clusters.merge(coords, on="station_id", how="left")
    df_carte = df_carte.dropna(subset=["lat", "lon"])
    df_carte["cluster"] = df_carte["cluster"].astype(int)

    COULEURS = ["red", "blue", "green", "purple", "orange", "darkred", "cadetblue", "darkgreen", "black", "pink"]

    carte = folium.Map(
        location=[df_carte["lat"].mean(), df_carte["lon"].mean()],
        zoom_start=13
    )

    for _, row in df_carte.iterrows():
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=8,
            color=COULEURS[int(row["cluster"]) % len(COULEURS)],
            fill=True,
            fill_opacity=0.8,
            tooltip=f"Station {row['station_id']} — Cluster {row['cluster']}"
        ).add_to(carte)

    out = RACINE / "output" / "cartes" / f"carte_cluster_{out_suffix}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    carte.save(out)
    print(f"Carte sauvegardée -> {out}")
    return carte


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
    """
    Retourne (rows_sans_reentrainement, rows_avec_reentrainement).

    Le modèle de base n'est entraîné qu'UNE seule fois (train_lstm_tuned).
    Il est ensuite cloné : un clone reste figé sur tout le test ("sans
    réentraînement"), l'autre est mis à jour périodiquement comme avant
    ("avec réentraînement"). Aucun calcul d'entraînement de base n'est
    dupliqué ; seule l'inférence (predict) est faite deux fois par pas de
    temps, une par modèle.
    """

    import tensorflow as tf

    cache_path = None
    if cache_key is not None:
        cache_path = RACINE / "output" / "modeles_base" / f"{cache_key}.keras"
        cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path is not None and cache_path.exists():
        print(f"Cluster {cluster_id} : modèle de base rechargé depuis {cache_path.name}")
        model_base = tf.keras.models.load_model(cache_path)
    else:
        with timer(f"Cluster {cluster_id}", "train_init"):
            model_base = lstm_tuned.train_lstm_tuned(
                X_train=X_tr, y_train=y_tr,
                X_val=X_val, y_val=y_val,
                n_trials=n_trials,
                epochs=epochs_init,
                seed=42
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

        y_pred_sans = lstm_tuned.predict_lstm_tuned(model_sans, x_fenetre)
        y_pred_avec = lstm_tuned.predict_lstm_tuned(model_avec, x_fenetre)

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


# ---------------------------------------------------------
# Pipeline paramétrable
# ---------------------------------------------------------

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
    fichier_test_extra: str | None = None,      # <- nouveau
) -> float:
    
    delai = horizon
    out_suffix = (
        f"{ville}_{freq}_h{horizon}_hist{historique}_a{alpha}_k{k}"
        f"_tft{taille_fenetre_train}_re{retrain_every}_ep{epochs}_lr{learning_rate}"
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

    # ⚠️ Fixe la seed à CHAQUE appel : garantit que tous les essais Optuna
    # partent du même état aléatoire (init des poids LSTM, K-Means, etc.),
    # donc que seules les valeurs des hyperparamètres testés diffèrent.
    fixer_seed(seed)

    df, capacity = charger_ville(ville, ["fetched_at", "station_id", "num_bikes_available"])
    df = df.merge(capacity, on="station_id", how="left")
    df["taux_remplissage"] = (df["num_bikes_available"] / df["capacity"]).clip(0, 1)

    coords = (
        pd.read_parquet(DOSSIER_VILLES / f"{ville}.parquet", columns=["station_id", "lat", "lon"])
        .drop_duplicates("station_id")
    )
    coords["station_id"] = coords["station_id"].astype(int)

    df, capacity, coords = retirer_stations_sans_coords(df, capacity, coords)   # <-- ajout

    # --- Date de coupure train/test (mêmes proportions que temporal_split) ---
    pas = pd.Timedelta(freq)
    debut = df["fetched_at"].min().floor(freq)
    n_pas = int((df["fetched_at"].max() - debut) / pas) + 1
    n_fenetres = n_pas - historique - horizon + 1
    cut = int(n_fenetres * 0.66)
    date_coupure = debut + (cut + historique) * pas

    fin_orig = df["fetched_at"].max()
    df_train = df[df["fetched_at"] < date_coupure]   # clustering : fichier d'origine uniquement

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
            f"_c{cluster_id}_nt{n_trials_lstm}_ei{epochs_init}_s{seed}"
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

    # Capacité associée à CHAQUE ligne, par station_id (et non le DataFrame
    # entier divisé tel quel, qui ne s'aligne pas correctement).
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
            f"seed : {seed}"
        )

        # 1) D'abord : résultats SANS réentraînement (modèle de base figé)
        with open(csv_path_sans, "w", encoding="utf-8") as f:
            f.write(ligne_HP_commune + f", MAE_TAUX_sans_reentrainement : {mae_taux_sans:.4f}\n")
        predictions_sans.to_csv(csv_path_sans, mode="a", index=False)

        # 2) Ensuite : résultats AVEC réentraînement (même modèle de base, mis à jour)
        with open(csv_path_avec, "w", encoding="utf-8") as f:
            f.write(ligne_HP_commune + f", MAE_TAUX_avec_reentrainement : {mae_taux_avec:.4f}\n")
        predictions_avec.to_csv(csv_path_avec, mode="a", index=False)

    print(
        f"[{out_suffix}] MAE_TAUX sans réentraînement = {mae_taux_sans:.4f} % "
        f"| avec réentraînement = {mae_taux_avec:.4f} %"
    )

    return mae_taux_avec


def main():
    """Exécution simple avec les valeurs par défaut (équivalent à l'ancien script)."""
    run_pipeline(ville="toulouse")


if __name__ == "__main__":
    main()