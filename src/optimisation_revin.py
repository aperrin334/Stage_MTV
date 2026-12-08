"""
Trois méthodes disponibles :
- "tpe"    -> Bayesian Optimization (Tree-structured Parzen Estimator)
- "random" -> Random Search
- "grid"   -> Grid Search (exhaustif, sur les valeurs listées dans SEARCH_SPACE)

Variante `revin` : utilise `src.pipeline_revin` et sauvegarde les essais dans
`output/predictions/optuna_{ville}_{methode}_revin.csv`.

Usage rapide : éditez la section CONFIGURATION ci-dessous puis lancez :
    python -m src.optimisation_revin.py

Ou en ligne de commande :
    python -m src.optimisation_revin.py --ville paris --methode tpe --n_trials 40
"""

from __future__ import annotations

import argparse
import pathlib
import numpy as np
import optuna
from optuna.samplers import TPESampler, RandomSampler, GridSampler

import src.pipeline_revin as pipe

RACINE = pathlib.Path(__file__).resolve().parent


# ===========================================================
# CONFIGURATION — à éditer selon vos besoins
# ===========================================================

VILLE = "strasbourg"
METHODE = "grid"          # "tpe" | "random" | "grid"
N_TRIALS = 30             # ignoré pour "grid" (Optuna parcourt toute la grille)

SEED = pipe.SEED_DEFAUT
N_TRIALS_LSTM = 20
EPOCHS_INIT = 150
HORIZON_HEURES = 24

# Définition du domaine de recherche pour chaque hyperparamètre.
SEARCH_SPACE = {
    "freq": {
        "type": "categorical",
        "choices": ["15min"],
    },
    "historique_heures": {
        "type": "categorical",
        "choices": [24],
    },
    "alpha": {
        "type": "categorical",
        "choices": [0.5],
    },
    "k": {
        "type": "categorical",
        "choices": [39],
    },
    "taille_fenetre_train": {
        "type": "categorical",
        "choices": [100],
    },
    "retrain_every": {
        "type": "categorical",
        "choices": [20],
    },
    "epochs": {
        "type": "categorical",
        "choices": [5],
    },
    "learning_rate": {
        "type": "categorical",
        "choices": [0.001],
    },
}


# ==================================================================
# Optimisation
# ==================================================================

def suggere_valeur(trial: optuna.Trial, nom: str, spec: dict):
    t = spec["type"]
    if t == "float":
        return trial.suggest_float(
            nom, spec["low"], spec["high"],
            step=spec.get("step"), log=spec.get("log", False)
        )
    elif t == "int":
        return trial.suggest_int(
            nom, spec["low"], spec["high"],
            step=spec.get("step", 1), log=spec.get("log", False)
        )
    elif t == "categorical":
        return trial.suggest_categorical(nom, spec["choices"])
    else:
        raise ValueError(f"Type d'hyperparamètre inconnu pour '{nom}': {t}")


def objectif(trial: optuna.Trial, ville: str, search_space: dict) -> float:
    params = {nom: suggere_valeur(trial, nom, spec) for nom, spec in search_space.items()}

    try:
        horizon = pipe.nb_pas_depuis_heures(HORIZON_HEURES, params["freq"])
        historique = pipe.nb_pas_depuis_heures(params["historique_heures"], params["freq"])

        mae_taux = pipe.run_pipeline(
            ville=ville,
            freq=params["freq"],
            horizon=horizon,
            historique=historique,
            alpha=params["alpha"],
            k=params["k"],
            taille_fenetre_train=params["taille_fenetre_train"],
            retrain_every=params["retrain_every"],
            n_trials_lstm=N_TRIALS_LSTM,
            epochs_init=EPOCHS_INIT,
            epochs=params["epochs"],
            learning_rate=params["learning_rate"],
            faire_carte=False,
            sauvegarder=True,
            seed=SEED,
        )
    except Exception as e:
        print(f"Essai échoué avec {params} : {e}")
        raise optuna.TrialPruned()

    return mae_taux


def construire_sampler(methode: str, search_space: dict, seed: int = SEED):
    methode = methode.lower().strip()

    if methode in ("tpe", "bo-tpe", "bo_tpe"):
        return TPESampler(seed=seed)

    elif methode in ("random", "randomsearch", "random_search"):
        return RandomSampler(seed=seed)

    elif methode in ("grid", "gridsearch", "grid_search"):
        grille = {}
        for nom, spec in search_space.items():
            if spec["type"] == "categorical":
                grille[nom] = list(spec["choices"])
            elif spec["type"] == "int":
                step = spec.get("step", 1)
                grille[nom] = list(range(spec["low"], spec["high"] + 1, step))
            elif spec["type"] == "float":
                if "n_points" not in spec:
                    raise ValueError(
                        f"Pour le GridSearch, précisez 'n_points' pour l'hyperparamètre "
                        f"float '{nom}' (nombre de valeurs à échantillonner sur l'intervalle)."
                    )
                grille[nom] = [float(v) for v in np.linspace(spec["low"], spec["high"], spec["n_points"])]
        return GridSampler(grille, seed=seed)

    else:
        raise ValueError(
            f"Méthode d'optimisation inconnue : '{methode}'. "
            f"Choisissez parmi : tpe, random, grid."
        )


def main():
    parser = argparse.ArgumentParser(description="Optimisation d'hyperparamètres via Optuna (RevIN)")
    parser.add_argument("--ville", type=str, default=VILLE)
    parser.add_argument("--methode", type=str, default=METHODE, choices=["tpe", "random", "grid"])
    parser.add_argument("--n_trials", type=int, default=N_TRIALS)
    args = parser.parse_args()

    sampler = construire_sampler(args.methode, SEARCH_SPACE, seed=SEED)

    study = optuna.create_study(
        direction="minimize",
        sampler=sampler,
        study_name=f"opt_{args.ville}_{args.methode}_revin",
    )

    n_trials = None if args.methode == "grid" else args.n_trials

    study.optimize(
        lambda trial: objectif(trial, args.ville, SEARCH_SPACE),
        n_trials=n_trials,
    )

    print("\n" + "=" * 50)
    print("Meilleurs hyperparamètres :", study.best_params)
    print("Meilleur MAE_TAUX (%) :", study.best_value)
    print("=" * 50)

    out_dir = RACINE / "output" / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"optuna_{args.ville}_{args.methode}_revin.csv"
    study.trials_dataframe().to_csv(out_path, index=False)
    print(f"Résultats de tous les essais sauvegardés -> {out_path}")


if __name__ == "__main__":
    main()