"""LSTM avec optimisation des hyperparamètres via Optuna.

Hyperparamètres explorés :
    - Nombre de couches LSTM (1 ou 2)
    - Unités par couche LSTM
    - Taux de dropout
    - Learning rate
    - Batch size
"""

from __future__ import annotations

import numpy as np
import optuna
from tensorflow import keras
from tensorflow.keras import layers

optuna.logging.set_verbosity(optuna.logging.WARNING)


def build_lstm_tuned(
    input_steps: int,
    n_features:  int,
    horizon:     int = 60,
    n_stations:  int = 1,
    n_layers:    int = 2,
    units:       int = 100,
    dropout:     float = 0.2,
    learning_rate: float = 1e-3,
) -> keras.Model:
    model_layers = [keras.Input(shape=(input_steps, n_features))]

    for i in range(n_layers):
        return_sequences = (i < n_layers - 1)  # True pour toutes les couches sauf la dernière
        model_layers.append(
            layers.LSTM(units, return_sequences=return_sequences, kernel_initializer="glorot_uniform")
        )
        model_layers.append(layers.Dropout(dropout))

    model_layers.append(layers.Dense(horizon * n_stations, activation="sigmoid"))
    model_layers.append(layers.Reshape((horizon, n_stations)))

    model = keras.Sequential(model_layers, name="lstm_tuned")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss="mse")
    return model


def tune_lstm(
    X_train, y_train,
    X_val,   y_val,
    n_trials: int = 20,
    seed: int = 42,
) -> dict:
    """Lance une recherche Optuna et retourne les meilleurs hyperparamètres."""
    input_steps = X_train.shape[1]
    n_features  = X_train.shape[2]
    horizon     = y_train.shape[1]
    n_stations  = y_train.shape[2]

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_layers":     trial.suggest_int(  "n_layers",      1,    3),
            "units":        trial.suggest_int(  "units",        32,  256, step=32),
            "dropout":      trial.suggest_float("dropout",      0.0,  0.5),
            "learning_rate":trial.suggest_float("learning_rate",1e-4, 1e-2, log=True),
            "batch_size":   trial.suggest_categorical("batch_size", [16, 32, 64, 128]),
        }

        model = build_lstm_tuned(
            input_steps=input_steps,
            n_features=n_features,
            horizon=horizon,
            n_stations=n_stations,
            n_layers=params["n_layers"],
            units=params["units"],
            dropout=params["dropout"],
            learning_rate=params["learning_rate"],
        )

        early = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        )
        # Peu d'époques par trial pour rester rapide
        model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=30,
            batch_size=params["batch_size"],
            callbacks=[early],
            verbose=0,
        )

        val_loss = model.evaluate(X_val, y_val, verbose=0)
        return val_loss

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"[Optuna/LSTM] Meilleur val_loss : {study.best_value:.6f}")
    print(f"[Optuna/LSTM] Meilleurs params  : {study.best_params}")
    return study.best_params


def train_lstm_tuned(
    X_train, y_train,
    X_val,   y_val,
    n_trials: int = 20,
    epochs:   int = 300,
    seed: int = 42,
):
    """Optimise les hyperparamètres puis réentraîne à convergence avec les meilleurs."""
    params = tune_lstm(X_train, y_train, X_val, y_val, n_trials=n_trials, seed=seed)

    model = build_lstm_tuned(
        input_steps=X_train.shape[1],
        n_features=X_train.shape[2],
        horizon=y_train.shape[1],
        n_stations=y_train.shape[2],
        n_layers=params["n_layers"],
        units=params["units"],
        dropout=params["dropout"],
        learning_rate=params["learning_rate"],
    )

    early = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True
    )
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=params["batch_size"],
        callbacks=[early],
        verbose=0,
    )
    return model


def predict_lstm_tuned(model: keras.Model, X) -> np.ndarray:
    return model.predict(X, verbose=0)