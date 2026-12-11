"""LSTM + RevIN (Reversible Instance Normalization — version originale Kim et al., 2022).

Variante `revin` :
- Une seule couche `RevIN` partagée entre l'entrée (`mode="norm"`) et la sortie
  (`mode="denorm"`), réutilisant les mêmes paramètres affines gamma et beta.
- La dénormalisation inverse strictement la transformation affine :
  y = ((y_norm - beta) / gamma) * std + mean.
"""

from __future__ import annotations

import numpy as np
import optuna
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

optuna.logging.set_verbosity(optuna.logging.WARNING)

# Plancher sur la variance. Le taux de remplissage est dans [0, 1] : avec un eps
# trop petit, une fenêtre quasi constante (station stable) donne un écart-type
# ~0 et la normalisation amplifie le moindre bruit. sqrt(1e-3) ~ 0.03.
EPS_REVIN = 1e-3


def _stats(x, eps):
    """Moyenne et écart-type par fenêtre et par station (axe temps), sans gradient."""
    mean = tf.reduce_mean(x, axis=1, keepdims=True)
    var = tf.math.reduce_variance(x, axis=1, keepdims=True)
    std = tf.sqrt(var + eps)
    return tf.stop_gradient(mean), tf.stop_gradient(std)


@keras.utils.register_keras_serializable(package="revin")
class RevIN(layers.Layer):
    """Couche RevIN réversible (Kim et al., 2022).

    Partage les mêmes poids (gamma, beta) entre la normalisation et la dénormalisation :
    - mode="norm"   : x_norm = ((x - mean) / std) * gamma + beta
    - mode="denorm" : y = ((y_norm - beta) / gamma) * std + mean
    """

    def __init__(self, eps: float = EPS_REVIN, affine: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.eps = eps
        self.affine = affine

    def build(self, input_shape):
        if isinstance(input_shape, (list, tuple)) and isinstance(
            input_shape[0], (list, tuple, tf.TensorShape)
        ):
            c = input_shape[0][-1]
        else:
            c = input_shape[-1]

        if self.affine:
            self.gamma = self.add_weight(
                name="gamma", shape=(c,), initializer="ones", trainable=True
            )
            self.beta = self.add_weight(
                name="beta", shape=(c,), initializer="zeros", trainable=True
            )
        super().build(input_shape)

    def call(self, inputs, mode: str = "norm"):
        if mode == "norm":
            x = inputs
            mean, std = _stats(x, self.eps)
            x_norm = (x - mean) / std
            if self.affine:
                x_norm = x_norm * self.gamma + self.beta
            return x_norm

        elif mode == "denorm":
            y_norm, x_orig = inputs
            mean, std = _stats(x_orig, self.eps)
            if self.affine:
                gamma_safe = tf.where(
                    tf.abs(self.gamma) < 1e-6,
                    tf.where(self.gamma >= 0, 1e-6, -1e-6),
                    self.gamma,
                )
                y_norm = (y_norm - self.beta) / gamma_safe
            return y_norm * std + mean

        else:
            raise ValueError(f"Mode RevIN inconnu : '{mode}'. Utilisez 'norm' ou 'denorm'.")

    def compute_output_shape(self, input_shape):
        if isinstance(input_shape, (list, tuple)) and isinstance(
            input_shape[0], (list, tuple, tf.TensorShape)
        ):
            return input_shape[0]
        return input_shape

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"eps": self.eps, "affine": self.affine})
        return cfg


def build_lstm_revin(
    input_steps: int,
    n_features: int,
    horizon: int = 60,
    n_stations: int = 1,
    n_layers: int = 2,
    units: int = 100,
    dropout: float = 0.2,
    learning_rate: float = 1e-3,
    eps: float = EPS_REVIN,
) -> keras.Model:
    """n_features doit être égal à n_stations (même canaux en entrée et en sortie),
    ce qui est le cas dans le pipeline (features = cible = taux par station)."""
    if n_features != n_stations:
        raise ValueError(
            f"RevIN suppose les mêmes canaux en entrée et en sortie "
            f"(n_features={n_features}, n_stations={n_stations})."
        )

    revin_layer = RevIN(eps=eps, affine=True, name="revin")

    inp = keras.Input(shape=(input_steps, n_features))
    x = revin_layer(inp, mode="norm")

    for i in range(n_layers):
        x = layers.LSTM(
            units,
            return_sequences=(i < n_layers - 1),
            kernel_initializer="glorot_uniform",
        )(x)
        x = layers.Dropout(dropout)(x)

    x = layers.Dense(horizon * n_stations)(x)          # linéaire : espace normalisé
    x = layers.Reshape((horizon, n_stations))(x)
    out = revin_layer([x, inp], mode="denorm")

    model = keras.Model(inp, out, name="lstm_revin")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss="mse")
    return model


def tune_lstm(
    X_train, y_train,
    X_val, y_val,
    n_trials: int = 20,
    seed: int = 42,
) -> dict:
    """Lance une recherche Optuna et retourne les meilleurs hyperparamètres."""
    input_steps = X_train.shape[1]
    n_features = X_train.shape[2]
    horizon = y_train.shape[1]
    n_stations = y_train.shape[2]

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_layers":      trial.suggest_int("n_layers", 1, 3),
            "units":         trial.suggest_int("units", 32, 256, step=32),
            "dropout":       trial.suggest_float("dropout", 0.0, 0.5),
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
            "batch_size":    trial.suggest_categorical("batch_size", [16, 32, 64, 128]),
        }

        model = build_lstm_revin(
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
        model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=30,
            batch_size=params["batch_size"],
            callbacks=[early],
            verbose=0,
        )
        return model.evaluate(X_val, y_val, verbose=0)

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"[Optuna/LSTM-RevIN] Meilleur val_loss : {study.best_value:.6f}")
    print(f"[Optuna/LSTM-RevIN] Meilleurs params  : {study.best_params}")
    return study.best_params


def train_lstm_revin(
    X_train, y_train,
    X_val, y_val,
    n_trials: int = 20,
    epochs: int = 300,
    seed: int = 42,
):
    """Optimise les hyperparamètres puis réentraîne à convergence avec les meilleurs."""
    params = tune_lstm(X_train, y_train, X_val, y_val, n_trials=n_trials, seed=seed)

    model = build_lstm_revin(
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


def predict_lstm_revin(model: keras.Model, X) -> np.ndarray:
    # Plus de sigmoid en sortie : on borne le taux de remplissage dans [0, 1].
    return np.clip(model.predict(X, verbose=0), 0.0, 1.0)