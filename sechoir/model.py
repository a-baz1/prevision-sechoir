"""Modèles qui prédisent la température suivante à partir d'une fenêtre du passé."""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class Persistence:
    """Référence naïve : la prochaine température est égale à la dernière mesurée."""

    lookback = 1

    def fit(self, y, u):
        return self

    def predict_next(self, y_window, u_window):
        return y_window[:, -1]


class TrainMean:
    """Référence naïve : toujours la moyenne de la période d'apprentissage."""

    lookback = 1

    def fit(self, y, u):
        self.mean = float(np.mean(y))
        return self

    def predict_next(self, y_window, u_window):
        return np.full(len(y_window), self.mean)


class WindowModel:
    """Régression sur les `lookback` dernières températures, et les commandes si demandé.

    La normalisation est dans le pipeline : elle est donc calculée sur les seules
    données passées à `fit`, jamais sur la période de test.
    """

    def __init__(self, regressor, lookback, use_inputs):
        self.lookback = lookback
        self.use_inputs = use_inputs
        self.pipeline = make_pipeline(StandardScaler(), regressor)

    def _features(self, y_window, u_window):
        if not self.use_inputs:
            return y_window
        return np.hstack([y_window, u_window.reshape(len(u_window), -1)])

    def fit(self, y, u):
        times = np.arange(self.lookback, len(y))
        y_window = windows(y, times, self.lookback)
        u_window = windows(u, times, self.lookback)
        self.y_mean, self.y_std = float(np.mean(y)), float(np.std(y))
        target = (y[times] - self.y_mean) / self.y_std
        self.pipeline.fit(self._features(y_window, u_window), target)
        return self

    def predict_next(self, y_window, u_window):
        scaled = self.pipeline.predict(self._features(y_window, u_window))
        return scaled * self.y_std + self.y_mean


def linear(lookback, use_inputs):
    return WindowModel(Ridge(alpha=1.0), lookback, use_inputs)


def mlp(lookback, use_inputs, seed=1):
    """Même réseau que dans le TP : 2 couches (64, 32), tanh, L-BFGS."""
    network = MLPRegressor(hidden_layer_sizes=(64, 32), activation="tanh", solver="lbfgs",
                           max_iter=2000, random_state=seed)
    return WindowModel(network, lookback, use_inputs)


def windows(values, times, lookback):
    """Pour chaque instant t : les valeurs de t-lookback à t-1, sans jamais inclure t."""
    return values[np.asarray(times)[:, None] + np.arange(-lookback, 0)]


def forecast(model, y, u, starts, horizon):
    """Prévision récursive de `horizon` pas depuis chaque instant de `starts`.

    Chaque température prédite est réinjectée dans la fenêtre. Les commandes `u`, elles,
    sont supposées connues : ce sont des consignes que l'opérateur choisit.
    Renvoie un tableau (nombre de départs, horizon).
    """
    starts = np.asarray(starts)
    y_window = windows(y, starts, model.lookback)
    result = np.empty((len(starts), horizon))
    for step in range(horizon):
        u_window = windows(u, starts + step, model.lookback)
        result[:, step] = model.predict_next(y_window, u_window)
        y_window = np.hstack([y_window[:, 1:], result[:, [step]]])
    return result
