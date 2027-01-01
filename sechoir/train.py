"""Entraîne le modèle servi par l'API : python -m sechoir.train"""

from pathlib import Path

import joblib
import numpy as np

from sechoir.data import load, split_index
from sechoir.model import forecast, linear

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "sechoir.joblib"
LOOKBACKS = [5, 10, 20]


def rmse(truth, prediction):
    return float(np.sqrt(np.mean((truth - prediction) ** 2)))


def choose_lookback(build, y, u):
    """Choisit la fenêtre sur la fin de l'apprentissage. Le test n'est pas regardé."""
    cut = split_index(len(y), 0.8)
    horizon = 10
    starts = np.arange(cut, len(y) - horizon + 1)
    truth = np.array([y[s:s + horizon] for s in starts])
    scores = {}
    for lookback in LOOKBACKS:
        model = build(lookback).fit(y[:cut], u[:cut])
        scores[lookback] = rmse(truth, forecast(model, y, u, starts, horizon))
    return min(scores, key=scores.get)


def train(y, u, path=MODEL_PATH):
    """Entraîne sur les 70 % du début, comme dans l'évaluation, puis enregistre."""
    cut = split_index(len(y))
    y, u = y[:cut], u[:cut]
    lookback = choose_lookback(lambda lb: linear(lb, use_inputs=True), y, u)
    model = linear(lookback, use_inputs=True).fit(y, u)
    Path(path).parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "n_inputs": u.shape[1]}, path)
    return model


if __name__ == "__main__":
    # Le jeu 96-006 : c'est le seul où le modèle est assez fiable pour être servi (README).
    print("Fenêtre retenue :", train(*load("96-006")).lookback)
