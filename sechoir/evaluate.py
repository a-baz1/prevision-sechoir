"""Compare les modèles sur les deux séchoirs : python -m sechoir.evaluate"""

import csv
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import r2_score

from sechoir.data import DATASETS, load, split_index
from sechoir.model import Persistence, TrainMean, forecast, linear, mlp
from sechoir.train import choose_lookback, rmse

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
HORIZONS = [1, 10, 30]
SEEDS = [1, 2, 3, 4, 5]


def evaluate(model, y, u, cut):
    """RMSE à 1, 10 et 30 pas sur tout le test, puis prévision d'un seul trait."""
    row = {}
    # Mêmes instants de départ pour tous les horizons, sinon ils ne sont pas comparables.
    starts = np.arange(cut, len(y) - max(HORIZONS) + 1)
    predicted = forecast(model, y, u, starts, max(HORIZONS))
    for h in HORIZONS:
        row[f"rmse_{h}"] = rmse(y[starts + h - 1], predicted[:, h - 1])
    trajectory = forecast(model, y, u, [cut], len(y) - cut)[0]
    row["rmse_libre"] = rmse(y[cut:], trajectory)
    row["r2_libre"] = float(r2_score(y[cut:], trajectory))
    return row, trajectory


def run(name):
    y, u = load(name)
    cut = split_index(len(y))
    past_y, past_u = y[:cut], u[:cut]
    candidates = [("Dernière valeur", lambda lb, seed: Persistence(), False),
                  ("Moyenne", lambda lb, seed: TrainMean(), False)]
    for suffix, use_inputs in [("", False), (" + commandes", True)]:
        candidates.append((f"Linéaire{suffix}",
                           lambda lb, seed, ui=use_inputs: linear(lb, ui), False))
        candidates.append((f"MLP{suffix}",
                           lambda lb, seed, ui=use_inputs: mlp(lb, ui, seed), True))
    rows, curves = [], {}
    for label, build, random in candidates:
        lookback = None
        if label not in ("Dernière valeur", "Moyenne"):
            lookback = choose_lookback(lambda lb, b=build: b(lb, 1), past_y, past_u)
        runs = [evaluate(build(lookback, s).fit(past_y, past_u), y, u, cut)
                for s in (SEEDS if random else [1])]
        row = {"jeu": name, "modele": label, "fenetre": lookback or ""}
        for key in runs[0][0]:
            values = [r[0][key] for r in runs]
            row[key] = round(float(np.mean(values)), 3)
            row[key + "_ecart"] = round(float(np.std(values)), 3)
        rows.append(row)
        curves[label] = runs[0][1]
        print(row, flush=True)
    plot(name, y[cut:], curves)
    return rows


def plot(name, truth, curves):
    figure, axis = plt.subplots(figsize=(10, 4))
    axis.plot(truth, color="#222222", linewidth=1.8, label="Mesure")
    axis.plot(curves["MLP"], color="#c2571a", linewidth=1.3, label="MLP, température seule")
    axis.plot(curves["Linéaire + commandes"], color="#1f6fb2", linewidth=1.3,
              label="Linéaire + commandes")
    margin = np.ptp(truth)
    axis.set_ylim(truth.min() - margin, truth.max() + margin)
    axis.set(title=f"Jeu {name} : prévision d'un seul trait sur la période de test",
             xlabel="Pas de temps après la coupure", ylabel="Température (unité du fichier)")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncols=3, loc="upper left")
    figure.tight_layout()
    figure.savefig(RESULTS / f"prevision_{name}.png", dpi=130)
    plt.close(figure)


def main():
    RESULTS.mkdir(exist_ok=True)
    rows = [row for name in DATASETS for row in run(name)]
    with open(RESULTS / "scores.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
